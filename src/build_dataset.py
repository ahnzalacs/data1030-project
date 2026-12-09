from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "inspections_raw.csv.gz"
COMPLAINTS_FILE = RAW_DIR / "complaints_311.csv.gz"
WEATHER_FILE = RAW_DIR / "weather_nyc_daily.csv"
OUT_DIR = REPO_ROOT / "data" / "processed"
OUT_FILE = OUT_DIR / "inspections_model.csv"

INITIAL_CYCLE = "Cycle Inspection / Initial Inspection"
FAIL_THRESHOLD = 14   #0-13 points are passed (a grade)
CHAIN_MIN_LOCATIONS = 5
FIRST_MODEL_DATE = "2023-01-01"
COMPLAINT_WINDOW_DAYS = 365
RODENT_RADIUS_M = 150

# violation codes grouped by what went wrong
VIOLATION_GROUPS = {
    "pest":        ["04K", "04L", "04M", "04N", "04O", "08A"],   # rats, mice, roaches, flies, conducive conditions
    "rodent":      ["04K", "04L"],                                # rats or mice seen
    "temperature": ["02A", "02B", "02C", "02D", "02G", "02H", "02I", "05F", "04J", "10E"],
    "handling":    ["04C", "04H", "05D", "06A", "06B", "06C", "06D", "06E", "06F"],
    "facility":    ["08B", "08C", "09C", "10A", "10B", "10D", "10F", "10G", "10H"],
    "no_fpc":      ["04A"],                                       # no food protection certificate
}


def load_raw():
    df = pd.read_csv(RAW_FILE, dtype=str)
    df["inspection_date"] = pd.to_datetime(df["inspection_date"])
    df["score"] = pd.to_numeric(df["score"])

    df = df[df["inspection_date"].dt.year > 1900]
    df["boro"] = df["boro"].replace("0", np.nan) # lots of 0 treat as nans
    for col in ["latitude", "longitude"]:
        df[col] = pd.to_numeric(df[col]).replace(0, np.nan) # long, lat = 0 are invalid (location not tracked); treat as missing
    return df


def restaurant_info(df):
    info = (df.sort_values("inspection_date")
              .groupby("camis")
              .last()[["dba", "boro", "zipcode", "cuisine_description", "latitude", "longitude", "bbl"]])

    locations_per_name = df.groupby("dba")["camis"].nunique()
    info["is_chain"] = (info["dba"].map(locations_per_name) >= CHAIN_MIN_LOCATIONS).astype(int)
    return info


def inspection_table(df):
    df = df.assign(
        is_violation=df["violation_code"].notna(),
        is_critical=df["critical_flag"].eq("Critical"),
        is_closure=df["action"].str.contains("Closed by DOHMH|re-closed", na=False),
        is_prepermit=df["inspection_type"].str.startswith("Pre-permit", na=False),
        letter_grade=df["grade"].where(df["grade"].isin(["A", "B", "C"])),
        **{f"is_{g}": df["violation_code"].isin(codes) for g, codes in VIOLATION_GROUPS.items()},
    )
    insp = (df.groupby(["camis", "inspection_date", "inspection_type"], dropna=False)
              .agg(score=("score", "first"),
                   n_violations=("is_violation", "sum"),
                   n_critical=("is_critical", "sum"),
                   closed=("is_closure", "any"),
                   prepermit=("is_prepermit", "any"),
                   grade=("letter_grade", "last"),
                   **{f"n_{g}": (f"is_{g}", "sum") for g in VIOLATION_GROUPS})
              .reset_index())
    return insp


def history_features(insp):
    group_cols = [f"n_{g}" for g in VIOLATION_GROUPS]
    daily = (insp.groupby(["camis", "inspection_date"])
                 .agg(n_insp=("score", "size"),
                      n_critical=("n_critical", "sum"),
                      closed=("closed", "any"),
                      prepermit=("prepermit", "any"),
                      grade=("grade", "last"),
                      **{c: (c, "sum") for c in group_cols})
                 .reset_index()
                 .sort_values(["camis", "inspection_date"]))
    g = daily.groupby("camis")
    # only earlier dates (cumsum minus today, or shift)
    daily["n_prior_inspections"] = g["n_insp"].cumsum() - daily["n_insp"]
    daily["n_prior_critical_violations"] = g["n_critical"].cumsum() - daily["n_critical"]
    daily["n_prior_closures"] = g["closed"].cumsum() - daily["closed"]
    daily["days_since_prev_inspection"] = (daily["inspection_date"] - g["inspection_date"].shift()).dt.days
    daily["days_since_first_inspection"] = (daily["inspection_date"] - g["inspection_date"].transform("min")).dt.days
    daily["had_prepermit_inspection"] = (g["prepermit"].cumsum() - daily["prepermit"]).gt(0).astype(int)
    daily["prev_grade"] = g["grade"].transform(lambda s: s.shift().ffill())  # last grade before today
    for c in group_cols:
        daily[c.replace("n_", "n_prior_", 1)] = g[c].cumsum() - daily[c]

    initial = (insp[insp["inspection_type"] == INITIAL_CYCLE]
               .sort_values(["camis", "inspection_date"])
               .copy())
    g = initial.groupby("camis")
    initial["n_prior_initial_inspections"] = g.cumcount()
    initial["prev_initial_score"] = g["score"].shift()
    initial["mean_prior_initial_score"] = g["score"].transform(lambda s: s.shift().expanding().mean())
    initial["max_prior_initial_score"] = g["score"].transform(lambda s: s.shift().cummax())
    initial["days_since_prev_initial"] = (initial["inspection_date"] - g["inspection_date"].shift()).dt.days
    initial["n_prior_failed_initial"] = g["score"].transform(lambda s: (s >= FAIL_THRESHOLD).cumsum().shift()).fillna(0)
    initial["prev_initial_n_violations"] = g["n_violations"].shift()
    for c in group_cols:
        initial[c.replace("n_", "prev_initial_n_", 1)] = g[c].shift()

    history_cols = (["n_prior_inspections", "n_prior_critical_violations", "n_prior_closures",
                     "days_since_prev_inspection", "days_since_first_inspection",
                     "had_prepermit_inspection", "prev_grade"]
                    + [c.replace("n_", "n_prior_", 1) for c in group_cols])
    initial = initial.merge(daily[["camis", "inspection_date"] + history_cols],
                            on=["camis", "inspection_date"], how="left")
    return initial


def complaint_features(model):
    # complaints in the year before the inspection: same building (bbl), rodents within 150m
    out = pd.DataFrame(index=model.index)
    if not COMPLAINTS_FILE.exists():
        print(f"{COMPLAINTS_FILE.name} not found, skipping 311 features (run src/collect_external.py)")
        return out
    from sklearn.neighbors import BallTree

    c = pd.read_csv(COMPLAINTS_FILE, dtype={"bbl": str}, parse_dates=["created_date"])
    c["bbl"] = c["bbl"].str.replace(r"\.0$", "", regex=True)
    dates = model["inspection_date"].to_numpy()
    window = np.timedelta64(COMPLAINT_WINDOW_DAYS, "D")

    def count_by_bbl(sub, name):
        by_bbl = {k: np.sort(v["created_date"].to_numpy()) for k, v in sub.groupby("bbl")}
        counts = np.zeros(len(model))
        for i, (bbl, d) in enumerate(zip(model["bbl"].to_numpy(), dates)):
            t = by_bbl.get(bbl)
            if t is not None:
                counts[i] = np.searchsorted(t, d, side="left") - np.searchsorted(t, d - window, side="left")
        out[name] = counts

    food = c[c["complaint_type"] == "Food Establishment"]
    count_by_bbl(food, "n_311_food_establishment_bbl")
    count_by_bbl(c[c["complaint_type"] == "Food Poisoning"], "n_311_food_poisoning_bbl")

    rod = c[(c["complaint_type"] == "Rodent")].dropna(subset=["latitude", "longitude"])
    tree = BallTree(np.radians(rod[["latitude", "longitude"]].to_numpy()), metric="haversine")
    rod_dates = rod["created_date"].to_numpy()
    has_loc = model[["latitude", "longitude"]].notna().all(axis=1).to_numpy()
    counts = np.full(len(model), np.nan)  # no location -> nan not 0
    idx = tree.query_radius(np.radians(model.loc[has_loc, ["latitude", "longitude"]].to_numpy()),
                            r=RODENT_RADIUS_M / 6_371_000)
    for i, (nb, d) in zip(np.flatnonzero(has_loc), zip(idx, dates[has_loc])):
        t = rod_dates[nb]
        counts[i] = ((t < d) & (t >= d - window)).sum()
    out["n_311_rodent_150m"] = counts
    return out


def weather_features(model):
    out = pd.DataFrame(index=model.index)
    if not WEATHER_FILE.exists():
        print(f"{WEATHER_FILE.name} not found, skipping weather features (run src/collect_external.py)")
        return out
    w = pd.read_csv(WEATHER_FILE, parse_dates=["date"]).set_index("date").sort_index()
    w["tmax_prev3_mean"] = w["temperature_2m_max"].shift(1).rolling(3).mean()
    out["temp_max_c"] = model["inspection_date"].map(w["temperature_2m_max"]).to_numpy()
    out["temp_max_prev3_c"] = model["inspection_date"].map(w["tmax_prev3_mean"]).to_numpy()
    return out


def main():
    raw = load_raw()
    info = restaurant_info(raw)
    insp = inspection_table(raw)
    model = history_features(insp)

    model = model.merge(info, left_on="camis", right_index=True, how="left")
    model["inspection_year"] = model["inspection_date"].dt.year
    model["inspection_month"] = model["inspection_date"].dt.month
    model["inspection_dayofweek"] = model["inspection_date"].dt.dayofweek
    model["prev_initial_failed"] = (model["prev_initial_score"] >= FAIL_THRESHOLD).astype("Int64")
    model.loc[model["prev_initial_score"].isna(), "prev_initial_failed"] = pd.NA
    model["n_prior_closures"] = model["n_prior_closures"].astype(int)
    model["fail"] = (model["score"] >= FAIL_THRESHOLD).astype(int)

    model = model[model["inspection_date"] >= FIRST_MODEL_DATE].reset_index(drop=True)
    model = pd.concat([model, complaint_features(model), weather_features(model)], axis=1)

    group_cols = list(VIOLATION_GROUPS)
    columns = [
        # atributes (identifiers) not features
        "camis", "dba", "inspection_date", "bbl",
        # restaurant facts
        "boro", "zipcode", "cuisine_description", "latitude", "longitude", "is_chain",
        "days_since_first_inspection", "had_prepermit_inspection",
        # timing
        "inspection_year", "inspection_month", "inspection_dayofweek",
        # history
        "n_prior_inspections", "n_prior_initial_inspections", "prev_initial_score",
        "prev_initial_failed", "mean_prior_initial_score", "max_prior_initial_score",
        "n_prior_critical_violations", "n_prior_closures",
        "days_since_prev_inspection", "days_since_prev_initial",
        # violation history
        "n_prior_failed_initial", "prev_grade", "prev_initial_n_violations",
        *[f"prev_initial_n_{g}" for g in group_cols], *[f"n_prior_{g}" for g in group_cols],
        # 311 + weather
        *[c for c in ["n_311_food_establishment_bbl", "n_311_food_poisoning_bbl", "n_311_rodent_150m",
                      "temp_max_c", "temp_max_prev3_c"] if c in model.columns],
        # targets (y)
        "score", "fail",
    ]
    model = model[columns].sort_values(["inspection_date", "camis"]).reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.to_csv(OUT_FILE, index=False)

    print(f"raw violation rows:      {len(raw):,}")
    print(f"inspections (all types): {len(insp):,}")
    print(f"modeling rows:           {len(model):,} x {model.shape[1]} columns")
    print(f"restaurants:             {model['camis'].nunique():,}")
    print(f"fail rate:               {model['fail'].mean():.3f}")
    print(f"saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
