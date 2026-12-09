import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = REPO_ROOT / "data" / "processed" / "inspections_model.csv"

VIOLATION_GROUPS = ["pest", "rodent", "temperature", "handling", "facility", "no_fpc"]

# base = midterm features, the rest get added on top
BASE_FTRS = ["boro", "zipcode", "cuisine_description", "latitude", "longitude", "is_chain",
             "inspection_year", "inspection_month", "inspection_dayofweek",
             "n_prior_inspections", "n_prior_initial_inspections", "prev_initial_score", "prev_initial_failed",
             "mean_prior_initial_score", "max_prior_initial_score", "n_prior_critical_violations",
             "n_prior_closures", "days_since_prev_inspection", "days_since_prev_initial"]
VIOLATION_FTRS = (["prev_grade", "n_prior_failed_initial", "prev_initial_n_violations",
                   "days_since_first_inspection", "had_prepermit_inspection"]
                  + [f"prev_initial_n_{g}" for g in VIOLATION_GROUPS] + [f"n_prior_{g}" for g in VIOLATION_GROUPS])
COMPLAINT_FTRS = ["n_311_food_establishment_bbl", "n_311_food_poisoning_bbl", "n_311_rodent_150m"]
WEATHER_FTRS = ["temp_max_c", "temp_max_prev3_c"]
FAIRNESS_FTRS = ["cuisine_description", "boro", "zipcode", "latitude", "longitude"]

FEATURE_SETS = {
    "base": BASE_FTRS,
    "+violations": BASE_FTRS + VIOLATION_FTRS,
    "+violations+311": BASE_FTRS + VIOLATION_FTRS + COMPLAINT_FTRS,
    "+violations+311+weather": BASE_FTRS + VIOLATION_FTRS + COMPLAINT_FTRS + WEATHER_FTRS,
}
FEATURE_SETS["full, no cuisine"] = [c for c in FEATURE_SETS["+violations+311+weather"] if c != "cuisine_description"]
FEATURE_SETS["full, no cuisine/location"] = [c for c in FEATURE_SETS["+violations+311+weather"]
                                             if c not in FAIRNESS_FTRS]

CAT_FTRS = ["boro", "zipcode", "cuisine_description", "prev_initial_failed", "prev_grade"]
ORD_FTRS = ["inspection_year", "inspection_month", "inspection_dayofweek"]
BIN_FTRS = ["is_chain", "had_prepermit_inspection"]
NUM_FTRS = [c for c in FEATURE_SETS["+violations+311+weather"] if c not in CAT_FTRS + ORD_FTRS + BIN_FTRS]

# empty when there is no earlier inspection
PREV_INITIAL_COLS = (["prev_initial_score", "mean_prior_initial_score", "max_prior_initial_score",
                      "days_since_prev_initial", "prev_initial_failed", "prev_initial_n_violations"]
                     + [f"prev_initial_n_{g}" for g in VIOLATION_GROUPS])
PREV_ANY_COLS = ["days_since_prev_inspection"]
PATTERN_COLS = ["prev_initial_score", "days_since_prev_inspection"]

TEST_SIZE = 0.2
N_FOLDS = 5


def load_data(feature_set="base", path=DATA_FILE):
    df = pd.read_csv(path, dtype={"zipcode": str, "bbl": str})
    # nan means no earlier inspection, keep it as its own category
    df["prev_initial_failed"] = df["prev_initial_failed"].map({0: "no", 1: "yes"})
    return df, df[FEATURE_SETS[feature_set]], df["fail"].to_numpy(), df["camis"].to_numpy()


# same split as Splitting_Experiments.ipynb: newest 20% of inspections is the test set
def split_other_test(dates):
    dates = pd.Series(dates)
    cutoff = dates.quantile(1 - TEST_SIZE)
    return np.flatnonzero(dates < cutoff), np.flatnonzero(dates >= cutoff)


# expanding window cv on the unique inspection dates
def cv_folds(dates):
    unique_dates = np.sort(np.unique(dates))
    folds = []
    for tr, va in TimeSeriesSplit(n_splits=N_FOLDS).split(unique_dates):
        folds.append((np.flatnonzero(np.isin(dates, unique_dates[tr])),
                      np.flatnonzero(np.isin(dates, unique_dates[va]))))
    return folds


def build_preprocessor(columns, numeric="native", random_state=None):
    cat = [c for c in CAT_FTRS if c in columns]
    ordn = [c for c in ORD_FTRS if c in columns]
    num = [c for c in NUM_FTRS if c in columns]
    binary = [c for c in BIN_FTRS if c in columns]

    cat_tf = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                       ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))])
    if numeric == "native":  # xgb / rf handle nan themselves
        num_tf = "passthrough"
    else:
        num_tf = Pipeline([("imputer", IterativeImputer(random_state=random_state, max_iter=10,
                                                        add_indicator=(numeric == "impute"))),
                           ("scaler", StandardScaler())])
    return ColumnTransformer([("cat", cat_tf, cat),
                              ("ord", MinMaxScaler(), ordn),
                              ("num", num_tf, num),
                              ("bin", "passthrough", binary)])


MODEL_NUMERIC = {
    ("lr", "reduced"): "scale", ("lr", "impute"): "impute",
    ("knn", "reduced"): "scale", ("knn", "impute"): "impute",
    ("rf", "native"): "native",
    ("xgb", "native"): "native", ("xgb", "reduced"): "native",
}


def make_estimator(model, params, random_state):
    if model == "lr":
        return LogisticRegression(solver="saga", max_iter=2000, tol=1e-3,
                                  random_state=random_state, **params)
    if model == "knn":
        return KNeighborsClassifier(**params)
    if model == "rf":
        return RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=1, **params)
    if model == "xgb":
        return XGBClassifier(n_estimators=10000, learning_rate=0.03, early_stopping_rounds=50,
                             subsample=0.66, colsample_bytree=0.9, missing=np.nan,
                             random_state=random_state, n_jobs=1, **params)
    raise ValueError(model)


def _pattern_keys(X):
    return [tuple(bool(v) for v in r) for r in X[PATTERN_COLS].isna().to_numpy()]


def _pattern_columns(key, columns):
    prev_initial_missing, prev_any_missing = key
    drop = (PREV_INITIAL_COLS if prev_initial_missing else []) + (PREV_ANY_COLS if prev_any_missing else [])
    return [c for c in columns if c not in drop]


# missing: native (nan left in), impute (IterativeImputer + indicators) or
# reduced (one submodel per missingness pattern)
class InspectionModel(BaseEstimator, ClassifierMixin):
    def __init__(self, model="xgb", missing="native", params=None, random_state=0, n_estimators=None):
        self.model = model
        self.missing = missing
        self.params = params
        self.random_state = random_state
        self.n_estimators = n_estimators

    def _fit_one(self, key, X, y, X_val, y_val):
        numeric = MODEL_NUMERIC[(self.model, self.missing)]
        pre = build_preprocessor(X.columns, numeric, self.random_state)
        est = make_estimator(self.model, self.params or {}, self.random_state)
        with warnings.catch_warnings():  # hide imputer/saga convergence warnings
            warnings.simplefilter("ignore", ConvergenceWarning)
            return self._fit_est(key, pre, est, X, y, X_val, y_val)

    def _fit_est(self, key, pre, est, X, y, X_val, y_val):
        Xt = pre.fit_transform(X)
        if self.model == "knn":  # small pattern groups in the early time folds
            est.set_params(n_neighbors=min(est.n_neighbors, len(Xt)))
        if self.model == "xgb" and self.n_estimators is not None:
            est.set_params(n_estimators=int(self.n_estimators[key]), early_stopping_rounds=None)
            est.fit(Xt, y)
        elif self.model == "xgb":
            est.fit(Xt, y, eval_set=[(pre.transform(X_val), y_val)], verbose=False)
            self.best_iterations_[key] = est.best_iteration + 1
        else:
            est.fit(Xt, y)
        return Pipeline([("preprocessor", pre), ("model", est)])

    def fit(self, X, y, X_val=None, y_val=None):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.columns_ = list(X.columns)
        self.best_iterations_ = {}
        self.pipes_ = {}
        if self.missing != "reduced":
            self.pipes_[None] = self._fit_one(None, X, y, X_val, y_val)
            return self
        keys = _pattern_keys(X)
        val_keys = _pattern_keys(X_val) if X_val is not None else None
        for key in sorted(set(keys)):
            rows = np.array([k == key for k in keys])
            cols = _pattern_columns(key, self.columns_)
            Xv = yv = None
            if X_val is not None:
                vrows = np.array([k == key for k in val_keys])
                Xv, yv = X_val.loc[vrows, cols], np.asarray(y_val)[vrows]
            self.pipes_[key] = self._fit_one(key, X.loc[rows, cols], y[rows], Xv, yv)
        return self

    def _route(self, key):
        if key in self.pipes_:
            return key
        # pattern not seen in training -> smallest submodel whose columns are all there
        cols = set(self.columns_)
        missing = cols - set(_pattern_columns(key, self.columns_))
        ok = [k for k in self.pipes_ if missing <= cols - set(_pattern_columns(k, self.columns_))]
        return min(ok, key=lambda k: len(cols) - len(_pattern_columns(k, self.columns_)))

    def predict_proba(self, X):
        out = np.zeros((len(X), 2))
        if self.missing != "reduced":
            out[:] = self.pipes_[None].predict_proba(X)
            return out
        keys = _pattern_keys(X)
        for key in set(keys):
            rows = np.array([k == key for k in keys])
            route = self._route(key)
            out[rows] = self.pipes_[route].predict_proba(X.loc[rows, _pattern_columns(route, self.columns_)])
        return out

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def _fit_score(model, missing, params, random_state, X, y, tr, va):
    m = InspectionModel(model, missing, params, random_state)
    m.fit(X.iloc[tr], y[tr], X.iloc[va], y[va])
    p = m.predict_proba(X.iloc[va])[:, 1]
    return average_precision_score(y[va], p), m.best_iterations_, p


def run_pipeline(model, missing, param_grid, X, y, dates, random_state, n_jobs=-1):
    # time split -> time series cv over the grid -> refit best on train+val -> score test once
    # the split is fixed, random_state only changes the model seeds
    other_idx, test_idx = split_other_test(dates)
    X_o, y_o = X.iloc[other_idx].reset_index(drop=True), y[other_idx]
    folds = cv_folds(np.asarray(dates)[other_idx])
    grid = list(ParameterGrid(param_grid))

    jobs = [(p, f) for p in range(len(grid)) for f in range(len(folds))]
    out = Parallel(n_jobs=n_jobs)(
        delayed(_fit_score)(model, missing, grid[p], random_state, X_o, y_o, *folds[f]) for p, f in jobs)

    scores = np.zeros((len(grid), len(folds)))
    iters = [[None] * len(folds) for _ in grid]
    preds = [[None] * len(folds) for _ in grid]
    for (p, f), (s, it, pr) in zip(jobs, out):
        scores[p, f], iters[p][f], preds[p][f] = s, it, pr

    cv_results = pd.DataFrame(grid)
    cv_results["mean_val_ap"] = scores.mean(1)
    cv_results["std_val_ap"] = scores.std(1)
    best = int(np.argmax(scores.mean(1)))

    oof = np.full(len(y_o), np.nan)  # out of fold preds, used to pick thresholds (oldest dates are never validated)
    for f, (_, va) in enumerate(folds):
        oof[va] = preds[best][f]

    n_est = None
    if model == "xgb":  # refit with the mean early stopped n_trees (L15)
        keys = set().union(*[it.keys() for it in iters[best]])
        n_est = {k: int(np.mean([it[k] for it in iters[best] if k in it])) for k in keys}
    final = InspectionModel(model, missing, grid[best], random_state, n_estimators=n_est)
    final.fit(X_o, y_o)
    test_pred = final.predict_proba(X.iloc[test_idx])[:, 1]

    return {"model": model, "missing": missing, "random_state": random_state,
            "best_params": grid[best], "n_estimators": n_est,
            "cv_ap": scores[best].mean(), "cv_ap_std": scores[best].std(), "cv_fold_ap": scores[best],
            "test_ap": average_precision_score(y[test_idx], test_pred),
            "cv_results": cv_results, "other_idx": other_idx, "test_idx": test_idx,
            "oof_pred": oof, "test_pred": test_pred, "final_model": final}
