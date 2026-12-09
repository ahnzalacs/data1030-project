# DATA1030 Project

> Can we predict which restaurant will fail its health inspection before the inspector walks in?

## Team
- Ahmed Hanzala
- Luke Sidwell
- Yuan Ying

## Repository structure
```
├── data/      raw and preprocessed data
├── figures/   generated figures
├── results/   predictions, saved models, metrics
├── report/    PDF of the midterm report
├── src/       notebooks and Python source
├── environment.yml
├── LICENSE
└── README.md
```

## Setup
Python version: 3.12
```bash
conda env create -f environment.yml
conda activate data1030
```

Package versions: in `environment.yml`

## How to reproduce
1. `python src/collect.py` downloads the inspection data (already in `data/raw/`).
2. `python src/collect_external.py` downloads the 311 complaints and the weather data (already in `data/raw/`).
3. `python src/build_dataset.py` builds `data/processed/inspections_model.csv`.
4. `src/EDA.ipynb` explores the data.
5. `src/Splitting_Experiments.ipynb` compares splitting strategies.
6. `src/feature_experiments.ipynb` measures what each data source adds and checks the fairness of the model across boroughs.
7. `src/modeling.ipynb` runs splitting, preprocessing and model selection over 5 random states (code in `src/ml_pipeline.py`). Scores and the selected models go to `results/`, figures to `figures/`. The grid searches are cached in `results/runs/` (git-ignored), and progress is written to `results/run_log.txt`.

## Data
NYC restaurant inspections, pulled from the NYC Open Data API, joined with 311 complaints (NYC Open Data) and daily weather (Open-Meteo). Code is in `src/collect.py`, `src/collect_external.py` and `src/build_dataset.py`. More information about the data and each of its features is located in `data/README.md`

## License
MIT. See [LICENSE](LICENSE).
