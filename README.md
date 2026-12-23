# Freight Rate Prediction

Predicts the price of a truck load from its route, distance, equipment, weight and date.

## Setup

Tested with **Python 3.11.9** on Windows. Run every command from the project folder.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

Put the files supplied with the assessment in `data/`: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`.

## Run

Only steps 1 and 2 are needed for the submission files. Steps 3 onwards rebuild the analysis behind the report.

```bash
# 1. Train on all labelled data and write both prediction files (about 10 seconds)
python src/predict.py

# 2. Check the files and create the December chart (scorer_results/candidate_december.png)
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv

# 3. Exploration charts (report/figures/01-07)
python src/explore.py

# 4. Cleaning check: how many rows each fix touches
python src/clean.py

# 5. Baselines with the time-based split
python src/baseline.py

# 6. Random split vs time split
python src/random_vs_time.py

# 7. All models, one change at a time (writes report/results_table.csv, about 40 seconds)
python src/models.py

# 8. Where the chosen model makes mistakes (month, distance, truck type, new cities)
python src/error_analysis.py

# 9. December: compare ways to fill market_index (writes report/december_options.csv)
python src/december.py

# 10. Behaviour check on made-up Jan-Mar 2026 trips (no real prices, NOT an accuracy test)
python src/synthetic_check.py

# 11. Report charts (report/figures/08-11, needs step 7 first)
python src/report_charts.py

# 12. Build the PDF report (report/report.pdf, needs steps 2, 3, 7 and 11 first)
python src/make_report.py
```

## Outputs

| File | What it is |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for the 12,000 validation loads |
| `december_predictions.csv` | `december_chart_inputs.csv` with `predicted_rate` filled in |
| `scorer_results/candidate_december.png` | December chart made by `score.py` |
| `report/figures/` | Charts used in the report |
| `report/results_table.csv` | Every model tried, with its scores |
| `report/report.pdf` | The written report |

## Code

| File | Job |
|---|---|
| `src/clean.py` | Fixes the data. All fill values are learned from training rows only |
| `src/evaluate.py` | Time-based folds and the error measures (MAE, RMSE, MAPE) |
| `src/baseline.py` | Price-per-mile baselines |
| `src/models.py` | Linear and tree models, and the "recent price level" adjustment |
| `src/final_model.py` | The chosen model |
| `src/predict.py` | Final training and the two output files |

## Approach

<!-- Draft summary with the measured numbers; rewrite in your own words. -->

- **Cleaning** (learned on training rows only):
  - 677 wrong prices (under 0.5x or over 2x the usual price per mile for the same truck type and distance band) are removed from the learning data only.
  - Negative and missing weights are filled with the training median (31,494 lb).
  - Missing market_index is filled with the average for the same day.
  - `quote_signal` is not used: it copies the price per mile, and its sign flips from month to month.
- **Testing:** 3 time-based folds, each learning from earlier months and testing on the next two (Jan-Apr→May-Jun, Jan-Jun→Jul-Aug, Jan-Aug→Sep-Oct). The main score is MAE.
- **Baseline:** the median price per mile for each truck type and distance band, times distance. MAE **$159**.
- **Model:** gradient-boosted trees on log(price), using distance, weight, coordinates, market_index and truck type. Predictions are then shifted to the price level of the last 28 days of training. MAE **$114**, or $61 (2.55%) on rows without wrong prices.
- **December:** coordinates are looked up from the data, and market_index is the same-day average from `validation.csv`.
