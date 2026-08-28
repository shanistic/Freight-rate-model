# Freight Rate Prediction — Spotter ML Engineer Assessment

Predicts freight `posted_rate` for the loads in `data/validation.csv` and for
the fixed-lane `data/december_chart_inputs.csv` scenario, using
`data/train_test.csv` as labeled history.

Full write-up (data quality findings, split methodology, results, December
chart) is in `report/Freight_Rate_Assessment_Report.docx` (also provided as
`.pdf`).

## Repo layout

```
data/                       input CSVs (as provided) + filled december_chart_inputs.csv
explore.py                  exploratory data analysis
train.py                    cleaning, feature engineering, chronological split, model training
predict.py                  generates validation_predictions.csv and fills the December file
models/                     trained model (freight_rate_model.joblib)
score.py, requirements.txt  scorer provided by Spotter, unmodified
report/                     PDF/DOCX report
validation_predictions.csv  final submission file (load_id, predicted_rate)
scorer_results/              output of score.py (candidate_december.png)
```

## Setup

```bash
python -m pip install pandas numpy scikit-learn matplotlib joblib
```

## Run

```bash
# 1. Explore the raw data (prints EDA findings)
python explore.py

# 2. Train the model (prints chronological-holdout MAE/MAPE, saves models/)
python train.py

# 3. Generate predictions (writes validation_predictions.csv, fills
#    data/december_chart_inputs.csv)
python predict.py

# 4. Validate the two output files and regenerate the December chart
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv \
                 --december-predictions data/december_chart_inputs.csv
```

Step 4 reproduces `scorer_results/candidate_december.png`, the chart embedded
in the report.

## Approach summary

- **Model**: `HistGradientBoostingRegressor` (scikit-learn) trained on
  `log(posted_rate)`, chosen because it captures the non-linear
  rate-vs-distance curve and equipment-specific pricing natively, and
  log-space training suits the right-skewed rate distribution.
- **Validation**: chronological (time-based) holdout — train on
  2025-01-01…2025-08-31, evaluate on 2025-09-01…2025-10-31 — rather than a
  random split, because every load actually being priced (validation.csv,
  December) is in the future relative to the labeled data. Holdout result:
  **MAE $134.46, MAPE 5.83%**. The deployed model is then refit on the full
  labeled set before generating the deliverable predictions.
- **Features**: `distance`, `equipment`, cleaned `weight`/`market_index`,
  `quote_signal`, and cyclical day-of-year + day-of-week terms for
  seasonality. `pickup`/`delivery` city names were excluded — they'd risk
  overfitting on only 64–72 distinct cities and can't generalize to the 8
  validation cities absent from training.
- **Data-quality fixes**: sign-flip errors in `weight` (took absolute
  value), median imputation for missing `weight`/`market_index` (fit on the
  training split only), and a fallback to the training median for
  `market_index`/`quote_signal` on `december_chart_inputs.csv`, which
  doesn't include those columns.

Full detail and numbers are in the report.
