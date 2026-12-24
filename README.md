# SECOM Semiconductor Failure Prediction

Can sensor measurements from a semiconductor production run predict whether the run will fail quality testing?

**Status:** complete. Main finding: models showed some signal in cross-validation on early runs but almost no skill on the latest runs.

## Problem

The UCI SECOM dataset has 1,567 production runs, each with 590 sensor measurements and a pass or fail outcome. Failures are rare (about 6.6% of runs), many measurements are missing, and many are constant or uninformative. The goal is to flag likely failures early and to see which measurements matter most.

## Method

1. Data checks: size, failure rate, missing values, constant features.
2. **Time-ordered split:** train on the earliest 70% of runs and test on the latest 30%, to mimic predicting future runs from past runs and avoid leakage.
3. Preprocessing inside a scikit-learn pipeline (fitted on training data only): drop features that are more than 50% missing, median imputation, remove constant features, scale (for logistic regression).
4. Models: a no-skill baseline, logistic regression (class weights, L2 penalty) and a random forest (balanced class weights).
5. **Imbalance-aware evaluation:** accuracy is misleading when only about 1 in 15 runs fails, so models are judged on precision, recall, F1 and the area under the precision-recall curve (PR AUC), plus ROC AUC.
6. The decision threshold is chosen from out-of-fold training predictions only (maximising F1), then applied unchanged to the test runs.
7. Random forest feature importance to see which measurements matter most.

## Results

Time-ordered split: train on the first 1,096 runs (78 failures), test on the last 471 runs (26 failures, a 5.5% failure rate). Test results:

| Model | ROC AUC | PR AUC | Precision | Recall | F1 | Failures caught |
|---|---|---|---|---|---|---|
| Baseline (no skill) | 0.500 | 0.055 | 0.055 | 1.000 | 0.105 | 26 of 26 (flags everything) |
| Logistic regression | 0.594 | 0.070 | 0.042 | 0.038 | 0.040 | 1 of 26 |
| Random forest | 0.554 | 0.065 | 0.000 | 0.000 | 0.000 | 0 of 26 |

For a model with no skill, PR AUC equals the failure rate (0.055 on the test runs). Within the training period, 5-fold cross-validation looked better for the random forest (ROC AUC 0.761, PR AUC 0.192, F1 0.273), so the models do find some structure in earlier runs. See `reports/results_summary.md` for all numbers and `reports/figures/` for the charts.

## Conclusion

On the most recent runs, neither model predicts failures usefully. Logistic regression is slightly above chance on ranking (ROC AUC 0.594) but catches 1 of 26 failures at its chosen threshold, and the random forest catches none. The gap between cross-validation on earlier runs and the time-ordered test is consistent with the process changing over time (drift), so patterns learned from early runs do not carry over to later ones. This is why the time-ordered split matters: a random split would have reported the more flattering cross-validation figures.

I would not deploy either model. A practical next step would be to look at drift directly (for example, how key sensors change across the period) and to test rolling retraining.

## Limitations

- Only 104 failures in total, so test-set metrics are noisy.
- Sensor names are anonymised, so feature importance cannot be tied to a physical cause.
- One time-ordered split. Results may change with a different cut point.
- Drift is a likely explanation for the drop on later runs, but I have not tested it directly.
- Exact numbers can differ slightly between library versions.

## Project structure

```
secom-failure-prediction/
├── README.md
├── requirements.txt
├── data/README.md          # how to get the data (files are gitignored)
├── src/
│   ├── secom.py            # loading, preprocessing, models, evaluation
│   └── run_analysis.py     # runs everything, writes reports/
├── tests/test_secom.py
├── notebooks/analysis.ipynb
└── reports/
    ├── results_summary.md  # generated from the data
    └── figures/
```

## How to run

```bash
pip3 install -r requirements.txt
python3 src/run_analysis.py --data data/secom.data --labels data/secom_labels.data
python3 -m pytest
```

## Tools

Python (pandas, NumPy, scikit-learn, matplotlib), Git/GitHub.
