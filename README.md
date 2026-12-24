# SECOM Semiconductor Failure Prediction

Can sensor measurements from a semiconductor production run predict whether the run will fail quality testing?

**Status:** in progress. Results are added below once the analysis has been run on the real data.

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

_To be completed after running the analysis on the real data. Fill in from `reports/results_summary.md`:_

| Model | ROC AUC | PR AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline | TBD | TBD | TBD | TBD | TBD |
| Logistic regression | TBD | TBD | TBD | TBD | TBD |
| Random forest | TBD | TBD | TBD | TBD | TBD |

## Conclusion

_TBD._

## Limitations

- Only 104 failures in total, so test-set metrics are noisy.
- Sensor names are anonymised, so feature importance cannot be tied to a physical cause.
- One time-ordered split. Results may change with a different cut point.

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
