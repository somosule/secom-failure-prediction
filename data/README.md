# Data

The raw files are **not committed** to this repo (see `.gitignore`).

1. Download the SECOM dataset from the UCI Machine Learning Repository (search "UCI SECOM dataset").
2. Unzip and save these two files in this folder:
   - `secom.data` (1,567 rows by 590 columns of sensor measurements, space separated, missing values written as `NaN`)
   - `secom_labels.data` (one row per run: label `-1` = pass or `1` = fail, then a quoted timestamp)

Notes:
- The 590 sensor columns have anonymised names. The code names them `f000` to `f589`.
- About 6.6% of runs fail, so the classes are heavily imbalanced.
