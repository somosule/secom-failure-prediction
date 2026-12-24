"""Functions for the SECOM semiconductor failure prediction project.

Data: UCI SECOM. 1,567 production runs, 590 sensor measurements per run.
Label: -1 = pass, 1 = fail (about 6.6% of runs fail). Each run has a timestamp.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Loading and summarising
# ---------------------------------------------------------------------------
def load_data(data_path: str, labels_path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Read secom.data and secom_labels.data. Returns features and a 0/1 failure flag.

    The result is sorted by timestamp, so row order is time order.
    y = 1 means the run failed.
    """
    X = pd.read_csv(data_path, sep=r"\s+", header=None, na_values=["NaN", "nan"])
    X.columns = [f"f{i:03d}" for i in range(X.shape[1])]
    labels = pd.read_csv(labels_path, sep=" ", header=None, names=["label", "timestamp"], quotechar='"')
    if len(labels) != len(X):
        raise ValueError(f"Row mismatch: {len(X)} feature rows vs {len(labels)} label rows")
    labels["timestamp"] = pd.to_datetime(labels["timestamp"], format="%d/%m/%Y %H:%M:%S")
    y = (labels["label"] == 1).astype(int)
    order = np.argsort(labels["timestamp"].to_numpy(), kind="stable")
    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)
    return X, y


def summarize_data(X: pd.DataFrame, y: pd.Series) -> dict:
    """Quick facts about the data, printed and saved in the report."""
    missing_share = X.isna().mean()
    return {
        "runs": int(len(X)),
        "features": int(X.shape[1]),
        "failures": int(y.sum()),
        "fail_rate_pct": round(float(y.mean() * 100), 2),
        "missing_cells_pct": round(float(X.isna().to_numpy().mean() * 100), 2),
        "features_over_50pct_missing": int((missing_share > 0.5).sum()),
        "features_with_any_missing": int((missing_share > 0).sum()),
        "constant_features": int((X.nunique(dropna=True) <= 1).sum()),
    }


def time_split(X: pd.DataFrame, y: pd.Series, test_fraction: float = 0.3):
    """Train on the earliest runs and test on the latest runs.

    This mimics real use (predicting future runs from past runs) and avoids
    leaking future information into training.
    """
    cut = int(len(X) * (1 - test_fraction))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


# ---------------------------------------------------------------------------
# Preprocessing and models
# ---------------------------------------------------------------------------
class DropHighMissing(BaseEstimator, TransformerMixin):
    """Drop features whose share of missing values in the training data exceeds a threshold."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.keep_ = (X.isna().mean() <= self.threshold).to_numpy()
        return self

    def transform(self, X):
        return pd.DataFrame(X).to_numpy(dtype=float)[:, self.keep_]


def _preprocess(scale: bool) -> list:
    steps = [
        ("drop_missing", DropHighMissing(0.5)),
        ("impute", SimpleImputer(strategy="median")),
        ("drop_constant", VarianceThreshold(0.0)),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def build_models() -> dict[str, Pipeline]:
    """Baseline, logistic regression and random forest. All preprocessing is inside the pipeline,
    so it is fitted on training data only (no leakage from the test set or from CV folds)."""
    return {
        "baseline (predict prior)": Pipeline([("model", DummyClassifier(strategy="prior"))]),
        "logistic regression": Pipeline(
            _preprocess(scale=True)
            + [("model", LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE))]
        ),
        "random forest": Pipeline(
            _preprocess(scale=False)
            + [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        ),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def out_of_fold_scores(model: Pipeline, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> np.ndarray:
    """Failure probabilities for each training run, predicted by models that did not see that run."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick the probability cutoff that maximises F1 on the given scores (use training CV scores only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))]) if len(thresholds) else 0.5


def score_model(y_true, scores, threshold: float) -> dict:
    """Ranking metrics (ROC AUC, PR AUC) and classification metrics at a threshold."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def rf_top_features(model: Pipeline, feature_names: list[str], top: int = 10) -> pd.DataFrame:
    """Top features by random forest importance, mapped back through the preprocessing steps."""
    names = np.array(feature_names)
    keep = model.named_steps["drop_missing"].keep_
    names = names[keep]
    names = names[model.named_steps["drop_constant"].get_support()]
    imp = model.named_steps["model"].feature_importances_
    out = pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False)
    return out.head(top).reset_index(drop=True)
