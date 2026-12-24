"""Unit tests on small synthetic data. Run: python3 -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import secom as sc  # noqa: E402


def write_files(tmp_path, n=40):
    rng = np.random.default_rng(1)
    data = rng.normal(size=(n, 5)).round(3).astype(object)
    data[3, 2] = "NaN"
    (tmp_path / "d.data").write_text("\n".join(" ".join(map(str, r)) for r in data) + "\n")
    # deliberately out of time order to check sorting
    stamps = pd.date_range("2008-07-19 11:55:00", periods=n, freq="h")[::-1]
    labels = [-1] * n
    labels[0] = 1
    lines = [f'{l} "{t.strftime("%d/%m/%Y %H:%M:%S")}"' for l, t in zip(labels, stamps)]
    (tmp_path / "l.data").write_text("\n".join(lines) + "\n")
    return tmp_path / "d.data", tmp_path / "l.data"


def test_load_data_parses_sorts_and_flags_failures(tmp_path):
    d, l = write_files(tmp_path)
    X, y = sc.load_data(str(d), str(l))
    assert X.shape == (40, 5)
    assert X.isna().sum().sum() == 1
    assert y.sum() == 1
    # the failure was on the row with the latest timestamp, so after sorting it is last
    assert y.iloc[-1] == 1


def test_time_split_keeps_order_and_sizes():
    X = pd.DataFrame({"a": range(100)})
    y = pd.Series([0] * 100)
    X_tr, X_te, y_tr, y_te = sc.time_split(X, y, 0.3)
    assert len(X_tr) == 70 and len(X_te) == 30
    assert X_tr["a"].max() < X_te["a"].min()


def test_drop_high_missing_uses_training_missingness():
    X = pd.DataFrame({"ok": [1.0, 2.0, 3.0, 4.0], "bad": [np.nan, np.nan, np.nan, 1.0]})
    t = sc.DropHighMissing(0.5).fit(X)
    assert t.transform(X).shape[1] == 1


def test_choose_threshold_and_scoring_on_separable_scores():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    thr = sc.choose_threshold(y, s)
    m = sc.score_model(y, s, thr)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(1.0) and m["recall"] == pytest.approx(1.0)


def test_models_fit_and_predict_with_missing_values():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 8)), columns=[f"f{i}" for i in range(8)])
    X.iloc[::7, 3] = np.nan
    X["const"] = 1.0
    y = pd.Series((X["f0"] + rng.normal(scale=0.5, size=120) > 1).astype(int))
    for name, model in sc.build_models().items():
        model.fit(X, y)
        p = model.predict_proba(X)[:, 1]
        assert p.shape == (120,) and np.isfinite(p).all(), name
