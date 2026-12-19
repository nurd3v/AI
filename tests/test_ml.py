import numpy as np
import pandas as pd
import pytest

from polygraph.config import load_config
from polygraph.loaders import Recording
from polygraph.ml import (EdaThreshold, build_dataset, cross_validate, load_model,
                          predict_proba, report_table, save_model, train_final, training_rows)
from polygraph.pipeline import run_pipeline
from polygraph.synth import generate_session

# Маленькая конфигурация, чтобы тесты шли быстро
SMALL = load_config(overrides={"ml": {
    "outer_folds": 3, "inner_folds": 2, "train_seed_start": 90000,
    "lgbm_grid": {"num_leaves": [7], "n_estimators": [50], "learning_rate": [0.1],
                  "min_child_samples": [10]}}})


@pytest.fixture(scope="module")
def dataset():
    return build_dataset(SMALL, sessions_per_scenario=4)


def test_dataset_structure(dataset):
    assert dataset["session"].nunique() == 12
    assert set(dataset["profile"]) == {"default", "hard"}
    assert set(dataset["label"]) == {0, 1}
    assert {"any_artifact", "scenario", "noise"} <= set(dataset.columns)
    assert "type" not in SMALL["ml"]["features"]          # тип вопроса модели не передаётся
    assert not training_rows(dataset)["any_artifact"].any()


def test_eda_threshold_baseline():
    X = pd.DataFrame({"eda_amp": [0.0, 0.01, 0.3, 0.5, 0.02, 0.4]})
    y = np.array([0, 0, 1, 1, 0, 1])
    m = EdaThreshold().fit(X, y)
    assert 0.02 < m.threshold_ <= 0.3
    assert list(m.predict(X)) == list(y)
    p = m.predict_proba(X)
    assert p.shape == (6, 2) and np.allclose(p.sum(axis=1), 1)


def test_cross_validate_report(dataset):
    rep = cross_validate(dataset, SMALL)
    assert set(rep["models"]) == {"majority", "eda_threshold", "logreg", "lgbm"}
    for v in rep["models"].values():
        assert len(v["per_fold"]) == 3
        assert {"f1_macro", "roc_auc", "precision", "recall"} <= set(v["mean"])
        assert np.array(v["confusion_matrix"]).sum() == len(training_rows(dataset))
    assert rep["models"]["lgbm"]["mean"]["f1_macro"] > rep["models"]["majority"]["mean"]["f1_macro"]
    assert set(rep["by_profile"]) == {"default", "hard"}
    assert "F1 [hard]" in report_table(rep).columns


def test_final_model_reproducible_and_roundtrip(dataset, tmp_path):
    b1, b2 = train_final(dataset, SMALL), train_final(dataset, SMALL)
    rows = training_rows(dataset)
    p1, p2 = predict_proba(b1, rows), predict_proba(b2, rows)
    assert np.array_equal(p1, p2)                          # фиксированный seed
    path = save_model(b1, tmp_path / "m.joblib")
    b3 = load_model(path)
    assert np.array_equal(predict_proba(b3, rows), p1)
    assert ((p1 > 0.5) == rows["label"]).mean() > 0.9
    assert load_model(tmp_path / "missing.joblib") is None


def test_pipeline_with_and_without_model(dataset):
    bundle = train_final(dataset, SMALL)
    s = generate_session("c_gt_r", seed=12)
    rec = Recording(s.signals, s.fs)
    t = run_pipeline(rec, s.stimuli, SMALL, ml_model=bundle).results_table()
    assert t["ml_proba"].between(0, 1).all()
    assert t["attention"].dtype == bool
    no_ml = run_pipeline(rec, s.stimuli, SMALL, ml_model=None)
    assert no_ml.results_table()["ml_proba"].isna().all()
    assert no_ml.summary()["ml_model"] is None


def test_attention_rule():
    s = generate_session("r_gt_c", seed=13)
    res = run_pipeline(Recording(s.signals, s.fs), s.stimuli, SMALL, ml_model=None)
    n = len(res.features)
    cat = res.results_table()["category"]
    # Подставляем вероятности: всем R с «значимой» — 0.1, с «не преобладает» — 0.9
    res.ml_proba = np.where(cat == "significant", 0.1, np.where(cat == "not_significant", 0.9, 0.5))
    t = res.results_table()
    assert t["attention"].sum() == int(cat.isin(["significant", "not_significant"]).sum())
    res.ml_proba = np.full(n, 0.5)                          # нейтральная вероятность → без пометок
    assert not res.results_table()["attention"].any()


def test_shap_additive_and_explained(dataset):
    """base + сумма SHAP = логит вероятности; топ-вклады и глобальная важность есть."""
    bundle = train_final(dataset, SMALL)
    assert set(bundle["global_importance"]) == set(SMALL["ml"]["features"])
    vals = list(bundle["global_importance"].values())
    assert vals == sorted(vals, reverse=True)
    s = generate_session("r_gt_c", seed=14)
    res = run_pipeline(Recording(s.signals, s.fs), s.stimuli, SMALL, ml_model=bundle)
    p = np.clip(res.ml_proba, 1e-12, 1 - 1e-12)
    logit = np.log(p / (1 - p))
    recon = res.ml_shap_base + res.ml_shap.sum(axis=1).to_numpy()
    ok = (p > 1e-9) & (p < 1 - 1e-9)                   # вне насыщения float
    assert np.allclose(recon[ok], logit[ok], atol=1e-4)
    top = res.top_contributions(3, n=5)
    assert len(top) == 5 and list(top.columns) == ["feature", "label", "value", "shap"]
    assert top["shap"].abs().is_monotonic_decreasing
    assert res.summary()["ml_model"]["global_importance"]


def test_shap_plots(tmp_path):
    from polygraph.viz import plot_shap_global_plotly, plot_shap_local_mpl, plot_shap_local_plotly
    c = pd.DataFrame({"label": ["a", "b", "c"], "value": [1.0, np.nan, 250.0],
                      "shap": [1.2, -0.5, 0.1]})
    assert len(plot_shap_local_plotly(c, 0.9).data) == 1
    assert len(plot_shap_global_plotly({"x": 2.0, "y": 1.0}).data[0].x) == 2
    plot_shap_local_mpl(c, 0.9, path=tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 5000
