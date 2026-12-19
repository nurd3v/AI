"""ML-модуль детекции стрессовой реакции (ТЗ, ФТ-05) — урезанный MVP: только синтетика.

Задача: бинарная классификация окна стимула «реакция / нет» по признакам ФТ-03.
Метка — была ли в окне заложена генератором реакция (`present`). Тип вопроса модели
не передаётся: она должна оценивать реакцию по сигналу, а не по априорной вероятности
реакции на R/C/N, иначе ML перестал бы быть независимым от скоринга показателем.

Валидация — GroupKFold по сессиям (сессия = «испытуемый»), подбор гиперпараметров —
внутренним GroupKFold только на обучающей части. Модель принимается, только если
F1 (macro) выше всех базовых решений: мажоритарный класс, порог по амплитуде КГР,
логистическая регрессия.
"""
from __future__ import annotations

import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__
from .config import config_hash

# Понятные названия признаков — для SHAP в интерфейсе и протоколе
FEATURE_LABELS = {
    "eda_detected": "КГР: реакция найдена", "eda_amp": "КГР: амплитуда",
    "eda_latency": "КГР: латентность", "eda_rise": "КГР: время нарастания",
    "eda_half_recovery": "КГР: 50 % восстановления", "eda_duration": "КГР: длительность",
    "eda_area": "КГР: площадь", "hr_delta_mean": "ЧСС: среднее изменение",
    "hr_delta_max": "ЧСС: макс. изменение", "ppg_amp_drop": "Пульс: падение амплитуды",
    "resp_rll_ratio": "Дыхание: длина линии / до", "resp_suppression": "Дыхание: подавление",
    "resp_amp_ratio": "Дыхание: амплитуда / до", "resp_max_interval": "Дыхание: макс. пауза",
    "eda_amp_z": "КГР: амплитуда (z в сессии)", "hr_delta_max_z": "ЧСС: макс. изменение (z)",
    "ppg_amp_drop_z": "Пульс: падение амплитуды (z)",
    "resp_suppression_z": "Дыхание: подавление (z)",
}

MODEL_NAMES = {"majority": "Мажоритарный класс", "eda_threshold": "Порог по амплитуде КГР",
               "logreg": "Логистическая регрессия", "lgbm": "LightGBM"}


# ================================================================ датасет
def build_dataset(cfg: dict, sessions_per_scenario: int | None = None,
                  seed_start: int | None = None, progress=None) -> pd.DataFrame:
    """Признаки по стимулам из синтетических сессий + метка и группа (сессия)."""
    from .loaders import Recording
    from .pipeline import run_pipeline
    from .synth import SCENARIOS, generate_session

    M = cfg["ml"]
    n = sessions_per_scenario or M["train_sessions_per_scenario"]
    seed0 = M["train_seed_start"] if seed_start is None else seed_start
    noises, profiles = M["train_noise"], M.get("train_profiles", ["default"])
    parts, k = [], 0
    for sc in SCENARIOS:
        for i in range(n):
            seed = seed0 + k
            noise = noises[k % len(noises)]
            profile = profiles[i % len(profiles)]
            s = generate_session(sc, seed=seed, cfg=cfg, noise=noise, profile=profile)
            res = run_pipeline(Recording(s.signals, s.fs), s.stimuli, cfg, ml_model=None)
            f = res.features.merge(s.reactions[["stim_idx", "present", "strength"]], on="stim_idx")
            f["label"] = f["present"].astype(int)
            f["session"] = f"{sc}_{seed}"
            f["scenario"], f["noise"], f["profile"] = sc, noise, profile
            parts.append(f)
            k += 1
            if progress:
                progress(k, n * len(SCENARIOS))
    df = pd.concat(parts, ignore_index=True)
    art_cols = [c for c in df.columns if c.startswith("art_")]
    df["any_artifact"] = df[art_cols].any(axis=1)
    return df


def training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Строки для обучения и оценки: без артефактов (признаки недостоверны)."""
    return df[~df["any_artifact"]].reset_index(drop=True)


def _X(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return df[features].astype(float)


# ================================================================ модели
class EdaThreshold(ClassifierMixin, BaseEstimator):
    """Базовое решение (б): «реакция», если амплитуда КГР ≥ порога.
    Порог подбирается на обучающей части по F1 (macro)."""

    def __init__(self, feature: str = "eda_amp"):
        self.feature = feature

    def fit(self, X, y):
        x = np.nan_to_num(np.asarray(X[self.feature], float))
        y = np.asarray(y)
        cands = np.unique(np.r_[0.0, np.quantile(x, np.linspace(0, 1, 101))])
        scores = [f1_score(y, (x >= c).astype(int), average="macro", zero_division=0)
                  for c in cands]
        self.threshold_ = float(cands[int(np.argmax(scores))])
        self.scale_ = float(np.std(x)) or 1.0
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        x = np.nan_to_num(np.asarray(X[self.feature], float))
        p = 1.0 / (1.0 + np.exp(-(x - self.threshold_) / (0.1 * self.scale_)))
        return np.c_[1 - p, p]

    def predict(self, X):
        x = np.nan_to_num(np.asarray(X[self.feature], float))
        return (x >= self.threshold_).astype(int)


def make_model(name: str, cfg: dict):
    seed = cfg["ml"]["random_seed"]
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "eda_threshold":
        return EdaThreshold()
    if name == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000, random_state=seed))
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        base = LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1, deterministic=True,
                              force_row_wise=True)
        return GridSearchCV(base, cfg["ml"]["lgbm_grid"], scoring="f1_macro",
                            cv=GroupKFold(n_splits=cfg["ml"]["inner_folds"]), n_jobs=1)
    raise ValueError(name)


def _fit(model, X, y, groups):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(model, GridSearchCV):
            return model.fit(X, y, groups=groups)
        return model.fit(X, y)


def _metrics(y, pred, proba) -> dict:
    return {
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, proba) if len(np.unique(y)) > 1 else np.nan,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
    }


# ================================================================ оценка
def cross_validate(df: pd.DataFrame, cfg: dict, models=tuple(MODEL_NAMES)) -> dict:
    """Внешний GroupKFold по сессиям; для каждой модели — метрики по фолдам,
    среднее ± СКО и суммарная матрица ошибок. Проверяет, что сессии не пересекаются."""
    M = cfg["ml"]
    feats = M["features"]
    d = training_rows(df)
    X, y, g = _X(d, feats), d["label"].to_numpy(), d["session"].to_numpy()
    folds = list(GroupKFold(n_splits=M["outer_folds"]).split(X, y, g))
    report: dict = {"n_rows": int(len(d)), "n_sessions": int(d["session"].nunique()),
                    "positive_rate": float(y.mean()), "folds": M["outer_folds"], "models": {}}
    report["by_profile"] = {}
    for name in models:
        per_fold, cm = [], np.zeros((2, 2), int)
        oof_pred, oof_proba = np.zeros(len(y), int), np.zeros(len(y))
        for tr, te in folds:
            assert not set(g[tr]) & set(g[te]), "утечка: сессия в обучении и тесте"
            m = _fit(make_model(name, cfg), X.iloc[tr], y[tr], g[tr])
            pred = m.predict(X.iloc[te])
            proba = m.predict_proba(X.iloc[te])[:, 1]
            oof_pred[te], oof_proba[te] = pred, proba
            per_fold.append(_metrics(y[te], pred, proba))
            cm += confusion_matrix(y[te], pred, labels=[0, 1])
        pf = pd.DataFrame(per_fold)
        report["models"][name] = {
            "mean": pf.mean().round(4).to_dict(), "std": pf.std().round(4).to_dict(),
            "per_fold": pf.round(4).to_dict("records"), "confusion_matrix": cm.tolist(),
        }
        if "profile" in d:                     # разбивка по профилям генератора (out-of-fold)
            for prof, idx in d.groupby("profile").groups.items():
                idx = np.asarray(idx)
                report["by_profile"].setdefault(prof, {})[name] = {
                    k: round(float(v), 4) for k, v in
                    _metrics(y[idx], oof_pred[idx], oof_proba[idx]).items()}
    if "lgbm" in models:
        best = report["models"]["lgbm"]["mean"]["f1_macro"]
        base = {k: v["mean"]["f1_macro"] for k, v in report["models"].items() if k != "lgbm"}
        report["accepted"] = bool(all(best > v for v in base.values()))
        report["target_f1"] = 0.85
        report["meets_target"] = bool(best >= 0.85)
    return report


# ================================================================ финальная модель
def train_final(df: pd.DataFrame, cfg: dict) -> dict:
    """Обучает LightGBM на всех строках (гиперпараметры — внутренним GroupKFold)."""
    M = cfg["ml"]
    d = training_rows(df)
    X = _X(d, M["features"])
    search = _fit(make_model("lgbm", cfg), X, d["label"].to_numpy(), d["session"].to_numpy())
    model = search.best_estimator_
    shap_values, _ = _shap(model, X)
    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=M["features"])
    return {
        "model": model, "features": list(M["features"]),
        # глобальная важность: среднее |SHAP| по обучающим окнам (логит-шкала)
        "global_importance": importance.sort_values(ascending=False).round(4).to_dict(),
        "best_params": search.best_params_, "inner_cv_f1": float(search.best_score_),
        "software_version": __version__, "config_hash": config_hash(cfg),
        "random_seed": M["random_seed"], "created": datetime.now().isoformat(timespec="seconds"),
        "n_rows": int(len(d)), "n_sessions": int(d["session"].nunique()),
        "data": "синтетика polygraph.synth (урезанный MVP, без публичных датасетов)",
    }


def save_model(bundle: dict, path: str | Path) -> Path:
    import joblib
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, p)
    return p


def load_model(path: str | Path) -> dict | None:
    import joblib
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent.parent / p
    return joblib.load(p) if p.exists() else None


def predict_proba(bundle: dict, features: pd.DataFrame) -> np.ndarray:
    """Вероятность стрессовой реакции (0…1) для каждой строки таблицы признаков."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bundle["model"].predict_proba(_X(features, bundle["features"]))[:, 1]


def _shap(model, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    import shap
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = shap.TreeExplainer(model)
        sv = ex.shap_values(X)
    if isinstance(sv, list):              # старые версии shap: список по классам
        sv = sv[1]
    base = np.asarray(ex.expected_value, float).ravel()[-1]
    return np.asarray(sv, float), float(base)


def explain(bundle: dict, features: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """SHAP-вклад каждого признака в логит вероятности реакции для каждой строки.
    base + сумма вкладов = логит; > 0 — признак повышает вероятность реакции."""
    sv, base = _shap(bundle["model"], _X(features, bundle["features"]))
    return pd.DataFrame(sv, columns=bundle["features"], index=features.index), base


def report_table(report: dict) -> pd.DataFrame:
    rows = []
    for k, v in report["models"].items():
        m, s = v["mean"], v["std"]
        row = {"Модель": MODEL_NAMES[k],
               **{c: f"{m[c]:.3f} ± {s[c]:.3f}" for c in
                  ("f1_macro", "roc_auc", "precision", "recall")}}
        for prof, res in report.get("by_profile", {}).items():
            row[f"F1 [{prof}]"] = f"{res[k]['f1_macro']:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def train_command(cfg: dict, out_model: str | Path, report_path: str | Path,
                  dataset_path: str | Path | None = None, reuse: bool = False,
                  sessions_per_scenario: int | None = None, log=print) -> dict:
    """Всё обучение одной командой: датасет → CV с базовыми решениями → финальная модель."""
    import json
    t0 = time.perf_counter()
    dp = Path(dataset_path) if dataset_path else None
    if reuse and dp and dp.exists():
        df = pd.read_csv(dp)
        log(f"Датасет загружен: {dp} ({len(df)} строк)")
    else:
        df = build_dataset(cfg, sessions_per_scenario,
                           progress=lambda k, n: log(f"  сессия {k}/{n}") if k % 15 == 0 else None)
        if dp:
            dp.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(dp, index=False)
    log(f"Строк: {len(df)}, сессий: {df['session'].nunique()}, "
        f"с артефактами (исключены): {int(df['any_artifact'].sum())}")
    report = cross_validate(df, cfg)
    bundle = train_final(df, cfg)
    bundle["cv_report"] = report
    save_model(bundle, out_model)
    report["final_model"] = {k: v for k, v in bundle.items() if k not in ("model", "cv_report")}
    log("Глобальная важность признаков (среднее |SHAP|): " + ", ".join(
        f"{FEATURE_LABELS.get(k, k)} {v:.2f}" for k, v in list(bundle["global_importance"].items())[:5]))
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                 encoding="utf-8")
    return report
