"""Сквозной конвейер: запись + стимулы → предобработка → признаки → скоринг.

Единая точка входа для CLI, дашборда и протокола.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import config_hash
from .features import extract_features, windows_warnings
from .loaders import Recording
from .manual import TEST_TARGET, ManualEdits
from .preprocess import Processed, detect_artifacts, process
from .scoring import (CATEGORY_LABELS, NOT_SIGNIFICANT, SIGNIFICANT, ScoringResult,
                      score_session)

DISCLAIMER = ("Результат автоматизированного вспомогательного анализа физиологических реакций. "
              "Не является заключением о правдивости и не имеет юридической силы. "
              "Окончательная оценка выполняется специалистом.")


@dataclass
class PipelineResult:
    recording: Recording
    stimuli: pd.DataFrame
    processed: Processed
    features: pd.DataFrame
    scoring: ScoringResult
    cfg: dict
    warnings: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    created: str = ""
    ml_proba: np.ndarray | None = None      # вероятность стрессовой реакции, 0…1
    ml_info: dict | None = None             # сведения о модели (без самой модели)
    ml_shap: pd.DataFrame | None = None     # SHAP по строкам таблицы признаков (логит)
    ml_shap_base: float | None = None       # базовое значение (логит среднего ответа)
    manual: ManualEdits = field(default_factory=ManualEdits)  # ручные правки специалиста

    @property
    def test_category(self) -> str:
        return self.manual.category(TEST_TARGET, self.scoring.category)

    def results_table(self) -> pd.DataFrame:
        """Таблица ФТ-06: стимул → тип → признаки → балл → вероятность ML → категория
        и пометка «требует внимания» при расхождении ML и сравнительного балла.
        category — итоговая (с учётом ручных правок), category_auto — по баллу;
        «требует внимания» сравнивает ML именно с автоматической категорией."""
        st = self.scoring.stimuli[["stim_idx", "chart_score", "question_total", "category"]]
        t = self.features.merge(st, on="stim_idx", how="left")
        t["category_auto"] = t["category"]
        is_r = t["type"] == "R"
        t.loc[is_r, "category"] = [self.manual.category(q, c) for q, c in
                                   zip(t.loc[is_r, "question_id"], t.loc[is_r, "category_auto"])]
        t["category_manual"] = is_r & (t["category"] != t["category_auto"])
        art = t[[c for c in t.columns if c.startswith("art_")]].any(axis=1)
        if self.ml_proba is not None:
            M = self.cfg["ml"]
            t["ml_proba"] = self.ml_proba
            t["ml_unreliable"] = art.to_numpy()      # признаки окна задеты артефактом
            cat = t["category_auto"]
            t["attention"] = (((cat == NOT_SIGNIFICANT) & (t["ml_proba"] > M["attention_high"]))
                              | ((cat == SIGNIFICANT) & (t["ml_proba"] < M["attention_low"])))
        else:
            t["ml_proba"], t["ml_unreliable"], t["attention"] = np.nan, art.to_numpy(), False
        return t

    def top_contributions(self, stim_idx: int, n: int = 6) -> pd.DataFrame:
        """Признаки с наибольшим по модулю SHAP-вкладом для одного стимула."""
        if self.ml_shap is None:
            return pd.DataFrame(columns=["feature", "value", "shap"])
        from .ml import FEATURE_LABELS
        row = self.ml_shap.iloc[stim_idx]
        top = row.reindex(row.abs().sort_values(ascending=False).index[:n])
        vals = self.features.iloc[stim_idx]
        return pd.DataFrame({"feature": top.index,
                             "label": [FEATURE_LABELS.get(f, f) for f in top.index],
                             "value": [vals[f] for f in top.index], "shap": top.to_numpy()})

    def summary(self) -> dict:
        sc, man = self.scoring, self.manual
        test_cat = self.test_category
        return {
            "software_version": __version__,
            "config_hash": config_hash(self.cfg),
            "created": self.created,
            "input_file": self.recording.source,
            "input_sha256": self.recording.sha256,
            "duration_s": round(self.recording.duration, 2),
            "fs": self.recording.fs,
            "n_stimuli": int(len(self.stimuli)),
            "components": sc.components,
            "test_total": sc.total,
            "test_category": test_cat,
            "test_category_label": CATEGORY_LABELS[test_cat],
            "test_category_auto": sc.category,
            "test_category_manual": test_cat != sc.category,
            "questions": [
                {"question_id": r.question_id, "total": r.total, "n_scored": int(r.n_scored),
                 "n_excluded": int(r.n_excluded),
                 "category": man.category(r.question_id, r.category),
                 "category_label": CATEGORY_LABELS[man.category(r.question_id, r.category)],
                 "category_auto": r.category,
                 "category_manual": man.category(r.question_id, r.category) != r.category}
                for r in sc.questions.itertuples()],
            "ml_model": self.ml_info,
            "ml_attention": [
                {"question_id": r.question_id, "chart": int(r.chart),
                 "ml_proba": round(float(r.ml_proba), 3), "category": r.category_auto}
                for r in self.results_table().query("attention").itertuples()],
            "manual_changes": man.log,
            "manual_artifacts": {"removed": len(man.removed), "added": len(man.added)},
            "warnings": self.warnings,
            "elapsed_s": round(self.elapsed_s, 2),
            "disclaimer": DISCLAIMER,
        }

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.results_table().to_csv(out / "features.csv", index=False, float_format="%.5f")
        self.scoring.pairs.to_csv(out / "scoring_pairs.csv", index=False, float_format="%.4f")
        self.scoring.questions.to_csv(out / "scoring_questions.csv", index=False)
        self.processed.artifacts.to_csv(out / "artifacts.csv", index=False, float_format="%.3f")
        (out / "manual_edits.json").write_text(self.manual.to_json(), encoding="utf-8")
        (out / "summary.json").write_text(json.dumps(self.summary(), ensure_ascii=False, indent=2),
                                          encoding="utf-8")
        return out


_MODEL_CACHE: dict = {}


def _auto_model(cfg: dict):
    from .ml import load_model
    path = cfg["ml"]["model_path"]
    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = load_model(path)
    return _MODEL_CACHE[path]


def run_pipeline(rec: Recording, stimuli: pd.DataFrame, cfg: dict,
                 artifacts: pd.DataFrame | None = None, ml_model="auto",
                 manual: ManualEdits | None = None) -> PipelineResult:
    """Полный анализ сессии. artifacts — готовая таблица артефактов (или None — автоматическая);
    manual — ручные правки специалиста: применяются к этой таблице и к категориям.
    ml_model: "auto" — модель из cfg.ml.model_path (если обучена), None — без ML,
    либо загруженный пакет модели (ml.load_model)."""
    t0 = time.perf_counter()
    manual = manual or ManualEdits()
    man_warns: list[str] = []
    if manual.removed or manual.added:
        base = artifacts if artifacts is not None else detect_artifacts(rec, cfg)[0]
        artifacts, man_warns = manual.apply_artifacts(base)
    proc = process(rec, cfg, artifacts=artifacts)
    feats = extract_features(proc, stimuli, cfg)
    scoring = score_session(feats, cfg)
    warns = list(rec.warnings) + man_warns + windows_warnings(feats)
    if not (stimuli["type"] == "R").any():
        warns.append("В разметке нет проверочных вопросов (R) — сравнительный скоринг невозможен.")
    if not (stimuli["type"] == "C").any():
        warns.append("В разметке нет контрольных вопросов (C) — сравнительный скоринг невозможен.")
    n_exc = int((scoring.pairs["excluded"] != "").sum())
    if n_exc:
        warns.append(f"Из скоринга исключено пар R–C по компонентам: {n_exc} (артефакты / нет C).")
    bundle = _auto_model(cfg) if isinstance(ml_model, str) else ml_model
    proba = info = shap_df = shap_base = None
    if bundle is not None:
        from .ml import explain, predict_proba
        proba = predict_proba(bundle, feats)
        shap_df, shap_base = explain(bundle, feats)
        info = {k: bundle.get(k) for k in ("software_version", "created", "config_hash",
                                           "n_sessions", "best_params", "data",
                                           "global_importance")}
        info["cv_f1_macro"] = bundle.get("cv_report", {}).get("models", {}).get(
            "lgbm", {}).get("mean", {}).get("f1_macro")
    elif ml_model == "auto":
        warns.append("ML-модель не обучена (python -m polygraph train) — вероятность не показана.")
    return PipelineResult(rec, stimuli, proc, feats, scoring, cfg, warns,
                          time.perf_counter() - t0, datetime.now().isoformat(timespec="seconds"),
                          proba, info, shap_df, shap_base, manual)
