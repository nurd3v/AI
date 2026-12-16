"""Сквозной конвейер: запись + стимулы → предобработка → признаки → скоринг.

Единая точка входа для CLI, дашборда и протокола.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import __version__
from .config import config_hash
from .features import extract_features, windows_warnings
from .loaders import Recording
from .preprocess import Processed, process
from .scoring import CATEGORY_LABELS, ScoringResult, score_session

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

    def results_table(self) -> pd.DataFrame:
        """Таблица ФТ-06: стимул → тип → признаки → балл → категория (ML — позже)."""
        st = self.scoring.stimuli[["stim_idx", "chart_score", "question_total", "category"]]
        return self.features.merge(st, on="stim_idx", how="left")

    def summary(self) -> dict:
        sc = self.scoring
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
            "test_category": sc.category,
            "test_category_label": CATEGORY_LABELS[sc.category],
            "questions": [
                {"question_id": r.question_id, "total": r.total, "n_scored": int(r.n_scored),
                 "n_excluded": int(r.n_excluded), "category": r.category,
                 "category_label": CATEGORY_LABELS[r.category]}
                for r in sc.questions.itertuples()],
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
        (out / "summary.json").write_text(json.dumps(self.summary(), ensure_ascii=False, indent=2),
                                          encoding="utf-8")
        return out


def run_pipeline(rec: Recording, stimuli: pd.DataFrame, cfg: dict,
                 artifacts: pd.DataFrame | None = None) -> PipelineResult:
    """Полный анализ сессии. artifacts — исправленная вручную таблица артефактов (или None)."""
    t0 = time.perf_counter()
    proc = process(rec, cfg, artifacts=artifacts)
    feats = extract_features(proc, stimuli, cfg)
    scoring = score_session(feats, cfg)
    warns = list(rec.warnings) + windows_warnings(feats)
    if not (stimuli["type"] == "R").any():
        warns.append("В разметке нет проверочных вопросов (R) — сравнительный скоринг невозможен.")
    if not (stimuli["type"] == "C").any():
        warns.append("В разметке нет контрольных вопросов (C) — сравнительный скоринг невозможен.")
    n_exc = int((scoring.pairs["excluded"] != "").sum())
    if n_exc:
        warns.append(f"Из скоринга исключено пар R–C по компонентам: {n_exc} (артефакты / нет C).")
    return PipelineResult(rec, stimuli, proc, feats, scoring, cfg, warns,
                          time.perf_counter() - t0, datetime.now().isoformat(timespec="seconds"))
