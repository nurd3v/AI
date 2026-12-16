"""Оценка конвейера на синтетике относительно истинной разметки генератора."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocess import Processed, intervals_mask


def _overlaps(a0, a1, df: pd.DataFrame) -> bool:
    return bool(((df["start"] < a1) & (df["end"] > a0)).any())


def evaluate_preprocessing(truth_artifacts: pd.DataFrame, truth_reactions: pd.DataFrame,
                           truth_hr: pd.DataFrame | None, proc: Processed,
                           max_gap_s: float = 1.0, tolerance_s: float = 1.0) -> dict:
    """Метрики предобработки.

    artifact_recall — доля истинных артефактов (кроме коротких пропусков, которые должны
        интерполироваться), пересекающихся с автоматической отметкой того же канала;
    false_artifact_fraction — доля записи, отмеченная как артефакт вне истинных (± tolerance);
    scr_false_flag — доля заложенных реакций КГР, ложно отмеченных как артефакт;
    hr_mae_bpm — средняя абсолютная ошибка ЧСС вне артефактов.
    """
    auto = proc.artifacts
    res: dict = {}

    ta = truth_artifacts.copy()
    must = ta[~((ta["type"] == "gap") & (ta["end"] - ta["start"] <= max_gap_s))]
    hits = [_overlaps(r.start, r.end, auto[auto["channel"] == r.channel]) for r in must.itertuples()]
    res["artifact_recall"] = float(np.mean(hits)) if hits else 1.0
    res["n_truth_artifacts"] = len(must)

    fa = {}
    for name, ch in proc.channels.items():
        t = ch.t
        truth_m = np.zeros(len(t), bool)
        for r in ta[ta["channel"] == name].itertuples():
            truth_m |= (t >= r.start - tolerance_s) & (t < r.end + tolerance_s)
        fa[name] = float((ch.artifact & ~truth_m).mean())
    res["false_artifact_fraction"] = fa

    eda_auto = auto[auto["channel"] == "eda"]
    eda_truth = ta[ta["channel"] == "eda"]
    flagged = []
    for r in truth_reactions[truth_reactions["present"]].itertuples():
        a0, a1 = r.eda_onset_s, r.eda_onset_s + r.eda_rise_s + 1.0
        if _overlaps(a0 - tolerance_s, a1 + tolerance_s, eda_truth):
            continue                                  # рядом настоящий артефакт
        flagged.append(_overlaps(a0, a1, eda_auto))
    res["scr_false_flag"] = float(np.mean(flagged)) if flagged else 0.0

    if truth_hr is not None and proc.hr is not None:
        est = np.interp(truth_hr["time"], proc.hr["time"], proc.hr["hr_bpm"])
        ok = ~intervals_mask(auto, "ppg", truth_hr["time"].to_numpy())
        ok &= ~intervals_mask(ta, "ppg", truth_hr["time"].to_numpy())
        err = np.abs(est - truth_hr["hr_bpm"].to_numpy())[ok]
        res["hr_mae_bpm"] = float(err.mean())
        res["hr_p95_err_bpm"] = float(np.percentile(err, 95))
    if proc.beats is not None and len(proc.beats):
        res["beats_valid_fraction"] = float(proc.beats["valid"].mean())
    return res
