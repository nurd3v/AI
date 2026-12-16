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


def evaluate_detection(features: pd.DataFrame, truth_reactions: pd.DataFrame,
                       latency_tol_s: float = 0.5) -> dict:
    """Метрика раздела 7 ТЗ: доля заложенных реакций КГР, найденных с ошибкой
    латентности ≤ latency_tol_s. Стимулы с артефактом КГР исключаются.

    Дополнительно: ложные срабатывания (реакция найдена там, где не заложена — обычно
    это спонтанные реакции генератора) и согласие остальных признаков с истиной
    (ранговая корреляция Спирмена по стимулам без артефактов канала).
    """
    df = features.merge(truth_reactions[["stim_idx", "present", "eda_latency_s", "eda_amp_us",
                                         "hr_delta_bpm", "ppg_amp_drop", "resp_suppression"]],
                        on="stim_idx", suffixes=("", "_true"))
    ok = ~df["art_eda"]
    planted = df[ok & df["present"] & (df["eda_amp_us"] > 0)]   # реакция проявлена в КГР
    lat_err = (planted["eda_latency"] - planted["eda_latency_s"]).abs()
    hit = planted["eda_detected"] & (lat_err <= latency_tol_s)
    empty = df[ok & ~df["present"]]
    res = {
        "n_planted": int(len(planted)),
        "detected": float(planted["eda_detected"].mean()) if len(planted) else np.nan,
        "detected_latency_ok": float(hit.mean()) if len(planted) else np.nan,
        "latency_mae_s": float(lat_err[planted["eda_detected"]].mean()),
        "amp_ratio_median": float((planted["eda_amp"] / planted["eda_amp_us"])
                                  [planted["eda_detected"]].median()),
        "false_detection_rate": float(empty["eda_detected"].mean()) if len(empty) else np.nan,
    }

    def spearman(col_est, col_true, art):
        sub = df[~df[art] & df[col_est].notna()] if art in df else df[df[col_est].notna()]
        if len(sub) < 3:
            return np.nan
        return float(sub[col_est].rank().corr(sub[col_true].rank()))

    res["rho_eda_amp"] = spearman("eda_amp", "eda_amp_us", "art_eda")
    if "hr_delta_mean" in df:
        res["rho_hr_delta_mean"] = spearman("hr_delta_mean", "hr_delta_bpm", "art_ppg")
        res["rho_hr_delta_max"] = spearman("hr_delta_max", "hr_delta_bpm", "art_ppg")
        res["rho_ppg_amp_drop"] = spearman("ppg_amp_drop", "ppg_amp_drop_true", "art_ppg")
    if "resp_suppression" in df:
        res["rho_resp_suppression"] = spearman("resp_suppression", "resp_suppression_true",
                                               "art_resp")
    return res
