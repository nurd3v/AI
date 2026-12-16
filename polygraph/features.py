"""Окна анализа и признаки реакций по каналам (ТЗ, ФТ-03).

Результат — таблица «стимул × признак». Знак признаков выбран так, чтобы
большее значение означало более сильную реакцию там, где это возможно
(eda_amp, hr_delta_*, ppg_amp_drop, resp_suppression).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .preprocess import Processed

# Ведущие признаки каналов (используются в скоринге, ML и z-нормализации)
# hr_delta_max, а не hr_delta_mean (ТЗ): на синтетике ранговая корреляция с заложенной
# реакцией 0.88 против 0.77 — среднее за 15 с разбавляется дыхательной аритмией.
KEY_FEATURES = ["eda_amp", "hr_delta_max", "ppg_amp_drop", "resp_suppression"]
FEATURE_CHANNEL = {"eda_amp": "eda", "hr_delta_max": "ppg", "ppg_amp_drop": "ppg",
                   "resp_suppression": "resp"}


# ================================================================ помощники
def _sl(t: np.ndarray, a: float, b: float) -> slice:
    """Индексы отсчётов с a ≤ t < b (t — равномерная возрастающая сетка)."""
    return slice(int(np.searchsorted(t, a)), int(np.searchsorted(t, b)))


def _mean(x: np.ndarray, t: np.ndarray, a: float, b: float) -> float:
    seg = x[_sl(t, a, b)]
    return float(np.nanmean(seg)) if len(seg) else np.nan


def _any(mask: np.ndarray, t: np.ndarray, a: float, b: float) -> bool:
    return bool(mask[_sl(t, a, b)].any())


# ================================================================ КГР
def eda_response(t: np.ndarray, phasic: np.ndarray, onset: float, end: float,
                 latency=(0.5, 5.0), min_amp: float = 0.02, recovery_max_s: float = 30.0,
                 onset_slope_frac: float = 0.3) -> dict:
    """Ищет реакцию КГР в окне [onset, end).

    Кандидат — пик фазики. Начало реакции — первый момент после минимума перед пиком,
    когда скорость роста достигает onset_slope_frac от максимальной на фронте. (Сам минимум
    не годится: ФНЧ нулевой фазы даёт небольшой провал перед резким фронтом, и минимум
    систематически оказывается на 0.3–0.4 с раньше истинного начала.)
    Реакция засчитывается, если начало попадает в окно латентности, а амплитуда
    (пик − значение в точке начала) ≥ min_amp. Из нескольких выбирается наибольшая.
    """
    fs = 1.0 / (t[1] - t[0])
    s = _sl(t, onset, end)
    seg = phasic[s]
    out = {"eda_detected": False, "eda_amp": 0.0, "eda_latency": np.nan, "eda_rise": np.nan,
           "eda_duration": np.nan, "eda_half_recovery": np.nan, "eda_area": 0.0}
    if len(seg) < 3:
        return out
    peaks, _ = find_peaks(seg, prominence=min_amp / 2)
    d = np.gradient(seg)
    best = None
    prev = 0
    for p in peaks:
        lo = prev + int(np.argmin(seg[prev:p + 1]))
        prev = p
        if p - lo < 2:
            continue
        rise = d[lo:p]
        tr = lo + int(np.argmax(rise >= onset_slope_frac * rise.max()))
        lat = tr / fs
        amp = seg[p] - seg[tr]
        if latency[0] <= lat <= latency[1] and amp >= min_amp and (best is None or amp > best[2]):
            best = (tr, p, amp)
    if best is None:
        return out
    tr, p, amp = best
    i0 = s.start
    base = seg[tr]
    # 50 %-восстановление ищем по всей записи (может выйти за окно)
    tail = phasic[i0 + p:min(len(phasic), i0 + p + int(recovery_max_s * fs))]
    rec = np.flatnonzero(tail <= base + amp / 2)
    above = np.clip(seg[tr:] - base, 0, None)
    out.update({
        "eda_detected": True, "eda_amp": float(amp), "eda_latency": tr / fs,
        "eda_rise": (p - tr) / fs,
        "eda_half_recovery": rec[0] / fs if len(rec) else np.nan,
        "eda_duration": (p - tr + rec[0]) / fs if len(rec) else np.nan,
        "eda_area": float(above.sum() / fs),
    })
    return out


# ================================================================ дыхание
def breaths(t: np.ndarray, resp: np.ndarray, min_breath_s: float = 1.5) -> pd.DataFrame:
    """Вдохи: время пика, амплитуда (пик − предшествующий минимум), интервал до предыдущего."""
    fs = 1.0 / (t[1] - t[0])
    q75, q25 = np.percentile(resp, [75, 25])
    peaks, _ = find_peaks(resp, distance=max(1, int(min_breath_s * fs)),
                          prominence=0.3 * (q75 - q25))
    if len(peaks) < 2:
        return pd.DataFrame(columns=["time", "amp", "interval"])
    starts = np.r_[0, peaks[:-1]]
    amp = np.array([resp[p] - resp[a:p + 1].min() for a, p in zip(starts, peaks)])
    return pd.DataFrame({"time": t[peaks], "amp": amp,
                         "interval": np.r_[np.nan, np.diff(t[peaks])]})


def _max_interval(br: pd.DataFrame, onset: float, end: float) -> float:
    """Самый длинный интервал между соседними событиями, пересекающийся с [onset, end)."""
    if br is None or not len(br):
        return np.nan
    t_prev = br["time"] - br["interval"]
    cross = br[(br["time"] > onset) & (t_prev < end)]
    return float(cross["interval"].max()) if len(cross) else np.nan


def resp_features(t, resp, br: pd.DataFrame, onset, end, pre, win,
                  br_troughs: pd.DataFrame | None = None) -> dict:
    """Признаки дыхания. br — вдохи (пики), br_troughs — выдохи (впадины, breaths(-resp)):
    задержка на вдохе видна по впадинам, на выдохе — по пикам."""
    fs = 1.0 / (t[1] - t[0])

    def rll(a, b):              # длина линии на секунду
        seg = resp[_sl(t, a, b)]
        return float(np.abs(np.diff(seg)).sum() * fs / max(1, len(seg) - 1)) if len(seg) > 1 else np.nan

    w_end = min(onset + win[1], end)
    rll_post, rll_pre = rll(onset + win[0], w_end), rll(onset + pre[0], onset + pre[1])
    in_post = br[(br["time"] >= onset + win[0]) & (br["time"] < w_end)]
    in_pre = br[(br["time"] >= onset + pre[0]) & (br["time"] < onset + pre[1])]
    # задержка дыхания: самый длинный интервал между пиками или между впадинами
    max_int = np.nanmax([_max_interval(br, onset, end), _max_interval(br_troughs, onset, end)])
    amp_ratio = (in_post["amp"].mean() / in_pre["amp"].mean()
                 if len(in_post) and len(in_pre) else np.nan)
    ratio = rll_post / rll_pre if rll_pre and rll_pre > 0 else np.nan
    return {
        "resp_rll": rll_post, "resp_rll_pre": rll_pre, "resp_rll_ratio": ratio,
        # подавление дыхания = реакция; > 0 — линия дыхания короче, чем до стимула
        "resp_suppression": 1.0 - ratio if np.isfinite(ratio) else np.nan,
        "resp_amp_ratio": amp_ratio,
        "resp_max_interval": float(max_int),
        "resp_interval_pre": float(in_pre["interval"].mean()) if len(in_pre) else np.nan,
    }


# ================================================================ таблица признаков
def extract_features(proc: Processed, stimuli: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Признаки по каждому стимулу. Флаги art_<канал> — окно пересекает артефакт канала;
    такие значения остаются в таблице, но исключаются из скоринга."""
    F = cfg["features"]
    pre, cpre, rpre = F["pre_window_s"], F["cardio_pre_window_s"], F["resp_pre_window_s"]
    post = F["post_window_s"]
    ch = proc.channels
    onsets = stimuli["onset"].to_numpy(float)
    next_on = np.r_[onsets[1:], np.inf]

    hr = None
    if proc.hr is not None:
        hr = proc.hr.copy()
        k = max(1, int(F["ppg_amp_smooth_s"] * 4))
        hr["ppg_amp_s"] = hr["ppg_amp"].rolling(k, center=True, min_periods=1).mean()
        t_hr = hr["time"].to_numpy()
    br = brt = None
    if "resp" in ch:
        br = breaths(ch["resp"].t, ch["resp"].clean, F["resp_min_breath_s"])
        brt = breaths(ch["resp"].t, -ch["resp"].clean, F["resp_min_breath_s"])

    rows = []
    for i, st in enumerate(stimuli.itertuples(index=False)):
        on = float(st.onset)
        end = min(on + post[1], next_on[i], proc.duration)
        row = {"stim_idx": i, "question_id": st.question_id, "type": st.type,
               "chart": int(st.chart), "onset": on, "window_end": end,
               "window_truncated": bool(end < on + post[1] - 1e-9)}

        if "eda" in ch:
            e = ch["eda"]
            row.update(eda_response(e.t, e.extra["phasic"], on + post[0], end, F["eda_latency_s"],
                                    F["eda_min_amplitude_us"], F["eda_recovery_max_s"],
                                    F["eda_onset_slope_frac"]))
            row["eda_tonic_pre"] = _mean(e.clean, e.t, on + pre[0], on + pre[1])
            row["art_eda"] = _any(e.artifact, e.t, on + pre[0], end)

        if hr is not None:
            h = hr["hr_bpm"].to_numpy()
            a = hr["ppg_amp_s"].to_numpy()
            hr_pre = _mean(h, t_hr, on + cpre[0], on + cpre[1])
            seg = _sl(t_hr, on + post[0], end)
            amp_pre = _mean(a, t_hr, on + cpre[0], on + cpre[1])
            row.update({
                "hr_pre": hr_pre,
                "hr_delta_mean": float(np.mean(h[seg])) - hr_pre if seg.stop > seg.start else np.nan,
                "hr_delta_max": float(np.max(h[seg])) - hr_pre if seg.stop > seg.start else np.nan,
                "ppg_amp_min_rel": float(np.min(a[seg])) / amp_pre if seg.stop > seg.start else np.nan,
            })
            row["ppg_amp_drop"] = 1.0 - row["ppg_amp_min_rel"]
            row["art_ppg"] = _any(hr["artifact"].to_numpy(), t_hr, on + cpre[0], end)

        if br is not None:
            r = ch["resp"]
            row.update(resp_features(r.t, r.clean, br, on, end, rpre, F["resp_window_s"], brt))
            row["art_resp"] = _any(r.artifact, r.t, on + rpre[0], end)
        rows.append(row)

    return add_session_z(pd.DataFrame(rows))


def add_session_z(df: pd.DataFrame, cols=KEY_FEATURES) -> pd.DataFrame:
    """z-оценка ведущих признаков в пределах сессии (для сравнения между людьми / ML).
    Стимулы с артефактом канала в расчёт среднего и СКО не входят."""
    out = df.copy()
    for c in cols:
        if c not in out:
            continue
        art_col = f"art_{FEATURE_CHANNEL[c]}"
        ok = ~out[art_col].astype(bool) if art_col in out else pd.Series(True, index=out.index)
        x = out.loc[ok, c]
        sd = x.std()
        out[f"{c}_z"] = (out[c] - x.mean()) / sd if sd and np.isfinite(sd) else 0.0
    return out


def windows_warnings(features: pd.DataFrame) -> list[str]:
    """Предупреждения об обрезанных окнах (ФТ-03)."""
    tr = features[features["window_truncated"]]
    return [f"Окно стимула {r.question_id} (предъявление {r.chart}) обрезано до "
            f"{r.window_end - r.onset:.1f} с: следующий стимул начинается раньше."
            for r in tr.itertuples()]
