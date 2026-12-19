"""Слой обработки: предобработка сигналов (ТЗ, ФТ-02).

Порядок:
  1. Пропуски (NaN): короткие интерполируются, длинные — артефакт «gap».
  2. Разметка артефактов по физиологическим правилам (а)–(в) — НЕ удаление.
  3. Участки артефактов «перекрываются» линейной интерполяцией только для фильтрации,
     чтобы скачки не «звенели» в соседние окна; исходный сигнал не меняется.
  4. Фильтрация на исходной частоте и приведение к частоте анализа.
  5. КГР: разложение на тонику/фазику. ФПГ: пики → ряд ЧСС и амплитуды волны (4 Гц).

Таблица артефактов (type, channel, start, end, source) — источник истины: маски
строятся из неё, поэтому ручную правку можно применить повторным вызовом process().
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

from .loaders import Recording

ARTIFACT_COLUMNS = ["type", "channel", "start", "end", "source"]
PHYS_CHANNELS = ("eda", "ppg", "resp")


# ================================================================ утилиты
def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Непрерывные отрезки True: список (начало, конец) — конец не включается."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def mask_to_intervals(mask, fs: float, pad_s: float = 0.0, t_max: float | None = None):
    """Маска на сетке fs → список интервалов (с), расширенных на pad_s и слитых."""
    out: list[list[float]] = []
    for s, e in runs(mask):
        a, b = max(0.0, s / fs - pad_s), e / fs + pad_s
        if t_max is not None:
            b = min(b, t_max)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def intervals_mask(artifacts: pd.DataFrame, channel: str, t: np.ndarray) -> np.ndarray:
    """Маска артефактов канала на временной сетке t."""
    m = np.zeros(len(t), bool)
    if artifacts is None or not len(artifacts):
        return m
    for a in artifacts[artifacts["channel"] == channel].itertuples():
        m |= (t >= a.start) & (t < a.end)
    return m


def butter_filter(x: np.ndarray, fs: float, kind: str, cutoff, order: int) -> np.ndarray:
    """Баттерворт нулевой фазы (sosfiltfilt). kind: lowpass / highpass / bandpass."""
    nyq = fs / 2
    cut = np.atleast_1d(cutoff).astype(float)
    if kind == "bandpass" and cut[1] >= nyq:          # верхняя граница выше Найквиста
        kind, cut = "highpass", cut[:1]
    if kind == "lowpass" and cut[0] >= nyq:
        return x.copy()
    wn = cut / nyq
    sos = butter(order, wn if kind == "bandpass" else float(wn[0]), btype=kind, output="sos")
    return sosfiltfilt(sos, x)


def bridge(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Заменяет отмеченные и NaN-отсчёты линейной интерполяцией между краями."""
    y = np.asarray(x, float).copy()
    bad = mask | ~np.isfinite(y)
    if bad.all():
        raise ValueError("В канале нет ни одного пригодного отсчёта")
    if bad.any():
        idx = np.arange(len(y))
        y[bad] = np.interp(idx[bad], idx[~bad], y[~bad])
    return y


def _moving_std(x: np.ndarray, win: int) -> np.ndarray:
    """Скользящее СКО по центрированному окну (через кумулятивные суммы)."""
    win = max(2, int(win))
    s = pd.Series(x)
    return s.rolling(win, center=True, min_periods=1).std().fillna(0).to_numpy()


def eda_decompose(y: np.ndarray, fs: float, method: str = "min_envelope",
                  window_s: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Разложение КГР на тоническую и фазическую компоненты.

    min_envelope (по умолчанию): тоника — скользящий минимум за window_s, сглаженный
        скользящим средним того же окна и ограниченный сверху самим сигналом;
        фазика = сигнал − тоника (≥ 0). Нелинейный метод: в отличие от ФВЧ нулевой фазы
        не даёт провала перед реакцией и не занижает её амплитуду.
    Другие значения передаются в neurokit2.eda_phasic (highpass, smoothmedian, cvxeda).
    """
    if method == "min_envelope":
        w = max(3, int(round(window_s * fs)))
        s = pd.Series(y)
        tonic = s.rolling(w, center=True, min_periods=1).min()
        tonic = tonic.rolling(w, center=True, min_periods=1).mean().to_numpy()
        tonic = np.minimum(tonic, y)
        return tonic, y - tonic
    import neurokit2 as nk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dec = nk.eda_phasic(y, sampling_rate=fs, method=method)
    return dec["EDA_Tonic"].to_numpy(), dec["EDA_Phasic"].to_numpy()


# ================================================================ 1. пропуски
def fill_gaps(x: np.ndarray, fs: float, kind: str, max_gap_s: float,
              max_total_fraction: float) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Интерполирует пропуски по правилу ФТ-02.

    Возвращает (сигнал, неинтерполированные отрезки). Пропуск интерполируется, если он
    не длиннее max_gap_s, суммарная доля пропусков ≤ max_total_fraction и с обеих сторон
    есть данные. kind: linear (КГР) или cubic (ФПГ/дыхание).
    """
    y = np.asarray(x, float).copy()
    nan = np.isnan(y)
    if not nan.any():
        return y, []
    allowed = nan.mean() <= max_total_fraction
    left_over = []
    ctx = int(fs)                                   # контекст для сплайна: 1 с
    for s, e in runs(nan):
        if not allowed or (e - s) / fs > max_gap_s or s == 0 or e == len(y):
            left_over.append((s, e))
            continue
        if kind == "cubic":
            idx = np.r_[max(0, s - ctx):s, e:min(len(y), e + ctx)]
            idx = idx[np.isfinite(y[idx])]
            if len(idx) >= 4:
                y[s:e] = CubicSpline(idx, y[idx])(np.arange(s, e))
                continue
        y[s:e] = np.interp(np.arange(s, e), [s - 1, e], [y[s - 1], y[e]])
    return y, left_over


# ================================================================ 2. артефакты
def detect_artifacts(rec: Recording, cfg: dict) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    """Разметка артефактов на исходной частоте.

    Возвращает (таблица артефактов, сигналы с заполненными короткими пропусками, отчёт).
    """
    P = cfg["preprocessing"]
    A, I = P["artifacts"], P["interpolation"]
    fs, dur = rec.fs, rec.duration
    rows: list[dict] = []
    filled: dict[str, np.ndarray] = {}
    report: dict = {"gaps": {}}

    def add(mask, typ, channels):
        for a, b in mask_to_intervals(mask, fs, A["pad_s"], dur):
            for ch in channels:
                rows.append({"type": typ, "channel": ch, "start": a, "end": b, "source": "auto"})

    for ch in rec.channels:
        x = rec.signals[ch].to_numpy(float)
        kind = "linear" if ch in ("eda", "mov") else "cubic"
        y, left = fill_gaps(x, fs, kind, I["max_gap_s"], I["max_total_fraction"])
        nan_frac = float(np.isnan(x).mean())
        report["gaps"][ch] = {"fraction": nan_frac, "n_runs": len(runs(np.isnan(x))),
                              "not_interpolated": len(left)}
        m = np.zeros(len(x), bool)
        for s, e in left:
            m[s:e] = True
        add(m, "gap", [ch])
        filled[ch] = y

        # (в) залипание датчика — только ФПГ/дыхание: медленная КГР при квантовании АЦП
        # может законно держаться на одном значении, её насыщение ловит правило диапазона
        if ch in ("ppg", "resp"):
            fin = np.where(np.isfinite(y), y, 0.0)
            flat = _moving_std(fin, A["flatline_window_s"] * fs) < A["flatline_std"]
            add(flat & np.isfinite(y), "flatline", [ch])

    if "eda" in filled:
        y = filled["eda"]
        k = max(1, int(round(A["slope_window_s"] * fs)))
        slope = np.zeros_like(y)
        slope[k:] = np.abs(y[k:] - y[:-k]) / (k / fs)          # (а) скорость изменения
        jump = np.nan_to_num(slope) > A["eda_max_slope_us_per_s"]
        # отмечаем весь шаг разности, а не только его конец
        jump = np.convolve(jump, np.ones(k + 1), mode="full")[k:k + len(y)] > 0
        add(jump, "eda_jump", ["eda"])
        lo, hi = A["eda_range_us"]                             # (в) диапазон
        add(np.isfinite(y) & ((y <= lo) | (y >= hi)), "eda_range", ["eda"])

    if "mov" in filled:                                        # (б) канал движения
        mv = np.nan_to_num(filled["mov"] - np.nanmedian(filled["mov"]))
        rms = _moving_std(mv, A["mov_rms_window_s"] * fs)
        level = np.median(rms) or 1e-12
        phys = [c for c in rec.channels if c in PHYS_CHANNELS] + ["mov"]
        add(rms > A["mov_threshold"] * level, "movement", phys)

    art = merge_artifacts(pd.DataFrame(rows, columns=ARTIFACT_COLUMNS))
    for ch in rec.channels:
        sub = art[art["channel"] == ch]
        report.setdefault("artifact_fraction", {})[ch] = float((sub["end"] - sub["start"]).sum() / dur)
    return art, filled, report


def merge_artifacts(art: pd.DataFrame) -> pd.DataFrame:
    """Сливает пересекающиеся интервалы одного канала, типы объединяет через «+»."""
    if not len(art):
        return art.reset_index(drop=True)
    out = []
    for (ch, src), g in art.sort_values("start").groupby(["channel", "source"], sort=False):
        cur = None
        for r in g.itertuples():
            if cur and r.start <= cur["end"]:
                cur["end"] = max(cur["end"], r.end)
                if r.type not in cur["type"].split("+"):
                    cur["type"] += "+" + r.type
            else:
                if cur:
                    out.append(cur)
                cur = {"type": r.type, "channel": ch, "start": r.start, "end": r.end, "source": src}
        out.append(cur)
    return (pd.DataFrame(out, columns=ARTIFACT_COLUMNS)
            .sort_values(["start", "channel"]).reset_index(drop=True))


# ================================================================ 3–5. обработка
@dataclass
class Channel:
    """Обработанный канал на сетке частоты анализа."""
    name: str
    fs: float
    t: np.ndarray
    clean: np.ndarray
    artifact: np.ndarray
    extra: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Processed:
    channels: dict[str, Channel]
    hr: pd.DataFrame | None          # 4 Гц: time, hr_bpm, ppg_amp, artifact
    beats: pd.DataFrame | None       # time, ibi_s, hr_bpm, amp, valid
    artifacts: pd.DataFrame
    report: dict
    duration: float

    def display_frame(self, fs: float = 32.0) -> pd.DataFrame:
        """Все обработанные ряды на общей сетке — для графиков."""
        t = np.arange(0, self.duration, 1 / fs)
        out = {"time": t}
        for name, ch in self.channels.items():
            out[name] = np.interp(t, ch.t, ch.clean)
            for k, v in ch.extra.items():
                out[f"{name}_{k}"] = np.interp(t, ch.t, v)
        if self.hr is not None:
            out["hr"] = np.interp(t, self.hr["time"], self.hr["hr_bpm"])
            out["ppg_amp"] = np.interp(t, self.hr["time"], self.hr["ppg_amp"])
        return pd.DataFrame(out)


def _resample(t_src, x, fs_new, duration):
    t = np.arange(0, duration, 1 / fs_new)
    return t, np.interp(t, t_src, x)


def extract_beats(ppg: np.ndarray, fs: float, artifact: np.ndarray, cfg_ppg: dict) -> pd.DataFrame:
    """Пики пульсовой волны → интервалы, ЧСС и амплитуда каждого удара."""
    import neurokit2 as nk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        peaks = np.asarray(nk.ppg_findpeaks(ppg, sampling_rate=fs)["PPG_Peaks"], int)
    if len(peaks) < 3:
        return pd.DataFrame(columns=["time", "ibi_s", "hr_bpm", "amp", "valid"])
    starts = np.r_[max(0, peaks[0] - int(0.5 * fs)), peaks[:-1]]
    amp = np.array([ppg[p] - ppg[s:p + 1].min() for s, p in zip(starts, peaks)])
    ibi = np.r_[np.nan, np.diff(peaks) / fs]
    hr = 60.0 / ibi
    lo, hi = cfg_ppg["hr_range_bpm"]
    med = pd.Series(hr).rolling(5, center=True, min_periods=1).median().to_numpy()
    valid = (np.isfinite(hr) & (hr >= lo) & (hr <= hi)
             & (np.abs(hr - med) <= cfg_ppg["hr_max_jump"] * med))
    # удар недостоверен, если он или предыдущий попадают в артефакт
    in_art = artifact[peaks] | artifact[np.r_[peaks[0], peaks[:-1]]]
    valid &= ~in_art
    return pd.DataFrame({"time": peaks / fs, "ibi_s": ibi, "hr_bpm": hr, "amp": amp,
                         "valid": valid})


def process(rec: Recording, cfg: dict, artifacts: pd.DataFrame | None = None) -> Processed:
    """Полная предобработка записи. artifacts — готовая (например, исправленная вручную)
    таблица артефактов; если None, артефакты размечаются автоматически."""
    P = cfg["preprocessing"]
    auto, filled, report = detect_artifacts(rec, cfg)
    if artifacts is None:
        artifacts = auto
    fs, dur = rec.fs, rec.duration
    t_src = rec.signals["time"].to_numpy()
    chans: dict[str, Channel] = {}
    hr_df = beats = None

    for ch in rec.channels:
        mask = intervals_mask(artifacts, ch, t_src)       # NaN bridge перекрывает всегда
        x = bridge(filled[ch], mask)
        fs_a = float(P["analysis_fs"].get(ch, 32))
        if ch == "eda":
            E = P["eda"]
            y = butter_filter(x, fs, "lowpass", E["lowpass_hz"], E["order"])
        elif ch == "ppg":
            y = butter_filter(x, fs, "bandpass", P["ppg"]["band_hz"], P["ppg"]["order"])
        elif ch == "resp":
            y = butter_filter(x, fs, "bandpass", P["resp"]["band_hz"], P["resp"]["order"])
        else:                                          # mov: только приведение частоты
            y = butter_filter(x, fs, "lowpass", fs_a / 2 * 0.9, 4)
        t, y = _resample(t_src, y, fs_a, dur)
        art = intervals_mask(artifacts, ch, t)
        extra = {}
        if ch == "eda":
            tonic, phasic = eda_decompose(y, fs_a, P["eda"]["phasic_method"],
                                          P["eda"]["tonic_window_s"])
            extra = {"tonic": tonic, "phasic": phasic}
        chans[ch] = Channel(ch, fs_a, t, y, art, extra)

        if ch == "ppg":
            beats = extract_beats(y, fs_a, art, P["ppg"])
            g = np.arange(0, dur, 1 / P["ppg"]["hr_fs"])
            v = beats[beats["valid"]]
            if len(v) >= 2:
                hr_df = pd.DataFrame({
                    "time": g,
                    "hr_bpm": np.interp(g, v["time"], v["hr_bpm"]),
                    "ppg_amp": np.interp(g, v["time"], v["amp"]),
                    "artifact": intervals_mask(artifacts, "ppg", g),
                })
            report["beats"] = {"n": int(len(beats)), "valid": int(beats["valid"].sum())}

    for ch in rec.channels:                    # доля по фактически применённой таблице
        sub = artifacts[artifacts["channel"] == ch]
        report.setdefault("artifact_fraction", {})[ch] = float((sub["end"] - sub["start"]).sum() / dur)
    return Processed(chans, hr_df, beats, artifacts.reset_index(drop=True), report, dur)
