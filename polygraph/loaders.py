"""Слой ввода: загрузка сигналов и разметки стимулов (ТЗ, раздел 5, ФТ-01)."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

STIMULUS_TYPES = ("N", "R", "C", "O")
STIMULI_COLUMNS = ["onset", "answer_time", "question_id", "type", "chart", "text"]

DEFAULT_ALIASES = {
    "eda": ["eda", "gsr", "kgr", "кгр", "scr"],
    "ppg": ["ppg", "bvp", "pulse", "фпг"],
    "resp": ["resp", "rsp", "breath", "дыхание"],
    "mov": ["mov", "acc", "motion", "emg"],
}


class DataValidationError(ValueError):
    """Ошибка входных данных с понятным пользователю сообщением."""


@dataclass
class Recording:
    """Запись сигналов с единой частотой дискретизации.

    signals — DataFrame с колонкой «time» (с) и каналами с каноническими именами
    (eda, ppg, resp, mov). Пропуски хранятся как NaN.
    """
    signals: pd.DataFrame
    fs: float
    source: str = ""
    sha256: str = ""
    channel_map: dict[str, str] = field(default_factory=dict)  # канон -> исходное имя
    warnings: list[str] = field(default_factory=list)
    annotations: pd.DataFrame | None = None   # аннотации EDF+ (onset, duration, text)

    @property
    def channels(self) -> list[str]:
        return [c for c in self.signals.columns if c != "time"]

    @property
    def duration(self) -> float:
        return float(len(self.signals) / self.fs)


def _read_bytes(src) -> tuple[bytes, str]:
    """Принимает путь, bytes или file-like (например, загрузку Streamlit)."""
    if isinstance(src, (str, Path)):
        p = Path(src)
        if not p.exists():
            raise DataValidationError(f"Файл не найден: {p}")
        return p.read_bytes(), p.name
    if isinstance(src, bytes):
        return src, "<bytes>"
    data = src.read()
    return (data.encode("utf-8") if isinstance(data, str) else data), getattr(src, "name", "<upload>")


def _detect_sep(text: str) -> str:
    header = text.lstrip("﻿").splitlines()[0] if text.strip() else ""
    return ";" if header.count(";") > header.count(",") else ","


def _read_csv(raw: bytes, name: str) -> pd.DataFrame:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1251")
    if not text.strip():
        raise DataValidationError(f"Файл «{name}» пуст.")
    try:
        df = pd.read_csv(io.StringIO(text), sep=_detect_sep(text))
    except pd.errors.ParserError as e:
        raise DataValidationError(f"Не удалось разобрать CSV «{name}»: {e}") from e
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise DataValidationError(f"В файле «{name}» нет строк с данными.")
    return df


def _to_numeric(series: pd.Series, col: str, name: str) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    bad = num.isna() & series.notna() & (series.astype(str).str.strip() != "")
    if bad.any():
        first = int(np.flatnonzero(bad.to_numpy())[0])
        raise DataValidationError(
            f"«{name}», колонка «{col}»: нечисловые значения в {int(bad.sum())} строках "
            f"(первая — строка {first + 2}: «{series.iloc[first]}»)."
        )
    return num


def load_signals_csv(src, fs: float | None = None, aliases: dict | None = None,
                     channel_map: dict[str, str] | None = None) -> Recording:
    """Загружает CSV сигналов (п. 5.1).

    fs — частота дискретизации, обязательна, если нет колонки «time».
    channel_map — явное сопоставление {канон: имя колонки}; иначе по aliases.
    """
    raw, name = _read_bytes(src)
    df = _read_csv(raw, name)
    warnings: list[str] = []
    lower = {c.lower(): c for c in df.columns}

    # --- время и частота дискретизации ---
    if "time" in lower:
        t = _to_numeric(df[lower["time"]], "time", name).to_numpy(dtype=float)
        if np.isnan(t).any():
            raise DataValidationError(f"«{name}»: в колонке time есть пустые значения.")
        dt = np.diff(t)
        if len(t) < 2 or (dt <= 0).any():
            raise DataValidationError(f"«{name}»: значения time должны строго возрастать.")
        med = float(np.median(dt))
        if np.max(np.abs(dt - med)) > 0.05 * med:
            raise DataValidationError(
                f"«{name}»: неравномерная дискретизация по time. Разные частоты каналов "
                "в одном CSV не поддерживаются — используйте EDF.")
        fs_file = (len(t) - 1) / (t[-1] - t[0])  # точнее, чем 1/медиана шага при округлённом time
        if fs is not None and abs(fs - fs_file) > 0.01 * fs:
            warnings.append(f"Указанная частота {fs} Гц не совпадает с колонкой time "
                            f"({fs_file:.2f} Гц); используется значение из файла.")
        fs = fs_file
        time = t - t[0]
    else:
        if fs is None or fs <= 0:
            raise DataValidationError(
                f"«{name}»: нет колонки time — укажите частоту дискретизации вручную.")
        time = np.arange(len(df)) / fs

    # --- сопоставление каналов ---
    aliases = aliases or DEFAULT_ALIASES
    mapping: dict[str, str] = {}
    if channel_map:
        for canon, col in channel_map.items():
            if col not in df.columns:
                raise DataValidationError(f"«{name}»: нет колонки «{col}» для канала {canon}.")
            mapping[canon] = col
    else:
        for col in df.columns:
            if col.lower() == "time":
                continue
            canon = next((k for k, al in aliases.items() if col.lower() in al), None)
            if canon is None:
                warnings.append(f"Колонка «{col}» не распознана как канал и пропущена.")
            elif canon in mapping:
                warnings.append(f"Колонка «{col}» дублирует канал {canon} и пропущена.")
            else:
                mapping[canon] = col
    if not mapping:
        raise DataValidationError(
            f"«{name}»: не найдено ни одного канала. Ожидаются колонки вида "
            "eda/gsr, ppg/bvp, resp — или задайте сопоставление вручную.")

    out = pd.DataFrame({"time": time})
    for canon, col in mapping.items():
        vals = _to_numeric(df[col], col, name)
        if vals.isna().all():
            raise DataValidationError(f"«{name}»: канал «{col}» пуст.")
        out[canon] = vals.to_numpy(dtype=float)
    for req in ("eda", "ppg"):
        if req not in mapping:
            warnings.append(f"Нет обязательного канала {req.upper()} — часть анализа недоступна.")

    return Recording(signals=out, fs=float(fs), source=name,
                     sha256=hashlib.sha256(raw).hexdigest(), channel_map=mapping,
                     warnings=warnings)


def load_signals(src, fs: float | None = None, aliases: dict | None = None,
                 channel_map: dict[str, str] | None = None) -> Recording:
    """CSV или EDF/EDF+ — по расширению имени файла (или загрузки)."""
    name = str(src) if isinstance(src, (str, Path)) else getattr(src, "name", "")
    if name.lower().endswith(".edf"):
        from .edf import load_signals_edf
        return load_signals_edf(src, aliases=aliases, channel_map=channel_map)
    return load_signals_csv(src, fs=fs, aliases=aliases, channel_map=channel_map)


def load_stimuli_csv(src, duration: float | None = None,
                     default_answer_delay: float = 4.0) -> pd.DataFrame:
    """Загружает разметку стимулов (п. 5.3) и проверяет её.

    duration — длина записи в секундах; стимулы за её пределами — ошибка.
    """
    raw, name = _read_bytes(src)
    df = _read_csv(raw, name)
    df.columns = [c.lower() for c in df.columns]

    missing = [c for c in ("onset", "question_id", "type") if c not in df.columns]
    if missing:
        raise DataValidationError(f"«{name}»: нет обязательных колонок: {', '.join(missing)}.")

    out = pd.DataFrame()
    out["onset"] = _to_numeric(df["onset"], "onset", name)
    if out["onset"].isna().any():
        raise DataValidationError(f"«{name}»: в колонке onset есть пустые значения.")

    if "answer_time" in df.columns:
        out["answer_time"] = _to_numeric(df["answer_time"], "answer_time", name)
    else:
        out["answer_time"] = np.nan
    out["answer_time"] = out["answer_time"].fillna(out["onset"] + default_answer_delay)
    if (out["answer_time"] < out["onset"]).any():
        raise DataValidationError(f"«{name}»: answer_time раньше onset.")

    out["question_id"] = df["question_id"].astype(str).str.strip()
    out["type"] = df["type"].astype(str).str.strip().str.upper()
    bad = ~out["type"].isin(STIMULUS_TYPES)
    if bad.any():
        rows = ", ".join(str(i + 2) for i in np.flatnonzero(bad.to_numpy())[:5])
        raise DataValidationError(
            f"«{name}»: недопустимый тип вопроса в строках {rows}. Допустимо: N, R, C, O.")

    if "chart" in df.columns:
        chart = _to_numeric(df["chart"], "chart", name).fillna(1)
        if (chart != chart.round()).any() or (chart < 1).any():
            raise DataValidationError(f"«{name}»: chart должен быть целым числом ≥ 1.")
        out["chart"] = chart.astype(int)
    else:
        out["chart"] = 1
    out["text"] = df["text"].fillna("").astype(str) if "text" in df.columns else ""

    if (out["onset"] < 0).any():
        raise DataValidationError(f"«{name}»: отрицательное время стимула.")
    if duration is not None:
        late = out["onset"] > duration
        if late.any():
            raise DataValidationError(
                f"«{name}»: {int(late.sum())} стимул(ов) начинаются после конца записи "
                f"(длина записи {duration:.1f} с, максимальный onset {out['onset'].max():.1f} с).")

    dup = out.duplicated(["question_id", "chart"])
    if dup.any():
        raise DataValidationError(
            f"«{name}»: повтор вопроса в одном предъявлении: "
            f"{', '.join(out.loc[dup, 'question_id'].head(5))}.")

    return out.sort_values("onset", kind="stable").reset_index(drop=True)[STIMULI_COLUMNS]


def save_stimuli_csv(stimuli: pd.DataFrame, path: str | Path) -> None:
    stimuli[STIMULI_COLUMNS].to_csv(path, index=False, float_format="%.3f")
