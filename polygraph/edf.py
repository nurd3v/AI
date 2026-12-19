"""Загрузка сигналов из EDF / EDF+ (ТЗ, п. 5.2) и разметки стимулов из аннотаций EDF+.

- Каналы и частоты читаются из заголовка; каналы сопоставляются с типами (eda/ppg/resp/mov)
  по меткам так же, как колонки CSV (config io.channel_aliases), либо явно (channel_map).
- Разные частоты по каналам поддерживаются: все выбранные каналы приводятся к общей сетке
  с наибольшей из их частот (линейная интерполяция); дальше предобработка, как обычно,
  переводит каждый канал на его частоту анализа (по умолчанию 32 Гц КГР/дыхание, 128 Гц ФПГ).
- Аннотации EDF+ превращаются в разметку стимулов, если их текст соответствует п. 5.3:
    «R5»                           — question_id; тип — первая буква (N/R/C/O);
    «R5;R», «R5;R;2», «R5;R;2;Вы …» — question_id; type; chart; text (разделитель «;» или «,»);
  chart, если не указан, — номер повтора вопроса; длительность аннотации, если задана, —
  время до ответа (answer_time = onset + duration). Прочие аннотации пропускаются
  с предупреждением.
Чтение — библиотека edfio (pyEDFlib под Python 3.13/Windows не собирается).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .loaders import (DEFAULT_ALIASES, STIMULUS_TYPES, DataValidationError, Recording,
                      _read_bytes, load_stimuli_csv)

EDF_SUFFIXES = (".edf",)


def _match_label(label: str, aliases: dict) -> str | None:
    low = label.strip().lower()
    for canon, al in aliases.items():                 # точное совпадение
        if low in al:
            return canon
    tokens = set(re.split(r"[^0-9a-zа-яё]+", low)) - {""}
    for canon, al in aliases.items():                 # слово метки: «EDA L», «Resp chest»
        if tokens & set(al):
            return canon
    return None


def read_edf_bytes(raw: bytes, name: str):
    from edfio import read_edf
    try:
        edf = read_edf(raw, lazy_load_data=False, header_encoding="latin-1")
    except Exception as e:  # noqa: BLE001 — edfio бросает разные исключения на битый заголовок
        raise DataValidationError(
            f"«{name}»: файл не читается как EDF/EDF+ — заголовок повреждён или это файл "
            "другого формата. Для таблиц используйте CSV.") from e
    if not getattr(edf, "is_continuous", True):
        raise DataValidationError(f"«{name}»: прерывистые записи EDF+D не поддерживаются.")
    return edf


def load_signals_edf(src, aliases: dict | None = None,
                     channel_map: dict[str, str] | None = None) -> Recording:
    """Загружает EDF/EDF+. Аннотации сохраняются в rec.annotations (onset, duration, text)."""
    raw, name = _read_bytes(src)
    edf = read_edf_bytes(raw, name)
    warnings: list[str] = []
    sigs = {s.label.strip(): s for s in edf.signals}
    aliases = aliases or DEFAULT_ALIASES

    mapping: dict[str, str] = {}
    if channel_map:
        for canon, label in channel_map.items():
            if label not in sigs:
                raise DataValidationError(f"«{name}»: нет канала «{label}» для {canon}. "
                                          f"Каналы файла: {', '.join(sigs)}.")
            mapping[canon] = label
    else:
        for label in sigs:
            canon = _match_label(label, aliases)
            if canon is None:
                warnings.append(f"Канал «{label}» не распознан и пропущен.")
            elif canon in mapping:
                warnings.append(f"Канал «{label}» дублирует {canon} и пропущен.")
            else:
                mapping[canon] = label
    if not mapping:
        raise DataValidationError(
            f"«{name}»: не найдено ни одного канала. Метки каналов: {', '.join(sigs) or 'нет'}. "
            "Ожидаются метки вида EDA/GSR, PPG/BVP, Resp — или задайте сопоставление вручную.")

    rates = {c: float(sigs[l].sampling_frequency) for c, l in mapping.items()}
    if any(r <= 0 for r in rates.values()):
        raise DataValidationError(f"«{name}»: в заголовке нулевая частота дискретизации.")
    fs = max(rates.values())
    duration = min(len(sigs[l].data) / rates[c] for c, l in mapping.items())
    if duration <= 0:
        raise DataValidationError(f"«{name}»: в файле нет отсчётов сигналов.")
    t = np.arange(int(round(duration * fs))) / fs
    out = pd.DataFrame({"time": t})
    for canon, label in mapping.items():
        x = np.asarray(sigs[label].data, float)
        tx = np.arange(len(x)) / rates[canon]
        out[canon] = x[:len(t)] if rates[canon] == fs else np.interp(t, tx, x)
    if len(set(rates.values())) > 1:
        warnings.append("Разные частоты каналов (" + ", ".join(
            f"{c} {r:g} Гц" for c, r in rates.items()) + f") приведены к общей сетке {fs:g} Гц.")
    for req in ("eda", "ppg"):
        if req not in mapping:
            warnings.append(f"Нет обязательного канала {req.upper()} — часть анализа недоступна.")

    annotations = pd.DataFrame(
        [{"onset": float(a.onset), "duration": a.duration, "text": str(a.text).strip()}
         for a in edf.annotations if str(a.text).strip()],
        columns=["onset", "duration", "text"])
    return Recording(signals=out, fs=fs, source=name, sha256=hashlib.sha256(raw).hexdigest(),
                     channel_map=mapping, warnings=warnings, annotations=annotations)


def _parse_annotation(text: str) -> dict | None:
    parts = [p.strip() for p in re.split(r"[;,]", text, maxsplit=3)]
    qid = parts[0]
    if not re.fullmatch(r"[\w-]+", qid) or not re.search(r"\d", qid):
        return None
    typ = parts[1].upper() if len(parts) > 1 and parts[1] else qid[0].upper()
    if typ not in STIMULUS_TYPES:
        return None
    row = {"question_id": qid, "type": typ}
    if len(parts) > 2 and parts[2]:
        row["chart"] = parts[2]
    if len(parts) > 3:
        row["text"] = parts[3]
    return row


def stimuli_from_annotations(rec: Recording, default_answer_delay: float = 4.0
                             ) -> tuple[pd.DataFrame | None, list[str]]:
    """Аннотации EDF+ → разметка стимулов п. 5.3 (или None, если подходящих нет)."""
    ann = rec.annotations
    if ann is None or not len(ann):
        return None, []
    rows, skipped = [], []
    for a in ann.itertuples():
        r = _parse_annotation(a.text)
        if r is None:
            skipped.append(a.text)
            continue
        row = {"onset": a.onset, **r}
        if a.duration is not None and np.isfinite(a.duration) and a.duration > 0:
            row["answer_time"] = a.onset + float(a.duration)   # длительность = до ответа
        rows.append(row)
    warns = []
    if skipped:
        warns.append(f"Аннотаций EDF+ не в формате стимулов (пропущены): {len(skipped)} — "
                     + ", ".join(f"«{s}»" for s in skipped[:5]))
    if not rows:
        return None, warns
    df = pd.DataFrame(rows).sort_values("onset", kind="stable")
    if "chart" not in df or df["chart"].isna().any():
        rep = df.groupby("question_id").cumcount() + 1
        df["chart"] = df["chart"].fillna(rep) if "chart" in df else rep
    csv = df.to_csv(index=False).encode("utf-8")
    try:
        stim = load_stimuli_csv(csv, duration=rec.duration,
                                default_answer_delay=default_answer_delay)
    except DataValidationError as e:
        raise DataValidationError(str(e).replace("«<bytes>»", f"Аннотации «{rec.source}»")) from e
    return stim, warns


def write_edf(path: str | Path, signals: pd.DataFrame, fs: float, stimuli: pd.DataFrame | None = None,
              rates: dict[str, float] | None = None, labels: dict[str, str] | None = None,
              units: dict[str, str] | None = None) -> Path:
    """Пишет EDF+ (для примеров и тестов): каналы с собственными частотами (rates — целевая
    частота канала, делитель исходной), стимулы — аннотациями «R5;R;2» с длительностью до
    ответа. NaN заполняются
    линейной интерполяцией: EDF не хранит пропуски."""
    from edfio import Edf, EdfAnnotation, EdfSignal
    labels = {"eda": "EDA", "ppg": "PPG", "resp": "Resp", "mov": "Motion", **(labels or {})}
    units = {"eda": "uS", "ppg": "au", "resp": "au", "mov": "au", **(units or {})}
    chans = [c for c in signals.columns if c != "time"]
    n_sec = int(len(signals) / fs)                     # EDF: целое число записей по 1 с
    out = []
    for ch in chans:
        r = float((rates or {}).get(ch, fs))
        step = fs / r
        if abs(step - round(step)) > 1e-9:
            raise ValueError(f"Частота {ch} {r} Гц должна делить {fs} Гц")
        x = signals[ch].to_numpy(float)[: int(n_sec * fs)]
        if np.isnan(x).any():
            idx, ok = np.arange(len(x)), ~np.isnan(x)
            x = np.interp(idx, idx[ok], x[ok])
        x = x[:: int(round(step))]
        lo, hi = float(x.min()), float(x.max())
        pad = max((hi - lo) * 0.05, 1e-3)
        out.append(EdfSignal(x, sampling_frequency=r, label=labels.get(ch, ch),
                             physical_dimension=units.get(ch, ""),
                             physical_range=(lo - pad, hi + pad)))
    ann = []
    if stimuli is not None:
        for s in stimuli.itertuples():
            dur = float(s.answer_time - s.onset) if np.isfinite(s.answer_time) else None
            ann.append(EdfAnnotation(float(s.onset), dur, f"{s.question_id};{s.type};{int(s.chart)}"))
    edf = Edf(out, annotations=ann, data_record_duration=1.0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    edf.write(path)
    return path
