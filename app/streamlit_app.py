"""Дашборд специалиста (дни 1–2: загрузка/генерация, предобработка, просмотр сессии).

Запуск: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polygraph.config import load_config  # noqa: E402
from polygraph.loaders import (DataValidationError, Recording, load_signals_csv,  # noqa: E402
                               load_stimuli_csv)
from polygraph.preprocess import process  # noqa: E402
from polygraph.synth import generate_session  # noqa: E402
from polygraph.viz import TYPE_NAMES, plot_session_plotly  # noqa: E402

DISCLAIMER = ("Результат автоматизированного вспомогательного анализа физиологических реакций. "
              "Не является заключением о правдивости и не имеет юридической силы. "
              "Окончательная оценка выполняется специалистом.")

st.set_page_config(page_title="ИИ-полиграф MVP", layout="wide")
st.title("Анализ физиологических реакций")
st.caption(DISCLAIMER)

with st.sidebar:
    source = st.radio("Источник данных", ["Синтетическая сессия", "Файлы CSV"])
    if source == "Синтетическая сессия":
        scenario = st.selectbox("Сценарий", ["r_gt_c", "c_gt_r", "equal"],
                                format_func={"r_gt_c": "R > C", "c_gt_r": "C > R",
                                             "equal": "нет различий"}.get)
        seed = st.number_input("Seed", value=42, step=1)
        noise = st.selectbox("Шум", ["low", "moderate", "high"], index=1)
    else:
        sig_file = st.file_uploader("Сигналы (CSV)", type="csv")
        stim_file = st.file_uploader("Разметка стимулов (CSV)", type="csv")
        fs = st.number_input("Частота, Гц (если нет колонки time)", value=0.0, min_value=0.0)
    view_mode = st.radio("Показать", ["После предобработки", "Исходные сигналы"])


@st.cache_data
def _synthetic(scenario, seed, noise):
    s = generate_session(scenario, seed=int(seed), noise=noise)
    return s.signals, s.stimuli, s.artifacts, s.meta


@st.cache_data
def _process(signals, fs):
    p = process(Recording(signals, fs), load_config())
    return p.display_frame(), p.artifacts, p.report


try:
    if source == "Синтетическая сессия":
        signals, stimuli, truth_artifacts, meta = _synthetic(scenario, seed, noise)
        fs_rec = meta["fs"]
        st.info(f"Синтетика: {meta['duration_s']:.0f} с, {meta['n_stimuli']} стимулов, "
                f"частота {meta['fs']:.0f} Гц, истинных артефактов: {len(truth_artifacts)}.")
    else:
        if sig_file is None:
            st.stop()
        rec = load_signals_csv(sig_file, fs=fs or None)
        for w in rec.warnings:
            st.warning(w)
        signals, fs_rec = rec.signals, rec.fs
        stimuli = load_stimuli_csv(stim_file, duration=rec.duration) if stim_file else None
        st.info(f"{rec.source}: {rec.duration:.0f} с, {rec.fs:.1f} Гц, "
                f"каналы {', '.join(rec.channels)}, SHA-256 {rec.sha256[:12]}…")
except DataValidationError as e:
    st.error(str(e))
    st.stop()

frame, artifacts, report = _process(signals, fs_rec)
if view_mode == "После предобработки":
    fr = report["artifact_fraction"]
    st.caption("Оранжевым — участки, автоматически отмеченные как артефакты (не удалены; "
               "реакции на них исключаются из скоринга). Доля записи: "
               + ", ".join(f"{k} {v * 100:.1f}%" for k, v in fr.items()))
    st.plotly_chart(plot_session_plotly(frame, stimuli, artifacts), width="stretch")
    with st.expander(f"Артефакты ({len(artifacts)})"):
        st.dataframe(artifacts, hide_index=True, width="stretch")
else:
    st.plotly_chart(plot_session_plotly(signals, stimuli), width="stretch")
if stimuli is not None:
    st.subheader("Стимулы")
    view = stimuli.assign(type=stimuli["type"].map(lambda t: f"{t} — {TYPE_NAMES[t]}"))
    st.dataframe(view, hide_index=True, width="stretch")
