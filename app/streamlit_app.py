"""Дашборд специалиста.

Готово: загрузка/генерация, предобработка, признаки, сравнительный скоринг, вероятность ML и SHAP.
Дальше: ручные правки, PDF-протокол.

Запуск: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polygraph.config import load_config  # noqa: E402
from polygraph.loaders import (DataValidationError, Recording, load_signals_csv,  # noqa: E402
                               load_stimuli_csv)
from polygraph.pipeline import DISCLAIMER, run_pipeline  # noqa: E402
from polygraph.scoring import CATEGORY_COLORS, CATEGORY_LABELS, COMPONENT_LABELS  # noqa: E402
from polygraph.synth import generate_session  # noqa: E402
from polygraph.ml import FEATURE_LABELS  # noqa: E402
from polygraph.viz import (TYPE_NAMES, plot_session_plotly, plot_shap_global_plotly,  # noqa: E402
                           plot_shap_local_plotly)

st.set_page_config(page_title="ИИ-полиграф MVP", layout="wide")
st.title("Анализ физиологических реакций")
st.warning(DISCLAIMER)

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
    view_mode = st.radio("График", ["После предобработки", "Исходные сигналы"])


@st.cache_data
def _synthetic(scenario, seed, noise):
    s = generate_session(scenario, seed=int(seed), noise=noise)
    return s.signals, s.stimuli, s.artifacts, s.meta


@st.cache_data
def _analyse(signals, fs, stimuli, source_name, sha256):
    rec = Recording(signals, fs, source=source_name, sha256=sha256)
    res = run_pipeline(rec, stimuli, load_config())
    contribs = ({i: res.top_contributions(i, n=8) for i in range(len(res.features))}
                if res.ml_shap is not None else {})
    return (res.processed.display_frame(), res.processed.artifacts, res.processed.report,
            res.results_table(), res.scoring.pairs, res.scoring.questions, res.summary(),
            contribs)


ML_NOTE = ("Вероятность ML — дополнительный показатель «есть ли в окне стрессовая реакция» "
           "(модель обучена только на синтетических данных; метрики не характеризуют точность "
           "выявления обмана). Итоговая категория определяется сравнительным баллом.")


# ------------------------------------------------------------------ данные
try:
    if source == "Синтетическая сессия":
        signals, stimuli, truth_artifacts, meta = _synthetic(scenario, seed, noise)
        fs_rec, src_name, sha = meta["fs"], f"synthetic:{scenario}:seed{seed}", ""
        st.info(f"Синтетика: {meta['duration_s']:.0f} с, {meta['n_stimuli']} стимулов, "
                f"частота {meta['fs']:.0f} Гц, истинных артефактов: {len(truth_artifacts)}.")
    else:
        if sig_file is None:
            st.stop()
        rec = load_signals_csv(sig_file, fs=fs or None)
        for w in rec.warnings:
            st.warning(w)
        signals, fs_rec, src_name, sha = rec.signals, rec.fs, rec.source, rec.sha256
        stimuli = load_stimuli_csv(stim_file, duration=rec.duration) if stim_file else None
        st.info(f"{rec.source}: {rec.duration:.0f} с, {rec.fs:.1f} Гц, "
                f"каналы {', '.join(rec.channels)}, SHA-256 {rec.sha256[:12]}…")
except DataValidationError as e:
    st.error(str(e))
    st.stop()

if stimuli is None:
    st.plotly_chart(plot_session_plotly(signals), width="stretch")
    st.info("Загрузите разметку стимулов, чтобы выполнить анализ.")
    st.stop()

frame, artifacts, report, table, pairs, questions, summary, contribs = _analyse(
    signals, fs_rec, stimuli, src_name, sha)


def _badge(cat: str, text: str) -> str:
    return (f"<span style='background:{CATEGORY_COLORS[cat]};color:white;padding:2px 8px;"
            f"border-radius:4px'>{text}</span>")


# ------------------------------------------------------------------ итог
st.subheader("Сравнительный скоринг R vs C")
c1, c2 = st.columns([1, 2])
with c1:
    st.markdown(f"**Тест в целом:** сумма {summary['test_total']:+.0f}<br>"
                + _badge(summary["test_category"], summary["test_category_label"]),
                unsafe_allow_html=True)
with c2:
    st.markdown("  ".join(
        f"**{q['question_id']}**: {q['total']:+.0f} " + _badge(q["category"], q["category_label"])
        for q in summary["questions"]), unsafe_allow_html=True)
st.caption("Отрицательная сумма — реакции на проверочные вопросы (R) сильнее, чем на соседние "
           "контрольные (C). Категория описывает соотношение реакций и не является выводом "
           "о правдивости. Пороги условные (см. ARCHITECTURE.md).")
for w in summary["warnings"]:
    st.warning(w)
if summary["ml_attention"]:
    st.error("Требуют внимания (ML и сравнительный балл расходятся): " + ", ".join(
        f"{a['question_id']} (предъявл. {a['chart']}, ML {a['ml_proba'] * 100:.0f}%)"
        for a in summary["ml_attention"]))

# ------------------------------------------------------------------ график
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

# ------------------------------------------------------------------ таблица результатов
st.subheader("Результаты по стимулам")
cols = {"question_id": "Вопрос", "type": "Тип", "chart": "Предъявл.",
        "eda_amp": "КГР ампл., мкСм", "eda_latency": "КГР латентн., с",
        "hr_delta_max": "ΔЧСС макс., уд/мин", "ppg_amp_drop": "Падение ампл. пульса",
        "resp_suppression": "Подавл. дыхания", "chart_score": "Балл предъявл.",
        "question_total": "Сумма вопроса"}
view = table[list(cols)].rename(columns=cols)
view["ML, %"] = (table["ml_proba"] * 100).round(0)
view["Внимание"] = table["attention"].map({True: "⚠ требует внимания", False: ""})
view["Тип"] = view["Тип"].map(lambda t: f"{t} — {TYPE_NAMES[t]}")
view["Категория"] = table["category"].map(lambda c: CATEGORY_LABELS.get(c, "—"))
view["Артефакт"] = table[[c for c in table.columns if c.startswith("art_")]].apply(
    lambda r: ", ".join(c[4:] for c, v in r.items() if v), axis=1)
_color = {v: CATEGORY_COLORS[k] for k, v in CATEGORY_LABELS.items()}
styled = view.round(3).style.map(
    lambda v: f"background-color:{_color[v]};color:white" if v in _color else "",
    subset=["Категория"])
st.dataframe(styled, hide_index=True, width="stretch")
st.caption(ML_NOTE + " «Требует внимания»: ML > 70 % при «не преобладает» или ML < 30 % "
           "при «значимая». Для строк с артефактом вероятность ML недостоверна.")

with st.expander("Пары R–C по компонентам (как получен балл)"):
    pv = pairs.assign(component=pairs["component"].map(COMPONENT_LABELS)).rename(columns={
        "question_id": "R", "chart": "Предъявл.", "component": "Компонент",
        "c_question_id": "Выбранный C", "r_value": "Реакция R", "c_value": "Реакция C",
        "log_ratio": "ln(C/R)", "score": "Балл", "excluded": "Исключено"})
    st.dataframe(pv.round(3), hide_index=True, width="stretch")

if contribs:
    st.subheader("Объяснение ML (SHAP)")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Какие признаки модель использует в целом**")
        st.plotly_chart(plot_shap_global_plotly(summary["ml_model"]["global_importance"],
                                                FEATURE_LABELS), width="stretch")
        st.caption("Средний модуль вклада признака по обучающим (синтетическим) окнам.")
    with g2:
        opts = list(range(len(table)))
        default = int(table.index[table["attention"]][0]) if table["attention"].any() else \
            int(table.index[table["type"] == "R"][0])
        pick = st.selectbox(
            "Почему такая вероятность у стимула", opts, index=default,
            format_func=lambda i: (f"{table.at[i, 'question_id']} · предъявл. {table.at[i, 'chart']}"
                                   f" · ML {table.at[i, 'ml_proba'] * 100:.0f}%"
                                   + (" · ⚠" if table.at[i, "attention"] else "")))
        st.plotly_chart(plot_shap_local_plotly(contribs[pick], table.at[pick, "ml_proba"]),
                        width="stretch")
        if table.at[pick, "ml_unreliable"]:
            st.warning("Окно стимула задето артефактом — объяснение недостоверно.")
        st.caption("Красный — признак повышает вероятность реакции, синий — понижает. "
                   "Показаны 8 признаков с наибольшим вкладом.")

st.download_button("Скачать таблицу результатов (CSV)",
                   table.to_csv(index=False).encode("utf-8"), "results.csv", "text/csv")
