"""Дашборд специалиста.

Готово: загрузка/генерация, предобработка, признаки, сравнительный скоринг, вероятность ML и SHAP,
ручная корректировка (артефакты, категории, разметка стимулов) с журналом, PDF-протокол.

Запуск: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polygraph.config import load_config  # noqa: E402
from polygraph.edf import stimuli_from_annotations  # noqa: E402
from polygraph.loaders import (DataValidationError, Recording, load_signals,  # noqa: E402
                               load_stimuli_csv)
from polygraph.manual import TEST_TARGET, ManualEdits, target_label  # noqa: E402
from polygraph.pipeline import DISCLAIMER, run_pipeline  # noqa: E402
from polygraph.scoring import CATEGORY_COLORS, CATEGORY_LABELS, COMPONENT_LABELS  # noqa: E402
from polygraph.synth import generate_session  # noqa: E402
from polygraph.ml import FEATURE_LABELS  # noqa: E402
from polygraph.viz import (CHANNEL_LABELS, TYPE_NAMES, plot_session_plotly, plot_shap_global_plotly,  # noqa: E402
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
        sig_file = st.file_uploader("Сигналы (CSV или EDF/EDF+)", type=["csv", "edf"])
        stim_file = st.file_uploader("Разметка стимулов (CSV; для EDF+ — можно из аннотаций)",
                                     type="csv")
        fs = st.number_input("Частота, Гц (CSV без колонки time)", value=0.0, min_value=0.0)
    view_mode = st.radio("График", ["После предобработки", "Исходные сигналы"])


@st.cache_data
def _synthetic(scenario, seed, noise):
    s = generate_session(scenario, seed=int(seed), noise=noise)
    return s.signals, s.stimuli, s.artifacts, s.meta


@st.cache_data
def _analyse(signals, fs, stimuli, source_name, sha256, edits_json=""):
    rec = Recording(signals, fs, source=source_name, sha256=sha256)
    res = run_pipeline(rec, stimuli, load_config(), manual=ManualEdits.from_json(edits_json))
    contribs = ({i: res.top_contributions(i, n=8) for i in range(len(res.features))}
                if res.ml_shap is not None else {})
    return (res.processed.display_frame(), res.processed.artifacts, res.processed.report,
            res.results_table(), res.scoring.pairs, res.scoring.questions, res.summary(),
            contribs)


@st.cache_data(show_spinner="Формирую протокол…")
def _protocol(signals, fs, stimuli, source_name, sha256, edits_json, comment, specialist):
    from polygraph.protocol import build_protocol
    rec = Recording(signals, fs, source=source_name, sha256=sha256)
    res = run_pipeline(rec, stimuli, load_config(), manual=ManualEdits.from_json(edits_json))
    return build_protocol(res, comment=comment, specialist=specialist)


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
        rec = load_signals(sig_file, fs=fs or None)
        signals, fs_rec, src_name, sha = rec.signals, rec.fs, rec.source, rec.sha256
        stimuli = load_stimuli_csv(stim_file, duration=rec.duration) if stim_file else None
        if stimuli is None and rec.annotations is not None and len(rec.annotations):
            stimuli, ann_warns = stimuli_from_annotations(rec)
            rec.warnings += ann_warns
            if stimuli is not None:
                rec.warnings.append(f"Разметка стимулов взята из аннотаций EDF+ ({len(stimuli)}).")
        for w in rec.warnings:
            st.warning(w)
        st.info(f"{rec.source}: {rec.duration:.0f} с, {rec.fs:.1f} Гц, "
                f"каналы {', '.join(rec.channels)}, SHA-256 {rec.sha256[:12]}…")
except DataValidationError as e:
    st.error(str(e))
    st.stop()

if stimuli is None:
    st.plotly_chart(plot_session_plotly(signals), width="stretch")
    st.info("Загрузите разметку стимулов, чтобы выполнить анализ.")
    st.stop()

# ручные правки живут в сессии браузера отдельно для каждой записи
rec_key = f"{src_name}|{sha}|{len(signals)}"
edits: ManualEdits = st.session_state.setdefault("edits", {}).setdefault(rec_key, ManualEdits())
stim_store = st.session_state.setdefault("stimuli", {})
stimuli_auto = stimuli
stimuli = stim_store.get(rec_key, stimuli)

frame, artifacts, report, table, pairs, questions, summary, contribs = _analyse(
    signals, fs_rec, stimuli, src_name, sha, edits.to_json())
duration = float(signals["time"].iloc[-1] - signals["time"].iloc[0]) if "time" in signals \
    else len(signals) / fs_rec


def _badge(cat: str, text: str, manual: bool = False) -> str:
    mark = " ✎ вручную" if manual else ""
    return (f"<span style='background:{CATEGORY_COLORS[cat]};color:white;padding:2px 8px;"
            f"border-radius:4px'>{text}{mark}</span>")


# ------------------------------------------------------------------ итог
st.subheader("Сравнительный скоринг R vs C")
c1, c2 = st.columns([1, 2])
with c1:
    st.markdown(f"**Тест в целом:** сумма {summary['test_total']:+.0f}<br>"
                + _badge(summary["test_category"], summary["test_category_label"],
                         summary["test_category_manual"]),
                unsafe_allow_html=True)
with c2:
    st.markdown("  ".join(
        f"**{q['question_id']}**: {q['total']:+.0f} "
        + _badge(q["category"], q["category_label"], q["category_manual"])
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
view["Правка"] = table["category_manual"].map({True: "✎ вручную", False: ""})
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

# ------------------------------------------------------------------ ручная корректировка
st.subheader("Ручная корректировка")
st.caption("Все изменения записываются в журнал и попадут в протокол как ручные. "
           "Баллы не пересчитываются по категориям: ручная категория заменяет итог, "
           "автоматическая сохраняется рядом. Снятие или постановка отметки артефакта "
           "пересчитывает анализ.")
tab_art, tab_cat, tab_stim, tab_log = st.tabs(
    ["Артефакты", "Категории", "Разметка стимулов", f"Журнал ({len(edits.log)})"])


def _art_label(r: dict) -> str:
    src = "вручную" if r["source"] == "manual" else "авто"
    return (f"{CHANNEL_LABELS.get(r['channel'], r['channel'])}: {r['start']:.2f}–{r['end']:.2f} с"
            f" · {r['type']} · {src}")


with tab_art:
    a1, a2 = st.columns(2)
    rows = [r for r in artifacts.to_dict("records") if r["type"] != "gap"]
    with a1, st.form("art_remove"):
        st.markdown("**Снять отметку**")
        pick = st.selectbox("Отметка", range(len(rows)), format_func=lambda i: _art_label(rows[i]),
                            index=None, placeholder="выберите артефакт")
        why = st.text_input("Причина", key="why_rm")
        if st.form_submit_button("Снять отметку", disabled=not rows) and pick is not None:
            edits.remove_artifact(rows[pick], why)
            st.rerun()
        st.caption("Отметки «gap» (нет данных) снять нельзя.")
    with a2, st.form("art_add"):
        st.markdown("**Поставить отметку**")
        chans = [c for c in CHANNEL_LABELS if c in signals.columns]
        ch = st.selectbox("Канал", chans, format_func=lambda c: CHANNEL_LABELS[c])
        c_a, c_b = st.columns(2)
        t_a = c_a.number_input("Начало, с", 0.0, duration, 0.0, step=0.5)
        t_b = c_b.number_input("Конец, с", 0.0, duration, 1.0, step=0.5)
        why = st.text_input("Причина", key="why_add")
        if st.form_submit_button("Поставить отметку"):
            try:
                edits.add_artifact(ch, t_a, t_b, why)
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    if edits.removed:
        with st.form("art_restore"):
            r_pick = st.selectbox("Снятые отметки", range(len(edits.removed)),
                                  format_func=lambda i: _art_label(edits.removed[i]))
            if st.form_submit_button("Вернуть отметку"):
                edits.restore_artifact(edits.removed[r_pick])
                st.rerun()

with tab_cat:
    auto_q = {q["question_id"]: q["category_auto"] for q in summary["questions"]}
    targets = list(auto_q) + [TEST_TARGET]
    auto_q[TEST_TARGET] = summary["test_category_auto"]
    with st.form("cat_edit"):
        by_label = {target_label(t): t for t in targets}
        tgt = by_label[st.selectbox("Что изменить", list(by_label))]
        cat_by_label = {"автоматическая": None} | {v: k for k, v in CATEGORY_LABELS.items()}
        new_cat = cat_by_label[st.selectbox("Категория", list(cat_by_label))]
        why = st.text_input("Обоснование")
        if st.form_submit_button("Применить"):
            edits.set_category(tgt, new_cat, auto_q[tgt], why)
            st.rerun()
    cur = pd.DataFrame([{"Цель": target_label(t), "Авто": CATEGORY_LABELS[auto_q[t]],
                         "Итог": CATEGORY_LABELS[edits.category(t, auto_q[t])],
                         "Обоснование": edits.categories.get(t, {}).get("comment", "")}
                        for t in targets])
    st.dataframe(cur, hide_index=True, width="stretch")

with tab_stim:
    st.caption("Правка времени, типа и номера вопроса. После «Применить» разметка проверяется "
               "так же, как файл, и анализ пересчитывается.")
    with st.form("stim_edit"):
        ed = st.data_editor(stimuli, num_rows="dynamic", hide_index=True, width="stretch",
                            column_config={"type": st.column_config.SelectboxColumn(
                                "type", options=["N", "R", "C", "O"], required=True)})
        why = st.text_input("Причина")
        if st.form_submit_button("Применить разметку"):
            try:
                new = load_stimuli_csv(ed.to_csv(index=False).encode("utf-8"), duration=duration)
                edits.record_stimuli_edit(stimuli, new, why)
                stim_store[rec_key] = new
                st.rerun()
            except DataValidationError as e:
                st.error(str(e).replace("«<bytes>»", "Разметка"))
    st.download_button("Скачать разметку (CSV)", stimuli.to_csv(index=False).encode("utf-8"),
                       "stimuli.csv", "text/csv")
    if rec_key in stim_store and st.button("Вернуть исходную разметку"):
        edits.record_stimuli_edit(stimuli, stimuli_auto, "возврат к исходной")
        del stim_store[rec_key]
        st.rerun()

with tab_log:
    j1, j2 = st.columns(2)
    j1.download_button("Скачать правки (JSON)", edits.to_json().encode("utf-8"),
                       "manual_edits.json", "application/json",
                       help="Чтобы продолжить позже или применить в CLI: run --edits")
    up = j2.file_uploader("Загрузить правки (JSON)", type="json", key="edits_upload")
    if up is not None and st.session_state.get("edits_loaded") != up.file_id:
        st.session_state["edits_loaded"] = up.file_id
        try:
            st.session_state["edits"][rec_key] = ManualEdits.from_json(up.read().decode("utf-8"))
            st.rerun()
        except (ValueError, TypeError) as e:
            st.error(f"Файл правок не прочитан: {e}")
    if edits.log:
        lt = edits.log_table().rename(columns={"time": "Время", "action": "Действие",
                                               "target": "Объект", "old": "Было",
                                               "new": "Стало", "comment": "Комментарий"})
        st.dataframe(lt, hide_index=True, width="stretch")
    else:
        st.info("Ручных изменений нет.")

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

# ------------------------------------------------------------------ протокол
st.subheader("Протокол сессии (PDF)")
st.caption("В протокол входят: оговорка, сведения о файле и версиях, итоговые категории "
           "(автоматические и ручные), таблица стимулов с признаками и баллами, графики по "
           "предъявлениям, объяснения ML, журнал ручных изменений и комментарий специалиста.")
with st.form("protocol"):
    specialist = st.text_input("Специалист (ФИО)")
    comment = st.text_area("Комментарий специалиста", height=100)
    make = st.form_submit_button("Сформировать протокол")
if make:
    st.session_state["pdf"] = ((rec_key, edits.to_json()), _protocol(signals, fs_rec, stimuli, src_name, sha,
                                                  edits.to_json(), comment, specialist))
pdf = st.session_state.get("pdf")
if pdf and pdf[0] == (rec_key, edits.to_json()):
    st.download_button("Скачать протокол (PDF)", pdf[1], "protocol.pdf", "application/pdf",
                       type="primary")
elif pdf and pdf[0][0] == rec_key:
    st.info("После формирования протокола были внесены правки — сформируйте его заново.")
