"""PDF-протокол сессии (ТЗ, ФТ-07).

Содержание: обязательная оговорка (в шапке каждой страницы), дата/время анализа, входной
файл и SHA-256, версии ПО, конфигурации и ML-модели, итоговые категории (автоматическая
и ручная), таблица стимулов с признаками и баллами, предупреждения, графики ключевых
участков (по предъявлениям) и объяснения ML, перечень ручных изменений, поле для
комментария специалиста. Приложение — пары R–C по компонентам.

Шрифт DejaVu Sans берётся из поставки matplotlib: кириллица без внешних файлов.
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from xml.sax.saxutils import escape

from . import __version__
from .pipeline import DISCLAIMER, PipelineResult
from .scoring import CATEGORY_LABELS, COMPONENT_LABELS, INCONCLUSIVE, NOT_SIGNIFICANT, SIGNIFICANT
from .viz import TYPE_NAMES

ML_NOTE = ("Вероятность ML — дополнительный показатель наличия стрессовой реакции в окне стимула. "
           "Модель обучена и проверена только на синтетических данных; её метрики характеризуют "
           "способность детектировать стрессовую реакцию и не являются оценкой точности выявления "
           "обмана. Итоговая категория определяется сравнительным баллом R vs C.")
# светлые подложки: текст категории всегда чёрный и дублирует цвет
CATEGORY_TINT = {SIGNIFICANT: "#f4c7c7", INCONCLUSIVE: "#f7e7a6", NOT_SIGNIFICANT: "#cfe8cf"}
PLOT_CHANNELS = ["eda_phasic", "hr", "ppg_amp", "resp"]

_FONT, _BOLD = "DejaVuSans", "DejaVuSans-Bold"


def _register_fonts() -> None:
    if _FONT in pdfmetrics.getRegisteredFontNames():
        return
    ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont(_FONT, str(ttf / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(_BOLD, str(ttf / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily(_FONT, normal=_FONT, bold=_BOLD, italic=_FONT, boldItalic=_BOLD)


def _styles() -> dict:
    base = ParagraphStyle("base", fontName=_FONT, fontSize=9, leading=12, alignment=TA_LEFT)
    return {
        "body": base,
        "small": ParagraphStyle("small", parent=base, fontSize=7.5, leading=9.5),
        "cell": ParagraphStyle("cell", parent=base, fontSize=7, leading=8.5),
        "head": ParagraphStyle("head", parent=base, fontName=_BOLD, fontSize=7, leading=8.5),
        "title": ParagraphStyle("title", parent=base, fontName=_BOLD, fontSize=15, leading=19,
                                spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=base, fontName=_BOLD, fontSize=11, leading=14,
                             spaceBefore=10, spaceAfter=4),
    }


def _p(text, style) -> Paragraph:
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def _fig_image(fig, width_mm: float, dpi: int = 150) -> Image:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    w, h = fig.get_size_inches()
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width_mm * mm, height=width_mm * mm * h / w)


def _table(rows, widths_mm, header_rows: int = 1, extra=()) -> Table:
    head = ParagraphStyle("h", fontName=_BOLD, fontSize=7, leading=8.5)
    rows = [[Paragraph(escape(str(c)), head) if isinstance(c, str) else c for c in r]
            for r in rows[:header_rows]] + list(rows[header_rows:])
    t = Table(rows, colWidths=[w * mm for w in widths_mm], repeatRows=header_rows)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), _FONT, 7),
        ("FONT", (0, 0), (-1, header_rows - 1), _BOLD, 7),
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#e8e8e8")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9a9a9a")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        *extra]))
    return t


def _kv_table(pairs, st) -> Table:
    rows = [[_p(k, st["cell"]), _p(v, st["cell"])] for k, v in pairs]
    t = Table(rows, colWidths=[48 * mm, 132 * mm])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9a9a9a")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f2f2f2")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def _num(v, nd=2) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "—" if not np.isfinite(v) else f"{v:.{nd}f}"


def _cat_style(col: int, row: int, cat) -> tuple:
    return ("BACKGROUND", (col, row), (col, row), colors.HexColor(CATEGORY_TINT[cat]))


# ------------------------------------------------------------------ разделы
def _section_info(res: PipelineResult, s: dict, st: dict, created: str) -> list:
    rec, ml = res.recording, s.get("ml_model") or {}
    chans = ", ".join(rec.channels)
    rows = [
        ("Дата и время анализа", s["created"].replace("T", " ")),
        ("Протокол сформирован", created),
        ("Входной файл", s["input_file"] or "—"),
        ("SHA-256 входного файла", s["input_sha256"] or "— (синтетическая сессия, файла нет)"),
        ("Запись", f"{s['duration_s']:.0f} с, {s['fs']:.1f} Гц, каналы: {chans}"),
        ("Стимулов", f"{s['n_stimuli']} (компоненты скоринга: "
                     f"{', '.join(COMPONENT_LABELS.get(c, c) for c in s['components'])})"),
        ("Версия ПО", f"ИИ-полиграф MVP {s['software_version']}"),
        ("Конфигурация", f"хеш {s['config_hash']}"),
    ]
    if ml:
        f1 = ml.get("cv_f1_macro")
        rows.append(("ML-модель", f"LightGBM, обучена {str(ml.get('created', '—')).replace('T', ' ')}"
                     f" на синтетике ({ml.get('n_sessions', '—')} сессий), "
                     f"F1 macro при кросс-валидации {_num(f1, 3)}"))
    else:
        rows.append(("ML-модель", "не использована"))
    rows.append(("Время анализа", f"{s['elapsed_s']:.1f} с"))
    return [Paragraph("Сведения о сессии", st["h2"]), _kv_table(rows, st)]


def _section_result(s: dict, st: dict) -> list:
    out = [Paragraph("Итог сравнительного скоринга R vs C", st["h2"])]
    head = ["", "Сумма баллов", "Баллов / искл.", "Автоматическая категория", "Итоговая категория"]
    rows, extra = [head], []
    for i, q in enumerate(s["questions"], start=1):
        final = q["category_label"] + (" (вручную)" if q["category_manual"] else "")
        rows.append([f"Вопрос {q['question_id']}", f"{q['total']:+.0f}",
                     f"{q['n_scored']} / {q['n_excluded']}",
                     CATEGORY_LABELS[q["category_auto"]], final])
        extra += [_cat_style(3, i, q["category_auto"]), _cat_style(4, i, q["category"])]
    n = len(rows)
    final = s["test_category_label"] + (" (вручную)" if s["test_category_manual"] else "")
    rows.append(["Тест в целом", f"{s['test_total']:+.0f}", "",
                 CATEGORY_LABELS[s["test_category_auto"]], final])
    extra += [_cat_style(3, n, s["test_category_auto"]), _cat_style(4, n, s["test_category"]),
              ("FONT", (0, n), (-1, n), _BOLD, 7)]
    out.append(_table(rows, [30, 24, 24, 51, 51], extra=extra))
    out.append(Spacer(1, 3))
    out.append(_p("Отрицательная сумма — реакции на проверочные вопросы (R) сильнее, чем на соседние "
                  "контрольные (C). Категория описывает соотношение физиологических реакций и не "
                  "является выводом о правдивости. Пороги условные и требуют калибровки на "
                  "реальных данных.", st["small"]))
    if s["warnings"]:
        out.append(Paragraph("Предупреждения", st["h2"]))
        out += [_p("• " + w, st["small"]) for w in s["warnings"]]
    return out


def _section_table(res: PipelineResult, st: dict) -> list:
    t = res.results_table()
    has_ml = res.ml_proba is not None
    head = ["№", "Вопр.", "Тип", "Пр.", "Нач., с", "КГР, мкСм", "Лат., с", "ΔЧСС", "Ампл. пульса ↓",
            "Подавл. дых.", "Балл пр.", "ML, %", "Категория", "Арт."]
    rows, extra = [head], []
    for i, r in enumerate(t.itertuples(), start=1):
        art = ",".join(c[4:] for c in t.columns if c.startswith("art_") and getattr(r, c))
        cat = r.category if isinstance(r.category, str) else None
        label = (CATEGORY_LABELS[cat] + (" ✎" if r.category_manual else "")) if cat else ""
        if has_ml and r.attention:
            label += " ⚠"
        rows.append([i, r.question_id, r.type, r.chart, _num(r.onset, 1), _num(r.eda_amp, 3),
                     _num(r.eda_latency, 2), _num(r.hr_delta_max, 1), _num(r.ppg_amp_drop, 2),
                     _num(r.resp_suppression, 2),
                     "" if not np.isfinite(r.chart_score) else f"{r.chart_score:+.0f}",
                     f"{r.ml_proba * 100:.0f}" if has_ml else "—",
                     _p(label, st["cell"]), art])
        if cat:
            extra.append(_cat_style(12, i, cat))
        if r.type == "R":
            extra.append(("FONT", (1, i), (2, i), _BOLD, 7))
    widths = [6, 11, 8, 7, 13, 13, 11, 11, 14, 14, 11, 10, 30, 21]
    legend = ("Тип: " + "; ".join(f"{k} — {v}" for k, v in TYPE_NAMES.items())
              + ". Пр. — номер предъявления. ΔЧСС — максимальный прирост ЧСС, уд/мин. "
              "Ампл. пульса ↓ — относительное падение амплитуды пульсовой волны. Арт. — каналы, "
              "в которых окно стимула задето артефактом (компонент исключён из скоринга, "
              "вероятность ML недостоверна). ✎ — категория изменена вручную; ⚠ — требует "
              "внимания (ML > 70 % при «не преобладает» или < 30 % при «значимая»).")
    return [Paragraph("Стимулы, признаки и баллы", st["h2"]),
            _table(rows, widths, extra=extra + [("ALIGN", (4, 1), (11, -1), "RIGHT")]),
            Spacer(1, 3), _p(legend, st["small"]), Spacer(1, 3), _p(ML_NOTE, st["small"])]


def _section_plots(res: PipelineResult, st: dict) -> list:
    from .viz import plot_session_mpl
    frame = res.processed.display_frame()
    chans = [c for c in PLOT_CHANNELS if c in frame.columns]
    out = [PageBreak(), Paragraph("Графики по предъявлениям", st["h2"]),
           _p("Фазическая КГР, ЧСС, амплитуда пульсовой волны и дыхание после предобработки. "
              "Вертикальные линии — стимулы (красные — R, синие — C, серые — N), оранжевые "
              "полосы — участки, отмеченные как артефакты (автоматически или вручную).",
              st["small"])]
    for chart, g in res.stimuli.groupby("chart"):
        lo = max(0.0, g["onset"].min() - 10)
        hi = min(res.recording.duration, g["onset"].max() + 25)
        fig = plot_session_mpl(frame, res.stimuli, res.processed.artifacts, t_range=(lo, hi),
                               channels=chans, figsize=(10, 1.45 * len(chans) + 0.6))
        fig.suptitle(f"Предъявление {chart}: {lo:.0f}–{hi:.0f} с", fontsize=10)
        fig.tight_layout()
        out.append(KeepTogether([_fig_image(fig, 180)]))
    return out


def _section_shap(res: PipelineResult, st: dict, max_items: int = 3) -> list:
    if res.ml_shap is None:
        return []
    from .viz import plot_shap_local_mpl
    t = res.results_table()
    picks = list(t.index[t["attention"]])
    if not picks:                     # нет расхождений — показываем R с наибольшей вероятностью
        r = t[t["type"] == "R"]
        picks = list(r["ml_proba"].sort_values(ascending=False).index)
    picks = picks[:max_items]
    out = [Paragraph("Объяснение вероятности ML (SHAP)", st["h2"]),
           _p(("Стимулы с пометкой «требует внимания». " if t["attention"].any() else
               "Расхождений ML и сравнительного балла нет; показаны проверочные вопросы с "
               "наибольшей вероятностью. ") +
              "Красный — признак повышает вероятность реакции, синий — понижает.", st["small"])]
    for i in picks:
        r = t.loc[i]
        fig = plot_shap_local_mpl(res.top_contributions(int(i), n=6), r["ml_proba"])
        fig.axes[0].set_title(f"{r['question_id']}, предъявление {r['chart']}: вероятность "
                              f"реакции {r['ml_proba'] * 100:.0f} %", fontsize=9)
        fig.tight_layout()
        items = [_fig_image(fig, 120)]
        if r["ml_unreliable"]:
            items.append(_p("Окно задето артефактом — объяснение недостоверно.", st["small"]))
        out.append(KeepTogether(items))
    return out


def _section_manual(res: PipelineResult, s: dict, st: dict) -> list:
    out = [Paragraph("Ручные изменения", st["h2"])]
    log = res.manual.log_table()
    if not len(log):
        return out + [_p("Ручных изменений нет: все отметки артефактов и категории — "
                         "автоматические.", st["body"])]
    ma = s["manual_artifacts"]
    out.append(_p(f"Снято автоматических отметок артефактов: {ma['removed']}; добавлено ручных: "
                  f"{ma['added']}; категорий изменено: {len(res.manual.categories)}.", st["small"]))
    rows = [["Время", "Действие", "Объект", "Было", "Стало", "Комментарий"]]
    for r in log.itertuples():
        rows.append([_p(r.time.replace("T", " "), st["cell"]), _p(r.action, st["cell"]), _p(r.target, st["cell"]),
                     _p(r.old, st["cell"]), _p(r.new, st["cell"]), _p(r.comment or "—", st["cell"])])
    out.append(_table(rows, [25, 30, 33, 26, 26, 40]))
    return out


def _section_comment(st: dict, comment: str, specialist: str) -> list:
    out = [Paragraph("Комментарий специалиста", st["h2"])]
    if comment.strip():
        box = [[_p(comment.strip(), st["body"])]]
        h = None
    else:
        box, h = [[""]], [45 * mm]
    t = Table(box, colWidths=[180 * mm], rowHeights=h)
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, colors.black),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 4)]))
    out.append(t)
    out.append(Spacer(1, 8))
    who = escape(specialist.strip()) if specialist.strip() else "_" * 34
    out.append(Paragraph(f"Специалист: {who}&nbsp;&nbsp;&nbsp;Подпись: {'_' * 18}"
                         f"&nbsp;&nbsp;&nbsp;Дата: {'_' * 14}", st["body"]))
    return [KeepTogether(out)]


def _section_pairs(res: PipelineResult, st: dict) -> list:
    p = res.scoring.pairs
    rows = [["R", "Пр.", "Компонент", "Выбранный C", "Реакция R", "Реакция C", "ln(C/R)", "Балл",
             "Исключено"]]
    for r in p.itertuples():
        rows.append([r.question_id, r.chart, COMPONENT_LABELS.get(r.component, r.component),
                     r.c_question_id if isinstance(r.c_question_id, str) else "—", _num(r.r_value, 3), _num(r.c_value, 3),
                     _num(r.log_ratio, 2), "" if not np.isfinite(r.score) else f"{r.score:+.0f}",
                     _p(r.excluded or "", st["cell"])])
    return [PageBreak(), Paragraph("Приложение. Пары R–C по компонентам", st["h2"]),
            _p("Для каждого R и компонента выбирается больший из соседних C того же предъявления; "
               "балл +1, если ln(C/R) больше ln(1.25), −1, если меньше −ln(1.25), иначе 0.",
               st["small"]), Spacer(1, 3),
            _table(rows, [12, 10, 26, 22, 20, 20, 18, 12, 40],
                   extra=[("ALIGN", (4, 1), (7, -1), "RIGHT")])]


# ------------------------------------------------------------------ сборка
def build_protocol(res: PipelineResult, path: str | Path | None = None, comment: str = "",
                   specialist: str = "") -> bytes:
    """Формирует PDF-протокол. Возвращает байты; если указан path — также пишет файл."""
    matplotlib.use("Agg")
    _register_fonts()
    st = _styles()
    s = res.summary()
    created = datetime.now().isoformat(sep=" ", timespec="seconds")

    def on_page(canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setFillColor(colors.HexColor("#fff4d6"))
        canvas.setStrokeColor(colors.HexColor("#b07d00"))
        canvas.rect(15 * mm, h - 22 * mm, w - 30 * mm, 14 * mm, stroke=1, fill=1)
        canvas.setFillColor(colors.black)
        canvas.setFont(_BOLD, 8.5)
        words, line, y = DISCLAIMER.split(), "", h - 12.5 * mm
        for wd in words:                     # перенос по ширине шапки
            test = (line + " " + wd).strip()
            if pdfmetrics.stringWidth(test, _BOLD, 8.5) > w - 36 * mm:
                canvas.drawString(18 * mm, y, line)
                line, y = wd, y - 3.9 * mm
            else:
                line = test
        canvas.drawString(18 * mm, y, line)
        canvas.setFont(_FONT, 7)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(15 * mm, 9 * mm, f"Протокол анализа · {s['input_file'] or '—'} · "
                                           f"ИИ-полиграф MVP {__version__}")
        canvas.drawRightString(w - 15 * mm, 9 * mm, f"стр. {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=27 * mm, bottomMargin=16 * mm,
                            title="Протокол анализа физиологических реакций",
                            author=f"ИИ-полиграф MVP {__version__}",
                            subject="Вспомогательный анализ; не заключение о правдивости")
    story = [Paragraph("Протокол анализа физиологических реакций", st["title"])]
    story += _section_info(res, s, st, created)
    story += _section_result(s, st)
    story += _section_manual(res, s, st)
    story += _section_table(res, st)
    story += _section_plots(res, st)
    story += _section_shap(res, st)
    story += _section_comment(st, comment, specialist)
    story += _section_pairs(res, st)
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    data = buf.getvalue()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)
    return data

