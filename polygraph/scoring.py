"""Сравнительный скоринг «проверочный (R) vs контрольный (C)» на правилах (ТЗ, ФТ-04).

Для каждого R в каждом предъявлении и каждого компонента:
  1. кандидаты — ближайший предшествующий и ближайший последующий C того же предъявления
     без артефакта по этому компоненту;
  2. выбирается C с большей реакцией;
  3. log_ratio = ln(реакция_C / реакция_R); балл +1, если log_ratio > ln(порога),
     −1, если < −ln(порога), иначе 0.
Баллы суммируются по компонентам и предъявлениям для каждого вопроса R и для теста.
Отрицательная сумма — преобладание реакций на проверочные вопросы.

Пороги условные и должны калиброваться на реальных данных; категория описывает
соотношение реакций и НЕ является выводом о правдивости.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SIGNIFICANT = "significant"
INCONCLUSIVE = "inconclusive"
NOT_SIGNIFICANT = "not_significant"
CATEGORY_LABELS = {
    SIGNIFICANT: "значимая реакция на R",
    INCONCLUSIVE: "сомнительно",
    NOT_SIGNIFICANT: "реакция на R не преобладает",
}
CATEGORY_COLORS = {SIGNIFICANT: "#d62728", INCONCLUSIVE: "#e6b800", NOT_SIGNIFICANT: "#2ca02c"}
COMPONENT_LABELS = {"eda": "КГР", "hr": "ЧСС", "vaso": "Ампл. пульса", "resp": "Дыхание"}


def categorize(total: float, thresholds: dict) -> str:
    if total <= thresholds["significant_max"]:
        return SIGNIFICANT
    if total >= thresholds["not_significant_min"]:
        return NOT_SIGNIFICANT
    return INCONCLUSIVE


def reaction_magnitude(features: pd.DataFrame, spec: dict) -> pd.Series:
    """Положительная величина реакции компонента для ln-отношения."""
    x = features[spec["feature"]].astype(float)
    if spec.get("inverse"):
        return 1.0 / x.where(x > 0)
    return x.clip(lower=0) + spec["floor"]


def neighbour_controls(stimuli: pd.DataFrame) -> dict[int, list[int]]:
    """Для каждого R — индексы ближайших C до и после в том же предъявлении."""
    out: dict[int, list[int]] = {}
    for _, g in stimuli.sort_values("onset").groupby("chart", sort=False):
        idx, types = list(g.index), list(g["type"])
        for k, (i, t) in enumerate(zip(idx, types)):
            if t != "R":
                continue
            prev = next((idx[j] for j in range(k - 1, -1, -1) if types[j] == "C"), None)
            nxt = next((idx[j] for j in range(k + 1, len(idx)) if types[j] == "C"), None)
            out[i] = [j for j in (prev, nxt) if j is not None]
    return out


@dataclass
class ScoringResult:
    pairs: pd.DataFrame       # R × предъявление × компонент: выбранный C, отношение, балл
    questions: pd.DataFrame   # вопрос R: сумма, число баллов, категория
    stimuli: pd.DataFrame     # по строкам таблицы признаков: балл предъявления и категория
    total: float
    category: str
    components: list[str]

    def summary(self) -> str:
        q = "; ".join(f"{r.question_id}: {r.total:+.0f} ({CATEGORY_LABELS[r.category]})"
                      for r in self.questions.itertuples())
        return (f"Сумма по тесту {self.total:+.0f} — {CATEGORY_LABELS[self.category]}. "
                f"По вопросам: {q}")


def score_session(features: pd.DataFrame, cfg: dict,
                  components: list[str] | None = None) -> ScoringResult:
    """Сравнительный скоринг по таблице признаков (features.extract_features)."""
    S = cfg["scoring"]
    specs = {k: v for k, v in S["components"].items()
             if (components is None or k in components) and v["feature"] in features}
    thr = np.log(S["ratio_threshold"])
    f = features.set_index("stim_idx", drop=False)
    mags = {k: reaction_magnitude(f, sp) for k, sp in specs.items()}
    arts = {k: f[sp["artifact"]].astype(bool) if sp.get("artifact") in f else
            pd.Series(False, index=f.index) for k, sp in specs.items()}

    rows = []
    for r_idx, c_list in neighbour_controls(f).items():
        for comp in specs:
            m, art = mags[comp], arts[comp]
            row = {"stim_idx": r_idx, "question_id": f.at[r_idx, "question_id"],
                   "chart": f.at[r_idx, "chart"], "component": comp, "c_question_id": None,
                   "r_value": m[r_idx], "c_value": np.nan, "log_ratio": np.nan,
                   "score": np.nan, "excluded": ""}
            valid = [c for c in c_list if not art[c] and np.isfinite(m[c])]
            if art[r_idx] or not np.isfinite(m[r_idx]):
                row["excluded"] = "артефакт на R" if art[r_idx] else "нет данных на R"
            elif not c_list:
                row["excluded"] = "нет соседнего C"
            elif not valid:
                row["excluded"] = "артефакт на соседних C"
            else:
                c = max(valid, key=lambda j: m[j])
                lr = float(np.log(m[c] / m[r_idx]))
                row.update(c_question_id=f.at[c, "question_id"], c_value=m[c], log_ratio=lr,
                           score=1.0 if lr > thr else (-1.0 if lr < -thr else 0.0))
            rows.append(row)
    pairs = pd.DataFrame(rows, columns=["stim_idx", "question_id", "chart", "component",
                                        "c_question_id", "r_value", "c_value", "log_ratio",
                                        "score", "excluded"])

    questions = (pairs.groupby("question_id", sort=False)
                 .agg(total=("score", "sum"), n_scored=("score", "count"),
                      n_excluded=("excluded", lambda s: int((s != "").sum())))
                 .reset_index())
    questions["category"] = questions["total"].map(lambda v: categorize(v, S["category_thresholds"]))

    per_stim = pairs.groupby("stim_idx")["score"].sum(min_count=1).rename("chart_score")
    st = f[["stim_idx", "question_id", "type", "chart"]].join(per_stim).reset_index(drop=True)
    qmap = questions.set_index("question_id")
    st["question_total"] = st["question_id"].map(qmap["total"]).where(st["type"] == "R")
    st["category"] = st["question_id"].map(qmap["category"]).where(st["type"] == "R")

    total = float(questions["total"].sum()) if len(questions) else 0.0
    return ScoringResult(pairs, questions, st, total,
                         categorize(total, overall_thresholds(S, len(questions))), list(specs))


def overall_thresholds(S: dict, n_questions: int) -> dict:
    """Пороги категории теста; при per_question — масштабируются на число вопросов R."""
    t = dict(S["test_thresholds"])
    if t.pop("per_question", False):
        k = max(1, n_questions)
        t = {key: v * k for key, v in t.items()}
    return t
