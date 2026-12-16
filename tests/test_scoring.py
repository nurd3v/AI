import numpy as np
import pandas as pd
import pytest

from polygraph.config import load_config
from polygraph.features import extract_features
from polygraph.loaders import Recording
from polygraph.preprocess import process
from polygraph.scoring import (INCONCLUSIVE, NOT_SIGNIFICANT, SIGNIFICANT, categorize,
                               neighbour_controls, overall_thresholds, reaction_magnitude,
                               score_session)
from polygraph.synth import generate_session

CFG = load_config()
THR = CFG["scoring"]["category_thresholds"]


def _features(rows):
    """Минимальная таблица признаков: (question_id, chart, eda_amp[, art_eda])."""
    df = pd.DataFrame(rows, columns=["question_id", "chart", "eda_amp", "art_eda"][:len(rows[0])])
    df["type"] = df["question_id"].str[0]
    df["stim_idx"] = range(len(df))
    df["onset"] = np.arange(len(df)) * 25.0
    if "art_eda" not in df:
        df["art_eda"] = False
    return df


@pytest.mark.parametrize("total,cat", [(-3, SIGNIFICANT), (-10, SIGNIFICANT), (-2, INCONCLUSIVE),
                                       (2, INCONCLUSIVE), (3, NOT_SIGNIFICANT)])
def test_categorize_thresholds_from_tz(total, cat):
    assert categorize(total, THR) == cat


def test_overall_thresholds_scale_with_questions():
    S = {"test_thresholds": {"significant_max": -3, "not_significant_min": 3, "per_question": True}}
    assert overall_thresholds(S, 3) == {"significant_max": -9, "not_significant_min": 9}
    S["test_thresholds"]["per_question"] = False
    assert overall_thresholds(S, 3) == {"significant_max": -3, "not_significant_min": 3}


def test_neighbour_controls_within_chart():
    st = _features([("N1", 1, 0), ("C1", 1, 0), ("R1", 1, 0), ("C2", 1, 0), ("R2", 1, 0),
                    ("C1", 2, 0), ("R1", 2, 0)])
    assert neighbour_controls(st) == {2: [1, 3], 4: [3], 6: [5]}


def test_magnitude_floor_and_inverse():
    f = pd.DataFrame({"eda_amp": [0.0, 0.5, -0.1], "resp_rll_ratio": [0.5, 1.0, 0.0]})
    assert list(reaction_magnitude(f, {"feature": "eda_amp", "floor": 0.02})) == \
        pytest.approx([0.02, 0.52, 0.02])
    inv = reaction_magnitude(f, {"feature": "resp_rll_ratio", "inverse": True})
    assert inv[0] == pytest.approx(2.0) and inv[1] == pytest.approx(1.0) and np.isnan(inv[2])


def test_bigger_control_is_chosen_and_scored():
    # R1 = 0.5; соседние C: 0.2 и 0.9 → берётся 0.9, ln(0.92/0.52) > ln 1.25 → +1
    f = _features([("C1", 1, 0.2), ("R1", 1, 0.5), ("C2", 1, 0.9)])
    r = score_session(f, CFG, ["eda"])
    p = r.pairs.iloc[0]
    assert p.c_question_id == "C2" and p.score == 1
    assert p.log_ratio == pytest.approx(np.log(0.92 / 0.52))


@pytest.mark.parametrize("r_amp,c_amp,score", [(1.0, 0.2, -1), (0.2, 1.0, 1), (0.5, 0.55, 0)])
def test_channel_score_sign(r_amp, c_amp, score):
    f = _features([("C1", 1, c_amp), ("R1", 1, r_amp)])
    assert score_session(f, CFG, ["eda"]).pairs.score.iloc[0] == score


def test_artifacts_exclude_pairs():
    # артефакт на большем C → берётся другой C
    f = _features([("C1", 1, 0.2, False), ("R1", 1, 0.5, False), ("C2", 1, 0.9, True)])
    p = score_session(f, CFG, ["eda"]).pairs.iloc[0]
    assert p.c_question_id == "C1" and p.score == -1
    # артефакт на R → компонент не оценивается
    f = _features([("C1", 1, 0.2, False), ("R1", 1, 0.5, True)])
    p = score_session(f, CFG, ["eda"]).pairs.iloc[0]
    assert np.isnan(p.score) and p.excluded == "артефакт на R"
    # все соседние C с артефактом
    f = _features([("C1", 1, 0.2, True), ("R1", 1, 0.5, False)])
    assert score_session(f, CFG, ["eda"]).pairs.excluded.iloc[0] == "артефакт на соседних C"


def test_sums_over_charts_and_categories():
    rows = []
    for ch in (1, 2, 3):
        rows += [("C1", ch, 0.1), ("R1", ch, 1.0), ("C2", ch, 0.1), ("R2", ch, 0.1)]
    r = score_session(_features(rows), CFG, ["eda"])
    q = r.questions.set_index("question_id")
    # R1 сильнее C во всех предъявлениях → −3; R2 = C → 0
    assert q.loc["R1", "total"] == -3 and q.loc["R1", "category"] == SIGNIFICANT
    assert q.loc["R2", "total"] == 0 and q.loc["R2", "category"] == INCONCLUSIVE
    assert r.total == -3 and r.category == INCONCLUSIVE        # порог теста ±6 (2 вопроса)
    st = r.stimuli
    assert st.loc[st.type == "R", "category"].notna().all()
    assert st.loc[st.type == "C", "category"].isna().all()
    assert "Сумма по тесту -3" in r.summary()


@pytest.mark.parametrize("scenario,expected", [("r_gt_c", SIGNIFICANT), ("c_gt_r", NOT_SIGNIFICANT)])
def test_acceptance_scenarios(scenario, expected):
    """Критерий приёмки ТЗ: ≥ 9/10 сессий каждого сценария при умеренном шуме."""
    hits = 0
    for seed in range(10):
        s = generate_session(scenario, seed=500 + seed, noise="moderate")
        f = extract_features(process(Recording(s.signals, s.fs), CFG), s.stimuli, CFG)
        hits += score_session(f, CFG).category == expected
    assert hits >= 9
