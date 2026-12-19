import json

import pandas as pd
import pytest

from polygraph.config import load_config
from polygraph.loaders import Recording
from polygraph.manual import TEST_TARGET, ManualEdits
from polygraph.pipeline import run_pipeline
from polygraph.preprocess import detect_artifacts
from polygraph.synth import generate_session

CFG = load_config()


@pytest.fixture(scope="module")
def session():
    s = generate_session("r_gt_c", seed=77)
    return Recording(s.signals, s.fs, source="x.csv"), s.stimuli


def _run(session, manual=None):
    rec, stim = session
    return run_pipeline(rec, stim, CFG, ml_model=None, manual=manual)


def test_no_edits_equals_auto(session):
    a, b = _run(session), _run(session, ManualEdits())
    pd.testing.assert_frame_equal(a.processed.artifacts, b.processed.artifacts)
    assert a.summary()["manual_changes"] == []


@pytest.fixture(scope="module")
def noisy():
    s = generate_session("r_gt_c", seed=42)             # в сессии есть артефакты движения
    return Recording(s.signals, s.fs, source="y.csv"), s.stimuli


def test_remove_and_add_artifact(noisy):
    session = noisy
    rec, stim = session
    auto = detect_artifacts(rec, CFG)[0]
    row = auto[auto["type"] != "gap"].iloc[0].to_dict()
    m = ManualEdits()
    m.remove_artifact(row, "движение не подтверждено видео")
    r1 = stim[stim["type"] == "R"].iloc[0]
    m.add_artifact("eda", r1.onset + 1, r1.onset + 4, "кашель")
    res = _run(session, m)
    art = res.processed.artifacts
    assert len(art) == len(auto)                       # одна снята, одна добавлена
    assert not ((art["start"] == row["start"]) & (art["channel"] == row["channel"])).any()
    assert (art["source"] == "manual").sum() == 1
    # реакция КГР на R1 теперь задета артефактом и исключена из скоринга по КГР
    f = res.features.set_index("stim_idx")
    assert f.at[r1.name, "art_eda"]
    p = res.scoring.pairs
    assert (p[(p.question_id == r1.question_id) & (p.chart == r1.chart) & (p.component == "eda")]
            ["excluded"] != "").all()
    s = res.summary()
    assert [c["action"] for c in s["manual_changes"]] == ["artifact_removed", "artifact_added"]
    assert s["manual_changes"][0]["comment"] == "движение не подтверждено видео"
    assert s["manual_artifacts"] == {"removed": 1, "added": 1}


def test_gap_cannot_be_removed():
    with pytest.raises(ValueError, match="gap"):
        ManualEdits().remove_artifact({"type": "gap", "channel": "ppg", "start": 1, "end": 3,
                                       "source": "auto"})


def test_restore_and_delete_manual():
    m = ManualEdits()
    row = {"type": "movement", "channel": "eda", "start": 10.0, "end": 12.0, "source": "auto"}
    m.remove_artifact(row)
    m.remove_artifact(row)                             # повтор не дублирует
    assert len(m.removed) == 1
    m.restore_artifact(row)
    assert m.removed == []
    m.add_artifact("resp", 5, 6)
    m.remove_artifact(m.added[0])
    assert m.added == [] and m.empty
    assert [e["action"] for e in m.log] == ["artifact_removed", "artifact_restored",
                                           "artifact_added", "artifact_deleted"]
    with pytest.raises(ValueError):
        m.add_artifact("eda", 5, 5)


def test_missing_removed_artifact_warns(session):
    m = ManualEdits()
    m.remove_artifact({"type": "movement", "channel": "eda", "start": 1.111, "end": 1.222,
                       "source": "auto"})
    assert any("не найдена" in w for w in _run(session, m).warnings)


def test_category_override(session):
    base = _run(session)
    auto_q = base.scoring.questions.set_index("question_id")["category"]
    m = ManualEdits()
    m.set_category("R2", "inconclusive", auto_q["R2"], "реакция на фоне артефакта")
    m.set_category(TEST_TARGET, "inconclusive", base.scoring.category, "итог пересмотрен")
    res = _run(session, m)
    s = res.summary()
    q = {x["question_id"]: x for x in s["questions"]}
    assert q["R2"]["category"] == "inconclusive" and q["R2"]["category_manual"]
    assert q["R2"]["category_auto"] == auto_q["R2"]
    assert not q["R1"]["category_manual"]
    assert s["test_category"] == "inconclusive" and s["test_category_auto"] == "significant"
    t = res.results_table()
    r2 = t[t.question_id == "R2"]
    assert (r2["category"] == "inconclusive").all() and r2["category_manual"].all()
    assert (r2["category_auto"] == auto_q["R2"]).all()
    # баллы не меняются — меняется только итоговая категория
    pd.testing.assert_frame_equal(res.scoring.questions, base.scoring.questions)

    m.set_category("R2", None, auto_q["R2"], "ошибка")  # вернуть автоматическую
    assert "R2" not in m.categories
    assert m.log[-1]["action"] == "category_reset"
    with pytest.raises(ValueError):
        m.set_category("R1", "guilty", auto_q["R1"])


def test_json_roundtrip_and_save(session, tmp_path):
    m = ManualEdits()
    m.add_artifact("eda", 100, 102, "тест")
    m.set_category("R1", "inconclusive", "significant")
    m2 = ManualEdits.from_json(m.to_json())
    assert m2 == m
    out = _run(session, m).save(tmp_path / "o")
    assert json.loads((out / "manual_edits.json").read_text(encoding="utf-8"))["added"]


def test_stimuli_edit_logged(session):
    _, stim = session
    m = ManualEdits()
    new = stim.copy()
    new.loc[new.index[0], "onset"] += 0.5
    m.record_stimuli_edit(stim, new, "сдвиг отметки")
    m.record_stimuli_edit(stim, stim)                  # без изменений — без записи
    assert len(m.log) == 1 and m.log[0]["new"] == "изменено строк: 1"
    m.record_stimuli_edit(stim, stim.iloc[:-1])
    assert "стало 26" in m.log[-1]["new"]
