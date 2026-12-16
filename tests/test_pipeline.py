import json

import pytest

from polygraph.cli import main
from polygraph.config import load_config
from polygraph.loaders import Recording
from polygraph.pipeline import DISCLAIMER, run_pipeline
from polygraph.synth import generate_session

CFG = load_config()


@pytest.fixture(scope="module")
def result():
    s = generate_session("r_gt_c", seed=77)
    return run_pipeline(Recording(s.signals, s.fs, source="x.csv", sha256="ab" * 32),
                        s.stimuli, CFG)


def test_results_table_has_scores(result):
    t = result.results_table()
    assert len(t) == 27
    assert {"chart_score", "question_total", "category", "eda_amp"} <= set(t.columns)
    assert t.loc[t.type == "R", "category"].notna().all()


def test_summary_contents(result):
    s = result.summary()
    assert s["disclaimer"] == DISCLAIMER
    assert s["input_sha256"] == "ab" * 32 and len(s["config_hash"]) == 12
    assert s["test_category"] == "significant"
    assert [q["question_id"] for q in s["questions"]] == ["R1", "R2", "R3"]
    json.dumps(s)                                   # сериализуется


def test_save(result, tmp_path):
    out = result.save(tmp_path / "r")
    for f in ("features.csv", "scoring_pairs.csv", "scoring_questions.csv", "artifacts.csv",
              "summary.json"):
        assert (out / f).exists()


def test_no_controls_warns():
    s = generate_session("equal", seed=3)
    st = s.stimuli[s.stimuli.type != "C"].reset_index(drop=True)
    res = run_pipeline(Recording(s.signals, s.fs), st, CFG)
    assert any("нет контрольных" in w for w in res.warnings)
    assert res.scoring.category == "inconclusive" and res.scoring.total == 0


def test_cli_run(tmp_path, capsys):
    out = tmp_path / "s"
    main(["generate", "--scenario", "c_gt_r", "--seed", "4", "--out", str(out)])
    args = ["--signals", str(out / "signals.csv"), "--stimuli", str(out / "stimuli.csv")]
    assert main(["run", *args, "--out", str(tmp_path / "res")]) == 0
    text = capsys.readouterr().out
    assert "Не является заключением о правдивости" in text
    assert "реакция на R не преобладает" in text
    summary = json.loads((tmp_path / "res" / "summary.json").read_text(encoding="utf-8"))
    assert summary["test_category"] == "not_significant"
    assert main(["run", "--signals", str(out / "signals.csv"), "--out", str(tmp_path / "x")]) == 2
