from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from polygraph.cli import main
from polygraph.config import load_config
from polygraph.edf import _match_label, _parse_annotation, stimuli_from_annotations, write_edf
from polygraph.loaders import DataValidationError, Recording, load_signals
from polygraph.pipeline import run_pipeline
from polygraph.synth import generate_session

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "edf" / "r_gt_c_seed42.edf"
INVALID = ROOT / "examples" / "invalid"
CFG = load_config()


@pytest.fixture(scope="module")
def session():
    return generate_session("c_gt_r", seed=11)


def test_roundtrip_mixed_rates(session, tmp_path):
    p = write_edf(tmp_path / "s.edf", session.signals, session.fs, session.stimuli,
                  rates={"eda": 32, "resp": 16, "mov": 32})
    rec = load_signals(str(p))
    assert rec.fs == 128 and set(rec.channels) == {"eda", "ppg", "resp", "mov"}
    assert rec.channel_map["eda"] == "EDA"
    assert any("приведены к общей сетке" in w for w in rec.warnings)
    assert len(rec.sha256) == 64
    # медленный канал восстановлен интерполяцией близко к исходному
    n = len(rec.signals)
    src = session.signals["eda"].interpolate().to_numpy()[:n]
    assert np.nanmean(np.abs(rec.signals["eda"].to_numpy() - src)) < 0.01   # шум КГР при прореживании

    stim, warns = stimuli_from_annotations(rec)
    assert warns == []
    cols = ["question_id", "type", "chart"]
    pd.testing.assert_frame_equal(stim[cols].reset_index(drop=True),
                                  session.stimuli[cols].reset_index(drop=True), check_dtype=False)
    assert np.allclose(stim["onset"], session.stimuli["onset"], atol=1e-6)
    assert np.allclose(stim["answer_time"], session.stimuli["answer_time"], atol=1e-6)


def test_edf_analysis_matches_csv(session, tmp_path):
    p = write_edf(tmp_path / "s.edf", session.signals, session.fs, session.stimuli,
                  rates={"eda": 32, "resp": 32, "mov": 32})
    rec = load_signals(str(p))
    stim, _ = stimuli_from_annotations(rec)
    a = run_pipeline(Recording(session.signals, session.fs), session.stimuli, CFG, ml_model=None)
    b = run_pipeline(rec, stim, CFG, ml_model=None)
    assert a.scoring.category == b.scoring.category
    assert abs(a.scoring.total - b.scoring.total) <= 2


def test_example_edf_runs_via_cli(tmp_path, capsys):
    assert main(["run", "--signals", str(EXAMPLE), "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "аннотаций EDF+" in out and "значимая реакция на R" in out


@pytest.mark.parametrize("text, expected", [
    ("R5", {"question_id": "R5", "type": "R"}),
    ("C4;C;2", {"question_id": "C4", "type": "C", "chart": "2"}),
    ("Q7, R, 1, Вы взяли деньги?", {"question_id": "Q7", "type": "R", "chart": "1",
                                    "text": "Вы взяли деньги?"}),
    ("Recording start", None),
    ("X1", None),
    ("R5;Z", None),
])
def test_parse_annotation(text, expected):
    assert _parse_annotation(text) == expected


def test_annotations_mixed_and_chart_inferred():
    rec = Recording(pd.DataFrame({"time": np.arange(0, 200, 1.0), "eda": 1.0}), 1.0)
    rec.annotations = pd.DataFrame({"onset": [10, 20, 30, 110, 120], "duration": [None] * 5,
                                    "text": ["Start", "R1", "C1", "R1", "C1"]})
    stim, warns = stimuli_from_annotations(rec)
    assert list(stim["chart"]) == [1, 1, 2, 2]
    assert np.allclose(stim["answer_time"] - stim["onset"], 4.0)
    assert "пропущены" in warns[0] and "Start" in warns[0]


def test_label_matching():
    al = CFG["io"]["channel_aliases"]
    assert _match_label("GSR", al) == "eda"
    assert _match_label("EDA L", al) == "eda"
    assert _match_label("Resp chest", al) == "resp"
    assert _match_label("BVP", al) == "ppg"
    assert _match_label("Temp", al) is None


def test_explicit_channel_map(session, tmp_path):
    p = write_edf(tmp_path / "s.edf", session.signals, session.fs,
                  labels={"eda": "Ch1", "ppg": "Ch2", "resp": "Ch3", "mov": "Ch4"})
    with pytest.raises(DataValidationError, match="не найдено ни одного канала"):
        load_signals(str(p))
    from polygraph.edf import load_signals_edf
    rec = load_signals_edf(str(p), channel_map={"eda": "Ch1", "ppg": "Ch2"})
    assert rec.channels == ["eda", "ppg"]
    with pytest.raises(DataValidationError, match="нет канала"):
        load_signals_edf(str(p), channel_map={"eda": "Nope"})


@pytest.mark.parametrize("signals, stimuli, message", [
    ("signals_no_channels.csv", None, "не найдено ни одного канала"),
    ("signals_text_value.csv", None, "нечисловые значения"),
    ("signals_time_not_increasing.csv", None, "строго возрастать"),
    ("not_really.edf", None, "не читается как EDF"),
    (None, "stimuli_bad_type.csv", "недопустимый тип"),
    (None, "stimuli_missing_column.csv", "нет обязательных колонок"),
    (None, "stimuli_after_end.csv", "после конца записи"),
])
def test_invalid_examples_give_clear_message(signals, stimuli, message, capsys):
    args = ["validate", "--signals", str(INVALID / signals) if signals else str(EXAMPLE)]
    if stimuli:
        args += ["--stimuli", str(INVALID / stimuli)]
    assert main(args) == 2
    err = capsys.readouterr().err
    assert message in err and "Traceback" not in err


def test_upload_object_dispatch():
    import io
    buf = io.BytesIO(EXAMPLE.read_bytes())
    buf.name = "upload.EDF"                           # как UploadedFile в Streamlit
    rec = load_signals(buf)
    assert rec.source == "upload.EDF" and rec.annotations is not None and len(rec.annotations) == 27
