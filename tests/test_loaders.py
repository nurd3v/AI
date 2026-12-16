import numpy as np
import pandas as pd
import pytest

from polygraph.loaders import DataValidationError, load_signals_csv, load_stimuli_csv


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture
def signals_csv(tmp_path):
    t = np.arange(0, 10, 1 / 32)
    df = pd.DataFrame({"time": t, "GSR": 5 + 0.1 * np.sin(t), "bvp": np.sin(7 * t),
                       "resp": np.sin(t / 2)})
    p = tmp_path / "s.csv"
    df.to_csv(p, index=False)
    return p


def test_load_signals_with_time_and_aliases(signals_csv):
    rec = load_signals_csv(signals_csv)
    assert rec.fs == pytest.approx(32.0)
    assert rec.channels == ["eda", "ppg", "resp"]
    assert rec.channel_map["eda"] == "GSR"
    assert rec.duration == pytest.approx(10.0)
    assert len(rec.sha256) == 64


def test_semicolon_and_no_time_requires_fs(tmp_path):
    p = _write(tmp_path, "s.csv", "eda;ppg\n1.0;0.1\n1.1;0.2\n1.2;0.3\n")
    with pytest.raises(DataValidationError, match="частоту"):
        load_signals_csv(p)
    rec = load_signals_csv(p, fs=4)
    assert rec.fs == 4 and list(rec.signals["time"]) == [0, 0.25, 0.5]


def test_empty_file(tmp_path):
    with pytest.raises(DataValidationError, match="пуст"):
        load_signals_csv(_write(tmp_path, "e.csv", ""))


def test_non_numeric_reports_row(tmp_path):
    p = _write(tmp_path, "s.csv", "time,eda\n0,1\n0.5,abc\n1.0,2\n")
    with pytest.raises(DataValidationError, match="строка 3"):
        load_signals_csv(p)


def test_empty_channel(tmp_path):
    p = _write(tmp_path, "s.csv", "time,eda,ppg\n0,,1\n0.5,,2\n")
    with pytest.raises(DataValidationError, match="пуст"):
        load_signals_csv(p)


def test_no_known_channels(tmp_path):
    p = _write(tmp_path, "s.csv", "time,foo\n0,1\n0.5,2\n")
    with pytest.raises(DataValidationError, match="ни одного канала"):
        load_signals_csv(p)


def test_nonuniform_time(tmp_path):
    p = _write(tmp_path, "s.csv", "time,eda\n0,1\n0.5,1\n0.6,1\n1.5,1\n")
    with pytest.raises(DataValidationError, match="неравномерная"):
        load_signals_csv(p)


def test_gaps_are_nan(tmp_path):
    p = _write(tmp_path, "s.csv", "time,eda,ppg\n0,1,1\n0.5,,2\n1.0,2,3\n")
    rec = load_signals_csv(p)
    assert rec.signals["eda"].isna().sum() == 1


def test_stimuli_defaults_and_sorting(tmp_path):
    p = _write(tmp_path, "st.csv", "onset,question_id,type\n20,R1,r\n5,N1,N\n")
    st = load_stimuli_csv(p, duration=60)
    assert list(st["question_id"]) == ["N1", "R1"]
    assert list(st["type"]) == ["N", "R"]
    assert list(st["answer_time"]) == [9.0, 24.0]
    assert list(st["chart"]) == [1, 1]


@pytest.mark.parametrize("text,msg", [
    ("onset,type\n1,N\n", "question_id"),
    ("onset,question_id,type\n1,X1,X\n", "недопустимый тип"),
    ("onset,question_id,type\n100,R1,R\n", "после конца записи"),
    ("onset,question_id,type,chart\n1,R1,R,1\n5,R1,R,1\n", "повтор"),
    ("onset,question_id,type,answer_time\n5,R1,R,2\n", "answer_time"),
])
def test_stimuli_errors(tmp_path, text, msg):
    with pytest.raises(DataValidationError, match=msg):
        load_stimuli_csv(_write(tmp_path, "st.csv", text), duration=60)
