import numpy as np
import pandas as pd
import pytest

from polygraph.config import load_config
from polygraph.evaluation import evaluate_detection
from polygraph.features import (add_session_z, breaths, eda_response, extract_features,
                                resp_features, windows_warnings)
from polygraph.loaders import Recording
from polygraph.preprocess import butter_filter, eda_decompose, process
from polygraph.synth import bateman, generate_session

CFG = load_config()
FS = 32.0
T = np.arange(0, 80, 1 / FS)


def _phasic(raw):
    y = butter_filter(raw, FS, "lowpass", 1.0, 4)
    return eda_decompose(y, FS, "min_envelope", 20)[1]


# ---------------------------------------------------------------- КГР
@pytest.mark.parametrize("lat,rise,decay", [(1.0, 1.0, 5.0), (2.5, 2.0, 10.0), (4.5, 3.0, 15.0)])
def test_eda_response_recovers_planted_parameters(lat, rise, decay):
    on = 30.0
    ph = _phasic(5 + 0.5 * bateman(T - on - lat, rise, decay))
    r = eda_response(T, ph, on, on + 15)
    assert r["eda_detected"]
    assert r["eda_latency"] == pytest.approx(lat, abs=0.3)
    assert r["eda_amp"] == pytest.approx(0.5, rel=0.1)
    assert r["eda_rise"] == pytest.approx(rise, abs=0.4)
    # 50 %-восстановление би-экспоненты ≈ τ_decay·ln2 после пика (при медленном τ_rise)
    assert r["eda_half_recovery"] == pytest.approx(decay * np.log(2), rel=0.3)
    assert r["eda_duration"] == pytest.approx(r["eda_rise"] + r["eda_half_recovery"], abs=0.1)
    assert r["eda_area"] > 0


def test_eda_response_outside_latency_window_is_ignored():
    on = 30.0
    ph = _phasic(5 + 0.5 * bateman(T - on - 7.0, 2.0, 8.0))    # латентность 7 с > 5 с
    assert not eda_response(T, ph, on, on + 15)["eda_detected"]
    ph = _phasic(5 + 0.5 * bateman(T - on + 1.0, 2.0, 8.0))    # началась до стимула
    assert not eda_response(T, ph, on, on + 15)["eda_detected"]


def test_eda_response_below_min_amplitude():
    ph = _phasic(5 + 0.01 * bateman(T - 32, 2.0, 8.0))
    assert not eda_response(T, ph, 30, 45, min_amp=0.02)["eda_detected"]


def test_eda_response_picks_largest_of_two():
    ph = _phasic(5 + 0.1 * bateman(T - 31, 1.0, 5.0) + 0.6 * bateman(T - 34.5, 1.5, 8.0))
    r = eda_response(T, ph, 30, 45)
    assert r["eda_amp"] == pytest.approx(0.6, rel=0.15)
    assert r["eda_latency"] == pytest.approx(4.5, abs=0.3)


# ---------------------------------------------------------------- дыхание
def _resp(suppress_from=None, factor=1.0, hold=None):
    rate = np.full(len(T), 0.25)
    amp = np.ones(len(T))
    if suppress_from is not None:
        amp[T >= suppress_from] = factor
    if hold is not None:
        rate[(T >= hold[0]) & (T < hold[1])] = 0
    return amp * np.sin(2 * np.pi * np.cumsum(rate) / FS)


def test_breaths_detects_rate():
    br = breaths(T, _resp())
    assert br["interval"].dropna().median() == pytest.approx(4.0, abs=0.1)
    assert br["amp"].median() == pytest.approx(2.0, rel=0.05)


def test_resp_suppression_and_hold():
    base = resp_features(T, _resp(), breaths(T, _resp()), 40, 55, (-8, 0), (0, 10))
    assert base["resp_suppression"] == pytest.approx(0, abs=0.15)
    sup = _resp(suppress_from=40, factor=0.4)
    r = resp_features(T, sup, breaths(T, sup), 40, 55, (-8, 0), (0, 10))
    assert r["resp_suppression"] == pytest.approx(0.6, abs=0.1)
    assert r["resp_amp_ratio"] == pytest.approx(0.4, abs=0.1)

@pytest.mark.parametrize("hold_start", [41.0, 42.0, 43.0])   # на вдохе, на середине, на выдохе
def test_breath_hold_any_phase(hold_start):
    held = _resp(hold=(hold_start, hold_start + 6))
    h = resp_features(T, held, breaths(T, held), 40, 55, (-8, 0), (0, 10), breaths(T, -held))
    assert h["resp_max_interval"] >= 9.5                    # 4 с цикл + 6 с задержка


# ---------------------------------------------------------------- таблица
@pytest.fixture(scope="module")
def session_features():
    s = generate_session("r_gt_c", seed=31)
    f = extract_features(process(Recording(s.signals, s.fs), CFG), s.stimuli, CFG)
    return s, f


def test_feature_table_shape(session_features):
    s, f = session_features
    assert len(f) == len(s.stimuli)
    for col in ["eda_amp", "eda_latency", "hr_delta_mean", "hr_delta_max", "ppg_amp_drop",
                "resp_rll", "resp_suppression", "art_eda", "art_ppg", "art_resp",
                "eda_amp_z", "hr_delta_max_z", "window_truncated"]:
        assert col in f.columns
    assert not f["window_truncated"].any()


def test_detection_requirement_on_synthetic(session_features):
    """ТЗ, раздел 7: ≥ 90 % заложенных реакций КГР с ошибкой латентности ≤ 0.5 с."""
    s, f = session_features
    m = evaluate_detection(f, s.reactions)
    assert m["detected_latency_ok"] >= 0.9
    assert m["rho_eda_amp"] > 0.9


def test_r_stronger_than_c_in_r_gt_c(session_features):
    _, f = session_features
    g = f.groupby("type")[["eda_amp", "ppg_amp_drop", "resp_suppression"]].mean()
    assert (g.loc["R"] > g.loc["C"]).all()


def test_window_truncation_warning():
    s = generate_session("equal", seed=2)
    st = s.stimuli.copy()
    st.loc[1, "onset"] = st.loc[0, "onset"] + 8.0             # следующий стимул через 8 с
    f = extract_features(process(Recording(s.signals, s.fs), CFG), st, CFG)
    assert f.loc[0, "window_truncated"] and f.loc[0, "window_end"] == pytest.approx(st.loc[1, "onset"])
    w = windows_warnings(f)
    assert len(w) == 1 and "обрезано до 8.0 с" in w[0]


def test_session_z_excludes_artifacts():
    df = pd.DataFrame({"eda_amp": [1.0, 2.0, 3.0, 100.0], "art_eda": [False, False, False, True]})
    z = add_session_z(df)["eda_amp_z"]
    assert z.iloc[:3].mean() == pytest.approx(0) and z.iloc[3] > 50
