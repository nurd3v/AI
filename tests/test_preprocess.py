import numpy as np
import pandas as pd
import pytest

from polygraph.config import load_config
from polygraph.evaluation import evaluate_preprocessing
from polygraph.loaders import Recording
from polygraph.preprocess import (bridge, butter_filter, detect_artifacts, eda_decompose,
                                  fill_gaps, intervals_mask, mask_to_intervals,
                                  merge_artifacts, process, runs)
from polygraph.synth import bateman, generate_session

CFG = load_config()


def _rec(**ch):
    fs = ch.pop("fs", 32.0)
    n = len(next(iter(ch.values())))
    return Recording(pd.DataFrame({"time": np.arange(n) / fs, **ch}), fs)


# ---------------------------------------------------------------- утилиты
def test_runs_and_intervals():
    m = np.array([0, 1, 1, 0, 0, 1, 0, 1], bool)
    assert runs(m) == [(1, 3), (5, 6), (7, 8)]
    assert mask_to_intervals(m, fs=1, pad_s=0.25) == [(0.75, 3.25), (4.75, 6.25), (6.75, 8.25)]
    # расширение на 1 с сливает близкие отрезки
    assert mask_to_intervals(m, fs=1, pad_s=1.0) == [(0.0, 9.0)]


def test_lowpass_removes_high_frequency():
    fs = 32
    t = np.arange(0, 60, 1 / fs)
    x = np.sin(2 * np.pi * 0.1 * t) + np.sin(2 * np.pi * 5 * t)
    y = butter_filter(x, fs, "lowpass", 1.0, 4)
    inner = slice(5 * fs, -5 * fs)                      # без краевых эффектов
    assert np.std((y - np.sin(2 * np.pi * 0.1 * t))[inner]) < 0.02


def test_bandpass_above_nyquist_degrades_gracefully():
    x = np.random.default_rng(0).standard_normal(1000)
    y = butter_filter(x, 10, "bandpass", [0.5, 8.0], 2)     # 8 Гц > Найквиста 5 Гц
    assert np.isfinite(y).all()


def test_bridge():
    y = bridge(np.array([0.0, np.nan, 5.0, 3.0]), np.array([0, 0, 0, 1], bool))
    assert list(y) == [0.0, 2.5, 5.0, 5.0]


# ---------------------------------------------------------------- пропуски
def test_short_gap_interpolated_long_gap_kept():
    fs = 10.0
    x = np.sin(np.arange(2000) / fs)
    x[100:105] = np.nan             # 0.5 с — интерполируется
    x[500:530] = np.nan             # 3 с — остаётся артефактом
    y, left = fill_gaps(x, fs, "cubic", max_gap_s=1.0, max_total_fraction=0.02)
    assert np.allclose(y[100:105], np.sin(np.arange(100, 105) / fs), atol=1e-3)
    assert left == [(500, 530)] and np.isnan(y[500:530]).all()


def test_gap_fraction_limit():
    x = np.ones(100)
    x[10:13] = np.nan               # 3 % записи > 2 %
    _, left = fill_gaps(x, 10.0, "linear", 1.0, 0.02)
    assert left == [(10, 13)]


# ---------------------------------------------------------------- артефакты
def test_eda_jump_and_range_flagged_but_scr_not():
    fs = 32.0
    t = np.arange(0, 120, 1 / fs)
    eda = 5 + 0.8 * bateman(t - 20, 1.0, 5.0)          # быстрая, но реальная реакция
    eda[(t >= 60) & (t < 61)] += 2.0                   # мгновенный скачок
    eda[(t >= 90) & (t < 93)] = 60.0                   # насыщение датчика
    art, _, _ = detect_artifacts(_rec(eda=eda, fs=fs), CFG)
    m = intervals_mask(art, "eda", t)
    assert m[(t > 59.9) & (t < 61.1)].any()
    assert m[(t >= 90) & (t < 93)].all()
    assert not m[(t > 15) & (t < 40)].any()


def test_steepest_synthetic_response_with_noise_is_not_artifact():
    """Самая крутая реакция генератора (1.7 мкСм, нарастание 1 с) + высокий шум 128 Гц."""
    fs = 128.0
    t = np.arange(0, 120, 1 / fs)
    rng = np.random.default_rng(0)
    eda = 5 + 1.7 * bateman(t - 30, 1.0, 15.0) + 0.02 * rng.standard_normal(len(t))
    art, _, _ = detect_artifacts(_rec(eda=eda, fs=fs), CFG)
    assert art.empty


def test_small_instant_jump_is_flagged():
    fs = 128.0
    t = np.arange(0, 60, 1 / fs)
    eda = 5 + 0.01 * np.random.default_rng(0).standard_normal(len(t))
    eda[t >= 30] += 0.5
    art, _, _ = detect_artifacts(_rec(eda=eda, fs=fs), CFG)
    assert len(art) == 1 and art["start"].iloc[0] == pytest.approx(29.75, abs=0.1)


def test_large_but_smooth_response_is_not_artifact():
    """ТЗ: высокая амплитуда сама по себе артефактом не считается."""
    fs = 32.0
    t = np.arange(0, 120, 1 / fs)
    eda = 5 + 3.0 * bateman(t - 30, 3.0, 10.0)
    art, _, _ = detect_artifacts(_rec(eda=eda, fs=fs), CFG)
    assert art.empty


def test_movement_channel_marks_all_channels():
    fs = 32.0
    rng = np.random.default_rng(1)
    n = int(120 * fs)
    mov = 0.05 * rng.standard_normal(n)
    mov[int(50 * fs):int(52 * fs)] += 2 * rng.standard_normal(int(2 * fs))
    rec = _rec(eda=5 + 0.01 * rng.standard_normal(n), ppg=rng.standard_normal(n),
               resp=rng.standard_normal(n), mov=mov, fs=fs)
    art, _, _ = detect_artifacts(rec, CFG)
    assert set(art["channel"]) == {"eda", "ppg", "resp", "mov"}
    assert (art["type"] == "movement").all()
    assert art["start"].min() > 49 and art["end"].max() < 53


def test_merge_artifacts_combines_types():
    df = pd.DataFrame([["a", "eda", 0, 2, "auto"], ["b", "eda", 1, 3, "auto"],
                       ["a", "ppg", 5, 6, "auto"]],
                      columns=["type", "channel", "start", "end", "source"])
    m = merge_artifacts(df)
    assert len(m) == 2
    assert m.iloc[0].to_dict() == {"type": "a+b", "channel": "eda", "start": 0, "end": 3,
                                   "source": "auto"}


# ---------------------------------------------------------------- разложение КГР
def test_min_envelope_recovers_amplitude_without_pre_dip():
    fs = 32.0
    t = np.arange(0, 120, 1 / fs)
    true = 0.5 * bateman(t - 40, 2.0, 8.0)
    tonic_true = 5 + 0.002 * t
    tonic, phasic = eda_decompose(tonic_true + true, fs, "min_envelope", 20)
    i0 = int(40 * fs)
    assert phasic[i0:i0 + int(4 * fs)].max() - phasic[i0] == pytest.approx(0.5, rel=0.1)
    assert abs(phasic[int(36 * fs):i0].mean()) < 0.03          # нет провала до реакции
    assert np.allclose(tonic + phasic, tonic_true + true)


# ---------------------------------------------------------------- конвейер на синтетике
@pytest.fixture(scope="module")
def synthetic():
    s = generate_session("r_gt_c", seed=11)
    return s, process(Recording(s.signals, s.fs), CFG)


def test_process_outputs(synthetic):
    s, p = synthetic
    assert set(p.channels) == {"eda", "ppg", "resp", "mov"}
    assert p.channels["eda"].fs == 32 and p.channels["ppg"].fs == 128
    for ch in p.channels.values():
        assert np.isfinite(ch.clean).all()
        assert len(ch.t) == len(ch.clean) == len(ch.artifact)
    assert {"tonic", "phasic"} <= set(p.channels["eda"].extra)
    assert p.hr["time"].diff().iloc[1] == pytest.approx(0.25)
    assert p.hr["hr_bpm"].between(40, 120).all()
    frame = p.display_frame()
    assert {"eda_phasic", "hr", "ppg_amp"} <= set(frame.columns)


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_against_ground_truth(seed):
    s = generate_session("equal", seed=seed, noise="high")
    p = process(Recording(s.signals, s.fs), CFG)
    m = evaluate_preprocessing(s.artifacts, s.reactions, s.truth_hr, p)
    assert m["artifact_recall"] == 1.0
    assert max(m["false_artifact_fraction"].values()) < 0.01
    assert m["scr_false_flag"] == 0.0
    assert m["hr_mae_bpm"] < 2.0


def test_manual_artifact_table_is_respected(synthetic):
    s, p = synthetic
    manual = pd.concat([p.artifacts, pd.DataFrame(
        [{"type": "manual", "channel": "eda", "start": 100.0, "end": 105.0, "source": "manual"}])])
    p2 = process(Recording(s.signals, s.fs), CFG, artifacts=manual)
    e = p2.channels["eda"]
    assert e.artifact[(e.t >= 100) & (e.t < 105)].all()
    # и обратно: пустая таблица снимает все отметки
    p3 = process(Recording(s.signals, s.fs), CFG, artifacts=p.artifacts.iloc[0:0])
    assert not any(ch.artifact.any() for ch in p3.channels.values())


def test_flatline_ppg():
    fs = 32.0
    ppg = np.sin(np.arange(int(60 * fs)) / fs * 2 * np.pi * 1.2)
    ppg[int(20 * fs):int(23 * fs)] = 0.7                # датчик «залип»
    art, _, _ = detect_artifacts(_rec(ppg=ppg, fs=fs), CFG)
    assert list(art["type"]) == ["flatline"]
    assert art["start"].iloc[0] == pytest.approx(19.75, abs=0.3)
