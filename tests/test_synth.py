import numpy as np
import pytest

from polygraph.config import load_config
from polygraph.loaders import load_signals_csv, load_stimuli_csv
from polygraph.synth import bateman, generate_session


@pytest.fixture(scope="module")
def session():
    return generate_session("r_gt_c", seed=1)


@pytest.mark.parametrize("rise,decay", [(1.0, 5.0), (2.0, 10.0), (3.0, 15.0)])
def test_bateman_peak_at_rise_time(rise, decay):
    t = np.arange(-2, 30, 0.001)
    g = bateman(t, rise, decay)
    assert g.max() == pytest.approx(1.0, abs=1e-6)
    assert t[g.argmax()] == pytest.approx(rise, abs=0.002)
    assert (g[t < 0] == 0).all()


def test_reproducible_by_seed():
    a = generate_session("equal", seed=7)
    b = generate_session("equal", seed=7)
    c = generate_session("equal", seed=8)
    assert a.signals.equals(b.signals) and a.reactions.equals(b.reactions)
    assert not a.signals.equals(c.signals)


def test_structure(session):
    cfg = load_config()
    n_q = len(cfg["synth"]["question_sequence"]) * cfg["synth"]["charts"]
    assert len(session.stimuli) == len(session.reactions) == n_q
    assert set(session.stimuli["type"]) == {"N", "R", "C"}
    assert sorted(session.stimuli["chart"].unique()) == [1, 2, 3]
    assert list(session.signals.columns) == ["time", "eda", "ppg", "resp", "mov"]
    assert session.signals["time"].iloc[-1] < session.meta["duration_s"]


@pytest.mark.parametrize("scenario,strong,weak", [("r_gt_c", "R", "C"), ("c_gt_r", "C", "R")])
def test_scenario_strength_order(scenario, strong, weak):
    s = generate_session(scenario, seed=3)
    m = s.reactions.groupby("type")["strength"].mean()
    assert m[strong] > 1.5 * m[weak]


def test_planted_scr_visible_without_noise():
    cfg = load_config(overrides={"synth": {"noise": {"levels": {"moderate": 0.0}},
                                           "eda": {"spontaneous_per_min": 0.0}}})
    s = generate_session("r_gt_c", seed=5, cfg=cfg, artifacts=False)
    fs = s.fs
    eda = s.signals["eda"].to_numpy()
    r = s.reactions[s.reactions["present"]].iloc[0]
    i0 = int(round(r["eda_onset_s"] * fs))
    ip = int(round((r["eda_onset_s"] + r["eda_rise_s"]) * fs))
    # подъём от начала до пика ≈ заложенной амплитуде (± вклад тоники и хвостов)
    assert eda[ip] - eda[i0] == pytest.approx(r["eda_amp_us"], rel=0.15)


def test_artifacts_recorded(session):
    gaps = session.artifacts[session.artifacts["type"] == "gap"]
    for _, g in gaps.iterrows():
        sig = session.signals
        m = (sig["time"] >= g["start"]) & (sig["time"] < g["end"])
        assert sig.loc[m, g["channel"]].isna().all()


def test_saved_session_loads(tmp_path, session):
    out = session.save(tmp_path / "sess")
    rec = load_signals_csv(out / "signals.csv")
    st = load_stimuli_csv(out / "stimuli.csv", duration=rec.duration)
    assert rec.fs == pytest.approx(session.fs)
    assert rec.channels == ["eda", "ppg", "resp", "mov"]
    assert len(st) == len(session.stimuli)
    assert np.allclose(st["onset"], session.stimuli["onset"], atol=1e-3)


def test_unknown_scenario():
    with pytest.raises(ValueError):
        generate_session("bogus")
