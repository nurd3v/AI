"""Генератор синтетических полиграфных сессий с известной разметкой (ТЗ, п. 9.2).

Сессия: КГР (мкСм), ФПГ (усл. ед.), дыхание (усл. ед.), канал движения + разметка
стимулов N/R/C в формате п. 5.3 + «истинная» разметка реакций и артефактов.
Генерация детерминирована по seed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import config_hash, deep_merge, load_config
from .loaders import STIMULI_COLUMNS, save_stimuli_csv

SCENARIOS = ("r_gt_c", "c_gt_r", "equal")

_TEXT = {"N": "Нейтральный вопрос", "R": "Проверочный вопрос",
         "C": "Контрольный вопрос", "O": "Прочий вопрос"}


# ---------------------------------------------------------------- формы реакций
def bateman_tau_rise(rise_s: float, tau_decay: float) -> float:
    """Подбирает τ нарастания так, чтобы пик би-экспоненты был через rise_s секунд.

    Пик exp(-t/τd) - exp(-t/τr) находится в t* = τr·τd·ln(τd/τr)/(τd-τr);
    t* монотонно растёт по τr, поэтому решаем бисекцией.
    """
    if rise_s >= tau_decay:
        raise ValueError("Время нарастания должно быть меньше τ спада")

    def peak(tr):
        return tr * tau_decay * np.log(tau_decay / tr) / (tau_decay - tr)

    lo, hi = 1e-4, tau_decay * (1 - 1e-6)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if peak(mid) < rise_s else (lo, mid)
    return 0.5 * (lo + hi)


def bateman(t: np.ndarray, rise_s: float, tau_decay: float) -> np.ndarray:
    """Би-экспоненциальная кривая с пиком 1.0 через rise_s после t=0 (0 при t<0)."""
    tr = bateman_tau_rise(rise_s, tau_decay)
    tt = np.clip(t, 0, None)
    g = np.exp(-tt / tau_decay) - np.exp(-tt / tr)
    tp = tr * tau_decay * np.log(tau_decay / tr) / (tau_decay - tr)
    g /= np.exp(-tp / tau_decay) - np.exp(-tp / tr)
    g[t < 0] = 0.0
    return g


def _slow_wander(t, rng, periods=(60, 300), n=3):
    """Медленный дрейф: сумма синусоид со случайными периодами и фазами, СКО≈1."""
    out = np.zeros_like(t)
    for _ in range(n):
        p = rng.uniform(*periods)
        out += np.sin(2 * np.pi * t / p + rng.uniform(0, 2 * np.pi))
    return out / np.sqrt(n / 2)


# ---------------------------------------------------------------- результат
@dataclass
class SyntheticSession:
    signals: pd.DataFrame      # time, eda, ppg, resp, mov
    stimuli: pd.DataFrame      # формат п. 5.3
    reactions: pd.DataFrame    # истинные параметры реакций по стимулам
    artifacts: pd.DataFrame    # истинные артефакты: type, channel, start, end
    meta: dict
    truth_hr: pd.DataFrame | None = None   # истинная мгновенная ЧСС, 4 Гц

    @property
    def fs(self) -> float:
        return float(self.meta["fs"])

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.signals.to_csv(out / "signals.csv", index=False, float_format="%.6f")
        save_stimuli_csv(self.stimuli, out / "stimuli.csv")
        self.reactions.to_csv(out / "truth_reactions.csv", index=False, float_format="%.4f")
        self.artifacts.to_csv(out / "truth_artifacts.csv", index=False, float_format="%.3f")
        if self.truth_hr is not None:
            self.truth_hr.to_csv(out / "truth_hr.csv", index=False, float_format="%.3f")
        (out / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        return out


# ---------------------------------------------------------------- генератор
def _schedule(S, rng) -> pd.DataFrame:
    rows, t = [], S["lead_in_s"]
    for chart in range(1, S["charts"] + 1):
        for qid in S["question_sequence"]:
            typ = qid[0].upper()
            rows.append({"onset": t, "answer_time": t + rng.uniform(*S["answer_delay_s"]),
                         "question_id": qid, "type": typ, "chart": chart,
                         "text": f"{_TEXT[typ]} {qid}"})
            t += rng.uniform(*S["isi_s"])
        t += S["chart_pause_s"]
    return pd.DataFrame(rows, columns=STIMULI_COLUMNS)


def _apply_dropout(reactions: pd.DataFrame, dropout: dict, rng) -> pd.DataFrame:
    """Обнуляет проявление реакции в части каналов (хотя бы один канал остаётся)."""
    cols = {"eda": ["eda_amp_us"], "hr": ["hr_delta_bpm"], "ppg": ["ppg_amp_drop"],
            "resp": ["resp_suppression", "resp_hold_s"]}
    names = list(cols)
    r = reactions.copy()
    for i in r.index[r["present"]]:
        drop = [rng.random() < dropout.get(ch, 0.0) for ch in names]
        if all(drop):
            drop[int(rng.integers(len(names)))] = False
        for ch, d in zip(names, drop):
            if d:
                r.loc[i, cols[ch]] = 0.0
    return r


def _draw_reactions(stimuli, S, scenario, rng) -> pd.DataFrame:
    spec = S["scenarios"][scenario]
    E, P, R = S["eda"], S["ppg"], S["resp"]
    rows = []
    for i, st in stimuli.iterrows():
        sp = spec[st["type"]]
        present = bool(rng.random() < sp["p"])
        strength = 0.0
        if present:
            strength = (sp["strength"] * rng.lognormal(0.0, S["strength_jitter_sigma"])
                        * S["habituation"] ** (st["chart"] - 1))
        lat = rng.uniform(*E["latency_s"])
        hold = present and rng.random() < min(1.0, R["hold_prob_at_strength_1"] * strength)
        rows.append({
            "stim_idx": i, "question_id": st["question_id"], "type": st["type"],
            "chart": st["chart"], "onset": st["onset"], "present": present,
            "strength": strength,
            "eda_latency_s": lat, "eda_onset_s": st["onset"] + lat,
            "eda_rise_s": rng.uniform(*E["rise_s"]), "eda_decay_s": rng.uniform(*E["decay_s"]),
            "eda_amp_us": E["scr_amp_us_at_strength_1"] * strength,
            "hr_latency_s": rng.uniform(1.0, 3.0),
            "hr_delta_bpm": P["hr_delta_bpm_at_strength_1"] * strength * rng.uniform(0.7, 1.3),
            "ppg_latency_s": rng.uniform(2.0, 4.0),
            "ppg_amp_drop": min(0.8, P["amp_drop_at_strength_1"] * strength * rng.uniform(0.7, 1.3)),
            "resp_latency_s": rng.uniform(1.0, 3.0),
            "resp_suppression": min(0.9, R["suppression_at_strength_1"] * strength
                                    * rng.uniform(0.7, 1.3)),
            "resp_hold_s": rng.uniform(*R["hold_s"]) if hold else 0.0,
        })
    return pd.DataFrame(rows)


def generate_session(scenario: str = "r_gt_c", seed: int = 0, cfg: dict | None = None,
                     noise: str | None = None, artifacts: bool = True,
                     profile: str | None = None) -> SyntheticSession:
    """Генерирует одну сессию.

    scenario: r_gt_c («R > C»), c_gt_r («C > R»), equal («нет различий»).
    noise: low / moderate / high (по умолчанию — из конфигурации).
    profile: None/"default" или имя из synth.profiles (например, "hard").
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Неизвестный сценарий {scenario!r}; допустимо: {SCENARIOS}")
    cfg = cfg or load_config()
    S = cfg["synth"]
    if profile and profile != "default":
        if profile not in S.get("profiles", {}):
            raise ValueError(f"Неизвестный профиль {profile!r}; допустимо: {list(S['profiles'])}")
        S = deep_merge(S, S["profiles"][profile])
    rng = np.random.default_rng(seed)
    fs = float(S["fs"])
    noise = noise or S["noise"]["level"]
    k_noise = S["noise"]["levels"][noise]

    stimuli = _schedule(S, rng)
    reactions = _draw_reactions(stimuli, S, scenario, rng)
    if any(v > 0 for v in S.get("channel_dropout", {}).values()):
        # отдельный генератор: профиль по умолчанию воспроизводится бит в бит
        reactions = _apply_dropout(reactions, S["channel_dropout"],
                                   np.random.default_rng([seed, 1]))
    duration = float(stimuli["onset"].iloc[-1] + S["tail_s"])
    n = int(round(duration * fs))
    t = np.arange(n) / fs
    react = reactions[reactions["present"]]

    # --- дыхание (первым: от его фазы зависит дыхательная аритмия ЧСС) ---
    R = S["resp"]
    rate = rng.uniform(*R["rate_bpm"]) / 60.0 * (1 + 0.05 * _slow_wander(t, rng))
    resp_amp = np.ones(n)
    for _, r in react.iterrows():
        k = bateman(t - r["onset"] - r["resp_latency_s"], 2.0, 6.0)
        resp_amp *= 1 - r["resp_suppression"] * k
        rate *= 1 - 0.1 * r["strength"] * k
        if r["resp_hold_s"] > 0:
            h0 = r["onset"] + r["resp_latency_s"]
            rate[(t >= h0) & (t < h0 + r["resp_hold_s"])] = 0.0   # задержка дыхания
    resp_phase = np.cumsum(rate) / fs
    resp = resp_amp * (np.sin(2 * np.pi * resp_phase) + 0.2 * np.sin(4 * np.pi * resp_phase))
    resp += k_noise * S["noise"]["resp_sd"] * rng.standard_normal(n)

    # --- пульс (ФПГ) ---
    P = S["ppg"]
    hr = (rng.uniform(*P["hr_bpm"]) + 2.0 * np.sin(2 * np.pi * resp_phase)
          + 2.0 * _slow_wander(t, rng))
    ppg_amp = np.ones(n)
    for _, r in react.iterrows():
        hr += r["hr_delta_bpm"] * bateman(t - r["onset"] - r["hr_latency_s"], 2.0, 5.0)
        ppg_amp *= 1 - r["ppg_amp_drop"] * bateman(t - r["onset"] - r["ppg_latency_s"], 3.0, 8.0)
    beat_phase = np.mod(np.cumsum(hr / 60.0) / fs, 1.0)
    wave = (np.exp(-0.5 * ((beat_phase - 0.20) / 0.07) ** 2)
            + 0.4 * np.exp(-0.5 * ((beat_phase - 0.45) / 0.10) ** 2))
    ppg = ppg_amp * (wave - wave.mean()) + 0.1 * np.sin(2 * np.pi * resp_phase)
    ppg += k_noise * S["noise"]["ppg_sd"] * rng.standard_normal(n)

    # --- КГР: тоника + дрейф + фазические реакции + спонтанные ---
    E = S["eda"]
    tonic = (rng.uniform(*E["tonic_us"])
             + E["tonic_drift_us"] * _slow_wander(t, rng, periods=E["tonic_drift_period_s"]))
    phasic = np.zeros(n)
    for _, r in react.iterrows():
        phasic += r["eda_amp_us"] * bateman(t - r["eda_onset_s"], r["eda_rise_s"],
                                            r["eda_decay_s"])
    for ts in rng.uniform(0, duration, rng.poisson(E["spontaneous_per_min"] * duration / 60)):
        phasic += rng.uniform(*E["spontaneous_amp_us"]) * bateman(
            t - ts, rng.uniform(*E["rise_s"]), rng.uniform(*E["decay_s"]))
    eda = np.clip(tonic, 0.5, None) + phasic
    eda += k_noise * S["noise"]["eda_sd_us"] * rng.standard_normal(n)

    # --- канал движения ---
    mov = 0.05 * rng.standard_normal(n)

    # --- артефакты ---
    art_rows = []
    if artifacts:
        A = S["artifacts"]

        def events(rate_per_10min):
            return np.sort(rng.uniform(0, duration - 10, rng.poisson(rate_per_10min * duration / 600)))

        for t0 in events(A["movement_per_10min"]):
            d = rng.uniform(*A["movement_s"])
            m = (t >= t0) & (t < t0 + d)
            k = int(m.sum())
            mov[m] += rng.uniform(1.0, 3.0) * rng.standard_normal(k)
            jump = rng.uniform(0.5, 2.0) * rng.choice([-1, 1])
            eda[m] += jump * np.exp(-np.arange(k) / (0.3 * fs))  # мгновенный скачок
            ppg[m] += rng.uniform(1.0, 3.0) * rng.standard_normal(k)
            resp[m] += rng.uniform(1.0, 2.0) * np.sin(np.linspace(0, np.pi, k))
            for ch in ("eda", "ppg", "resp", "mov"):
                art_rows.append({"type": "movement", "channel": ch, "start": t0, "end": t0 + d})
        for t0 in events(A["saturation_per_10min"]):
            d = rng.uniform(*A["saturation_s"])
            eda[(t >= t0) & (t < t0 + d)] = A["saturation_value_us"]
            art_rows.append({"type": "saturation", "channel": "eda", "start": t0, "end": t0 + d})
        for t0 in events(A["gap_per_10min"]):
            d = rng.uniform(*A["gap_s"])
            ch = rng.choice(["eda", "ppg", "resp"])
            sig = {"eda": eda, "ppg": ppg, "resp": resp}[ch]
            sig[(t >= t0) & (t < t0 + d)] = np.nan
            art_rows.append({"type": "gap", "channel": ch, "start": t0, "end": t0 + d})

    signals = pd.DataFrame({"time": t, "eda": eda, "ppg": ppg, "resp": resp, "mov": mov})
    art_df = pd.DataFrame(art_rows, columns=["type", "channel", "start", "end"])
    meta = {
        "generator": "polygraph.synth", "version": __version__, "scenario": scenario,
        "profile": profile or "default",
        "seed": int(seed), "noise": noise, "fs": fs, "duration_s": duration,
        "n_stimuli": len(stimuli), "n_reactions": int(reactions["present"].sum()),
        "synth_config_hash": config_hash(S),
    }
    step = int(fs // 4)
    truth_hr = pd.DataFrame({"time": t[::step], "hr_bpm": hr[::step]})
    return SyntheticSession(signals, stimuli, reactions, art_df, meta, truth_hr)
