"""Графики сессии: matplotlib (PNG/PDF-протокол) и plotly (дашборд)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TYPE_COLORS = {"N": "#8c8c8c", "R": "#d62728", "C": "#1f77b4", "O": "#9467bd"}
TYPE_NAMES = {"N": "нейтральный", "R": "проверочный", "C": "контрольный", "O": "прочий"}
CHANNEL_LABELS = {"eda": "КГР, мкСм", "eda_tonic": "КГР тоника", "eda_phasic": "КГР фазика",
                  "ppg": "ФПГ", "hr": "ЧСС, уд/мин", "ppg_amp": "Ампл. пульса",
                  "resp": "Дыхание", "mov": "Движение"}
CHANNEL_ORDER = ["eda", "eda_phasic", "ppg", "hr", "ppg_amp", "resp", "mov"]


def _channels(signals: pd.DataFrame, channels=None) -> list[str]:
    return [c for c in (channels or CHANNEL_ORDER) if c in signals.columns]


def _base(ch: str) -> str:
    """Исходный канал для производного ряда (артефакты берутся с него)."""
    return "ppg" if ch in ("hr", "ppg_amp") else ch.split("_")[0]


def _decimate(signals: pd.DataFrame, max_points: int) -> pd.DataFrame:
    step = max(1, len(signals) // max_points)
    return signals.iloc[::step]


def plot_session_mpl(signals, stimuli=None, artifacts=None, t_range=None, path=None,
                     max_points: int = 40000, channels=None):
    """Статичный график всех каналов с маркерами стимулов и артефактами."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sig = signals
    if t_range is not None:
        lo, hi = t_range
        sig = sig[(sig["time"] >= lo) & (sig["time"] <= hi)]
        if stimuli is not None:
            stimuli = stimuli[(stimuli["onset"] >= lo) & (stimuli["onset"] <= hi)]
        if artifacts is not None:
            artifacts = artifacts[(artifacts["end"] >= lo) & (artifacts["start"] <= hi)]
    sig = _decimate(sig, max_points)
    chans = _channels(sig, channels)
    fig, axes = plt.subplots(len(chans), 1, sharex=True, figsize=(14, 2.2 * len(chans)))
    axes = np.atleast_1d(axes)
    for ax, ch in zip(axes, chans):
        ax.plot(sig["time"], sig[ch], lw=0.6, color="black")
        ax.set_ylabel(CHANNEL_LABELS.get(ch, ch))
        if stimuli is not None:
            for _, s in stimuli.iterrows():
                ax.axvline(s["onset"], color=TYPE_COLORS[s["type"]], lw=1, alpha=0.8)
        if artifacts is not None and len(artifacts):
            for _, a in artifacts[artifacts["channel"] == _base(ch)].iterrows():
                ax.axvspan(a["start"], a["end"], color="orange", alpha=0.3, lw=0)
    if stimuli is not None:
        top = axes[0]
        lo, hi = sig["time"].iloc[0], sig["time"].iloc[-1]
        for _, s in stimuli.iterrows():
            if lo <= s["onset"] <= hi:
                top.text(s["onset"], 1.02, s["question_id"], transform=top.get_xaxis_transform(),
                         color=TYPE_COLORS[s["type"]], fontsize=7, ha="center")
    axes[-1].set_xlim(sig["time"].iloc[0], sig["time"].iloc[-1])
    axes[-1].set_xlabel("Время, с")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=120)
        plt.close(fig)
    return fig


def plot_session_plotly(signals, stimuli=None, artifacts=None, max_points: int = 60000,
                        channels=None):
    """Интерактивный график для Streamlit (масштабирование, подсказки)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sig = _decimate(signals, max_points)
    chans = _channels(sig, channels)
    fig = make_subplots(rows=len(chans), cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        subplot_titles=[CHANNEL_LABELS.get(c, c) for c in chans])
    for i, ch in enumerate(chans, start=1):
        fig.add_trace(go.Scattergl(x=sig["time"], y=sig[ch], mode="lines", name=ch,
                                   line=dict(width=1, color="black"), showlegend=False),
                      row=i, col=1)
        if artifacts is not None and len(artifacts):
            for _, a in artifacts[artifacts["channel"] == _base(ch)].iterrows():
                fig.add_vrect(x0=a["start"], x1=a["end"], fillcolor="orange", opacity=0.3,
                              line_width=0, row=i, col=1)
    if stimuli is not None:
        for _, s in stimuli.iterrows():
            fig.add_vline(x=s["onset"], line_color=TYPE_COLORS[s["type"]], line_width=1,
                          opacity=0.8, row="all", col=1)
        # Подписи вопросов на верхней панели
        fig.add_trace(go.Scatter(
            x=stimuli["onset"], y=[sig[chans[0]].max()] * len(stimuli), mode="markers+text",
            text=stimuli["question_id"], textposition="top center",
            marker=dict(color=[TYPE_COLORS[t] for t in stimuli["type"]], size=6),
            hovertext=[f"{q} ({TYPE_NAMES[t]}), предъявление {c}" for q, t, c in
                       zip(stimuli["question_id"], stimuli["type"], stimuli["chart"])],
            hoverinfo="text", showlegend=False), row=1, col=1)
    fig.update_layout(height=220 * len(chans), margin=dict(l=40, r=10, t=30, b=30))
    fig.update_xaxes(title_text="Время, с", row=len(chans), col=1)
    return fig
