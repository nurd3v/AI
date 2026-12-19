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
                     max_points: int = 40000, channels=None, figsize=None, dpi: int = 120):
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
    fig, axes = plt.subplots(len(chans), 1, sharex=True,
                             figsize=figsize or (14, 2.2 * len(chans)))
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
        fig.savefig(path, dpi=dpi)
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


# ---------------------------------------------------------------- SHAP
# Цвета проверены валидатором палитры (dataviz): ΔE для дальтоников 22.5, контраст ≥ 3:1.
SHAP_UP, SHAP_DOWN, SHAP_MAG = "#d03b3b", "#2370cd", "#2370cd"


def plot_shap_global_plotly(importance: dict, labels: dict | None = None, top: int = 10):
    """Глобальная важность: среднее |SHAP| по обучающим окнам (одна величина → один цвет)."""
    import plotly.graph_objects as go
    labels = labels or {}
    items = list(importance.items())[:top][::-1]
    names = [labels.get(k, k) for k, _ in items]
    vals = [v for _, v in items]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h", marker=dict(color=SHAP_MAG, cornerradius=4),
        text=[f"{v:.2f}" for v in vals], textposition="outside",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(height=40 + 28 * len(items), margin=dict(l=10, r=40, t=10, b=30),
                      xaxis_title="Среднее |вклад| в логит вероятности", bargap=0.35,
                      plot_bgcolor="white")
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee", zeroline=False)
    return fig


def plot_shap_local_plotly(contrib: pd.DataFrame, proba: float | None = None):
    """Вклад признаков в вероятность реакции для одного стимула.
    contrib: label, value, shap (из PipelineResult.top_contributions)."""
    import plotly.graph_objects as go
    c = contrib.iloc[::-1]
    colors = [SHAP_UP if v > 0 else SHAP_DOWN for v in c["shap"]]
    text = [f"{s:+.2f}" for s in c["shap"]]
    ylab = [f"{lab} = {_fmt(v)}" for lab, v in zip(c["label"], c["value"])]
    fig = go.Figure(go.Bar(
        x=c["shap"], y=ylab, orientation="h", marker=dict(color=colors, cornerradius=4),
        text=text, textposition="outside",
        hovertemplate="%{y}<br>вклад %{x:+.3f}<extra></extra>"))
    fig.add_vline(x=0, line_color="#888888", line_width=1)
    title = f"Вероятность реакции {proba * 100:.0f} %" if proba is not None else None
    fig.update_layout(height=60 + 30 * len(c), margin=dict(l=10, r=50, t=30 if title else 10, b=30),
                      title=dict(text=title, font=dict(size=14)) if title else None,
                      xaxis_title="Вклад в логит: > 0 повышает вероятность, < 0 понижает",
                      bargap=0.35, plot_bgcolor="white")
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee", zeroline=False)
    return fig


def plot_shap_local_mpl(contrib: pd.DataFrame, proba: float | None = None, path=None):
    """Статичная версия для PDF-протокола."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = contrib.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(c) + 0.9))
    colors = [SHAP_UP if v > 0 else SHAP_DOWN for v in c["shap"]]
    ylab = [f"{lab} = {_fmt(v)}" for lab, v in zip(c["label"], c["value"])]
    ax.barh(ylab, c["shap"], color=colors, height=0.6)
    for y, s in enumerate(c["shap"]):
        ax.text(s, y, f" {s:+.2f} " , va="center", ha="left" if s > 0 else "right", fontsize=8)
    ax.axvline(0, color="#888888", lw=1)
    ax.set_xlabel("Вклад в логит: > 0 повышает вероятность реакции", fontsize=8)
    ax.tick_params(labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    lim = max(abs(c["shap"]).max() * 1.35, 0.1)
    ax.set_xlim(-lim, lim)
    if proba is not None:
        ax.set_title(f"Вероятность реакции {proba * 100:.0f} %", fontsize=10)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def _fmt(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if np.isnan(v):
        return "—"
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.2f}"
