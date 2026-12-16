"""Командная строка: python -m polygraph <команда> ...

  generate  — сгенерировать синтетическую сессию
  validate  — загрузить и проверить файлы сигналов и стимулов
  plot      — нарисовать сессию в PNG
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config
from .loaders import DataValidationError, load_signals_csv, load_stimuli_csv


def _cmd_generate(a) -> int:
    from .synth import generate_session
    cfg = load_config(a.config)
    s = generate_session(a.scenario, seed=a.seed, cfg=cfg, noise=a.noise,
                         artifacts=not a.no_artifacts)
    out = s.save(a.out)
    m = s.meta
    print(f"Сессия сохранена в {out}: сценарий {m['scenario']}, seed {m['seed']}, "
          f"шум {m['noise']}, {m['duration_s']:.0f} с, {m['n_stimuli']} стимулов, "
          f"{m['n_reactions']} реакций, {len(s.artifacts)} записей об артефактах")
    return 0


def _load(a):
    cfg = load_config(a.config)
    rec = load_signals_csv(a.signals, fs=a.fs, aliases=cfg["io"]["channel_aliases"])
    stim = None
    if a.stimuli:
        stim = load_stimuli_csv(a.stimuli, duration=rec.duration,
                                default_answer_delay=cfg["io"]["default_answer_delay_s"])
    return rec, stim


def _cmd_validate(a) -> int:
    rec, stim = _load(a)
    print(f"Файл: {rec.source}  SHA-256: {rec.sha256[:16]}…")
    print(f"Частота: {rec.fs:.2f} Гц, длительность: {rec.duration:.1f} с, "
          f"каналы: {', '.join(f'{k}←{v}' for k, v in rec.channel_map.items())}")
    for ch in rec.channels:
        nan = rec.signals[ch].isna().mean() * 100
        print(f"  {ch}: пропусков {nan:.2f}%")
    if stim is not None:
        counts = stim["type"].value_counts().to_dict()
        print(f"Стимулов: {len(stim)} {counts}, предъявлений: {stim['chart'].nunique()}")
    for w in rec.warnings:
        print(f"Предупреждение: {w}")
    return 0


def _cmd_plot(a) -> int:
    import pandas as pd
    from .viz import plot_session_mpl
    rec, stim = _load(a)
    arts = pd.read_csv(a.artifacts) if a.artifacts else None
    t_range = (a.start, a.end) if a.end else None
    plot_session_mpl(rec.signals, stim, arts, t_range=t_range, path=a.out)
    print(f"График сохранён: {a.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="polygraph", description="ИИ-полиграф MVP")
    p.add_argument("--config", help="пользовательский YAML поверх config/default.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="сгенерировать синтетическую сессию")
    g.add_argument("--scenario", default="r_gt_c", choices=["r_gt_c", "c_gt_r", "equal"])
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--noise", choices=["low", "moderate", "high"])
    g.add_argument("--no-artifacts", action="store_true")
    g.add_argument("--out", required=True, help="папка для файлов сессии")
    g.set_defaults(func=_cmd_generate)

    for name, func, hlp in (("validate", _cmd_validate, "проверить входные файлы"),
                            ("plot", _cmd_plot, "нарисовать сессию в PNG")):
        c = sub.add_parser(name, help=hlp)
        c.add_argument("--signals", required=True)
        c.add_argument("--stimuli")
        c.add_argument("--fs", type=float, help="частота, если в CSV нет колонки time")
        if name == "plot":
            c.add_argument("--artifacts", help="CSV артефактов (type, channel, start, end)")
            c.add_argument("--start", type=float, default=0.0)
            c.add_argument("--end", type=float)
            c.add_argument("--out", default="session.png")
        c.set_defaults(func=func)
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # кириллица в консоли Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    a = build_parser().parse_args(argv)
    try:
        return a.func(a)
    except DataValidationError as e:
        print(f"Ошибка данных: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
