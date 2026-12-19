"""Командная строка: python -m polygraph <команда> ...

  generate  — сгенерировать синтетическую сессию
  validate  — загрузить и проверить файлы сигналов и стимулов
  preprocess — предобработка: обработанные ряды, таблица артефактов, отчёт
  features  — признаки реакций: таблица «стимул × признак» (CSV)
  run       — полный анализ: предобработка → признаки → скоринг → вероятность ML
              (--pdf — PDF-протокол, --edits — ручные правки из дашборда)
  train     — обучить ML-модель на синтетике (с базовыми решениями и отчётом)
  plot      — нарисовать сессию в PNG (--processed — после предобработки)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config
from .loaders import DataValidationError, load_signals, load_stimuli_csv


def _cmd_generate(a) -> int:
    from .synth import generate_session
    cfg = load_config(a.config)
    s = generate_session(a.scenario, seed=a.seed, cfg=cfg, noise=a.noise,
                         artifacts=not a.no_artifacts, profile=a.profile)
    out = s.save(a.out)
    if a.edf:
        from .edf import write_edf
        rates = {c: a.edf_slow_hz for c in ("eda", "resp", "mov")} if a.edf_slow_hz else None
        write_edf(out / "session.edf", s.signals, s.fs, s.stimuli, rates=rates)
        print(f"EDF+ (стимулы — аннотациями): {out / 'session.edf'}")
    m = s.meta
    print(f"Сессия сохранена в {out}: сценарий {m['scenario']}, seed {m['seed']}, "
          f"шум {m['noise']}, {m['duration_s']:.0f} с, {m['n_stimuli']} стимулов, "
          f"{m['n_reactions']} реакций, {len(s.artifacts)} записей об артефактах")
    return 0


NO_STIMULI = ("Ошибка: для {} нужна разметка стимулов: --stimuli CSV или аннотации EDF+ "
              "в формате «R5;R;2».")


def _load(a):
    cfg = load_config(a.config)
    rec = load_signals(a.signals, fs=a.fs, aliases=cfg["io"]["channel_aliases"])
    delay = cfg["io"]["default_answer_delay_s"]
    stim = None
    if a.stimuli:
        stim = load_stimuli_csv(a.stimuli, duration=rec.duration, default_answer_delay=delay)
    elif rec.annotations is not None and len(rec.annotations):
        from .edf import stimuli_from_annotations
        stim, warns = stimuli_from_annotations(rec, default_answer_delay=delay)
        rec.warnings += warns
        if stim is not None:
            rec.warnings.append(f"Разметка стимулов взята из аннотаций EDF+ ({len(stim)}).")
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


def _read_artifacts(path):
    import pandas as pd
    if not path:
        return None
    arts = pd.read_csv(path)
    if "source" not in arts.columns:
        arts["source"] = "manual"
    return arts


def _cmd_preprocess(a) -> int:
    import json
    from .preprocess import process
    rec, _ = _load(a)
    p = process(rec, load_config(a.config), artifacts=_read_artifacts(a.artifacts))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p.display_frame().to_csv(out / "processed.csv", index=False, float_format="%.5f")
    p.artifacts.to_csv(out / "artifacts.csv", index=False, float_format="%.3f")
    (out / "preprocess_report.json").write_text(
        json.dumps(p.report, ensure_ascii=False, indent=2), encoding="utf-8")
    fr = ", ".join(f"{k} {v * 100:.1f}%" for k, v in p.report["artifact_fraction"].items())
    print(f"Сохранено в {out}: {len(p.artifacts)} артефактов (доля записи: {fr})")
    if "beats" in p.report:
        b = p.report["beats"]
        print(f"Пульсовых волн: {b['n']}, достоверных: {b['valid']}")
    return 0


def _cmd_features(a) -> int:
    from .features import extract_features, windows_warnings
    from .preprocess import process
    cfg = load_config(a.config)
    rec, stim = _load(a)
    if stim is None:
        print(NO_STIMULI.format("расчёта признаков"), file=sys.stderr)
        return 2
    f = extract_features(process(rec, cfg, artifacts=_read_artifacts(a.artifacts)), stim, cfg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(a.out, index=False, float_format="%.5f")
    for w in windows_warnings(f):
        print(f"Предупреждение: {w}")
    summary = f.groupby("type").agg(n=("stim_idx", "size"), eda=("eda_detected", "sum"),
                                    eda_amp=("eda_amp", "mean"))
    print(f"Признаки сохранены: {a.out} ({len(f)} стимулов × {f.shape[1]} колонок)")
    print("Реакции КГР по типам вопросов (найдено / всего, средняя амплитуда, мкСм):")
    for typ, r in summary.iterrows():
        print(f"  {typ}: {int(r.eda)}/{int(r.n)}, {r.eda_amp:.3f}")
    n_art = int(f[[c for c in f.columns if c.startswith("art_")]].any(axis=1).sum())
    if n_art:
        print(f"Стимулов с артефактами хотя бы в одном канале: {n_art}")
    return 0


def _cmd_run(a) -> int:
    from .pipeline import DISCLAIMER, run_pipeline
    from .scoring import CATEGORY_LABELS
    cfg = load_config(a.config)
    rec, stim = _load(a)
    if stim is None:
        print(NO_STIMULI.format("анализа"), file=sys.stderr)
        return 2
    from .manual import ManualEdits
    manual = None
    if a.edits:
        manual = ManualEdits.from_json(Path(a.edits).read_text(encoding="utf-8"))
    res = run_pipeline(rec, stim, cfg, artifacts=_read_artifacts(a.artifacts), manual=manual)
    out = res.save(a.out)
    sc = res.scoring
    print(DISCLAIMER)
    print(f"\nФайл: {rec.source} ({rec.duration:.0f} с), анализ за {res.elapsed_s:.1f} с")
    print(f"Компоненты: {', '.join(sc.components)}")
    for q in sc.questions.itertuples():
        final = res.manual.category(q.question_id, q.category)
        mark = f" (вручную; авто — {CATEGORY_LABELS[q.category]})" if final != q.category else ""
        print(f"  {q.question_id}: сумма {q.total:+.0f} по {q.n_scored} баллам — "
              f"{CATEGORY_LABELS[final]}{mark}")
    mark = (f" (вручную; авто — {CATEGORY_LABELS[sc.category]})"
            if res.test_category != sc.category else "")
    print(f"Тест: сумма {sc.total:+.0f} — {CATEGORY_LABELS[res.test_category]}{mark}")
    if res.manual.log:
        print(f"Ручных изменений: {len(res.manual.log)}")
    if res.ml_proba is not None:
        att = res.results_table().query("attention")
        print(f"ML: вероятность реакции рассчитана; требуют внимания: {len(att)}")
        for r in att.itertuples():
            print(f"  {r.question_id} (предъявл. {r.chart}): ML {r.ml_proba * 100:.0f}% при "
                  f"«{CATEGORY_LABELS[r.category_auto]}»")
    for w in res.warnings:
        print(f"Предупреждение: {w}")
    if a.pdf:
        from .protocol import build_protocol
        build_protocol(res, out / "protocol.pdf", comment=a.comment or "",
                       specialist=a.specialist or "")
        print(f"Протокол: {out / 'protocol.pdf'}")
    print(f"\nРезультаты: {out}")
    return 0


def _cmd_train(a) -> int:
    from .ml import report_table, train_command
    cfg = load_config(a.config)
    model_path = a.model or cfg["ml"]["model_path"]
    rep = train_command(cfg, model_path, a.report, a.dataset, a.reuse, a.sessions)
    print(report_table(rep).to_string(index=False))
    fm = rep["final_model"]
    print(f"\nПринята (лучше всех базовых решений): {'да' if rep['accepted'] else 'НЕТ'}; "
          f"цель F1 ≥ {rep['target_f1']}: {'да' if rep['meets_target'] else 'НЕТ'}")
    print(f"Модель: {model_path} (параметры {fm['best_params']}), отчёт: {a.report}, "
          f"{rep['elapsed_s']} с")
    return 0 if rep["accepted"] else 1


def _cmd_plot(a) -> int:
    from .viz import plot_session_mpl
    rec, stim = _load(a)
    arts = _read_artifacts(a.artifacts)
    t_range = (a.start, a.end) if a.end else None
    signals = rec.signals
    if a.processed:
        from .preprocess import process
        p = process(rec, load_config(a.config), artifacts=arts)
        signals, arts = p.display_frame(), p.artifacts
    plot_session_mpl(signals, stim, arts, t_range=t_range, path=a.out)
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
    g.add_argument("--profile", default="default", help="профиль генератора: default, hard")
    g.add_argument("--out", required=True, help="папка для файлов сессии")
    g.add_argument("--edf", action="store_true", help="также сохранить session.edf (EDF+)")
    g.add_argument("--edf-slow-hz", type=float, default=32.0,
                   help="частота КГР/дыхания/движения в EDF (ФПГ — исходная); 0 — все исходные")
    g.set_defaults(func=_cmd_generate)

    t = sub.add_parser("train", help="обучить ML-модель на синтетике")
    t.add_argument("--sessions", type=int, help="сессий на сценарий (по умолчанию из конфига)")
    t.add_argument("--model", help="куда сохранить модель (по умолчанию ml.model_path)")
    t.add_argument("--report", default="reports/ml_report.json")
    t.add_argument("--dataset", default="data/ml_dataset.csv", help="кэш датасета")
    t.add_argument("--reuse", action="store_true", help="использовать сохранённый датасет")
    t.set_defaults(func=_cmd_train)

    for name, func, hlp in (("validate", _cmd_validate, "проверить входные файлы"),
                            ("preprocess", _cmd_preprocess, "предобработка сигналов"),
                            ("features", _cmd_features, "признаки реакций по стимулам"),
                            ("run", _cmd_run, "полный анализ сессии"),
                            ("plot", _cmd_plot, "нарисовать сессию в PNG")):
        c = sub.add_parser(name, help=hlp)
        c.add_argument("--signals", required=True, help="CSV или EDF/EDF+")
        c.add_argument("--stimuli", help="CSV разметки; для EDF+ можно не указывать — "
                       "берётся из аннотаций")
        c.add_argument("--fs", type=float, help="частота, если в CSV нет колонки time")
        if name in ("plot", "preprocess", "features", "run"):
            c.add_argument("--artifacts", help="CSV артефактов (type, channel, start, end); "
                           "для предобработки заменяет автоматическую разметку")
        if name in ("preprocess", "run"):
            c.add_argument("--out", required=True, help="папка для результатов")
        if name == "run":
            c.add_argument("--edits", help="JSON ручных правок (manual_edits.json из дашборда)")
            c.add_argument("--pdf", action="store_true", help="сформировать PDF-протокол")
            c.add_argument("--comment", help="комментарий специалиста для протокола")
            c.add_argument("--specialist", help="ФИО специалиста для протокола")
        if name == "features":
            c.add_argument("--out", default="features.csv", help="CSV признаков")
        if name == "plot":
            c.add_argument("--processed", action="store_true",
                           help="рисовать после предобработки (фазика КГР, ЧСС, артефакты)")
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
