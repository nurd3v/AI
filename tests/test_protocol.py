import io

import pytest

from polygraph.cli import main
from polygraph.config import load_config
from polygraph.loaders import Recording
from polygraph.manual import ManualEdits
from polygraph.pipeline import DISCLAIMER, run_pipeline
from polygraph.protocol import build_protocol
from polygraph.synth import generate_session

pypdf = pytest.importorskip("pypdf")
CFG = load_config()


def _text(data: bytes) -> list[str]:
    return [p.extract_text() for p in pypdf.PdfReader(io.BytesIO(data)).pages]


def _norm(s: str) -> str:
    return " ".join(s.split())


@pytest.fixture(scope="module")
def pdf_with_edits():
    s = generate_session("r_gt_c", seed=42)
    rec = Recording(s.signals, s.fs, source="session_42.csv", sha256="ab" * 32)
    m = ManualEdits()
    m.add_artifact("resp", 400, 406, "испытуемый заговорил")
    m.set_category("R2", "inconclusive", "significant", "реакция на фоне кашля")
    res = run_pipeline(rec, s.stimuli, CFG, manual=m)
    return build_protocol(res, comment="Повтор теста не требуется.", specialist="Иванов И. И.")


def test_disclaimer_on_every_page(pdf_with_edits):
    pages = _text(pdf_with_edits)
    assert len(pages) >= 3
    for p in pages:
        assert _norm(DISCLAIMER) in _norm(p)


def test_required_contents(pdf_with_edits):
    full = _norm(" ".join(_text(pdf_with_edits)))
    for needle in ("session_42.csv", "ab" * 32, "Версия ПО", "хеш", "Итог сравнительного",
                   "Стимулы, признаки и баллы", "Графики по предъявлениям",
                   "Ручные изменения", "испытуемый заговорил", "реакция на фоне кашля",
                   "сомнительно (вручную)", "Комментарий специалиста",
                   "Повтор теста не требуется.", "Иванов И. И.",
                   "не являются оценкой точности выявления обмана"):
        assert needle in full, needle


def test_no_edits_and_cli(tmp_path):
    assert main(["generate", "--scenario", "c_gt_r", "--seed", "3", "--out",
                 str(tmp_path / "s")]) == 0
    edits = ManualEdits()
    edits.set_category("R1", "inconclusive", "not_significant", "cli")
    (tmp_path / "e.json").write_text(edits.to_json(), encoding="utf-8")
    assert main(["run", "--signals", str(tmp_path / "s" / "signals.csv"),
                 "--stimuli", str(tmp_path / "s" / "stimuli.csv"), "--out", str(tmp_path / "o"),
                 "--edits", str(tmp_path / "e.json"), "--pdf", "--comment", "тест"]) == 0
    data = (tmp_path / "o" / "protocol.pdf").read_bytes()
    full = _norm(" ".join(_text(data)))
    assert "SHA-256" in full and "cli" in full and "тест" in full


def test_protocol_without_edits_or_ml(tmp_path):
    s = generate_session("equal", seed=5)
    res = run_pipeline(Recording(s.signals, s.fs), s.stimuli, CFG, ml_model=None)
    data = build_protocol(res, tmp_path / "p.pdf")
    full = _norm(" ".join(_text(data)))
    assert "Ручных изменений нет" in full and "не использована" in full
    assert (tmp_path / "p.pdf").exists()
