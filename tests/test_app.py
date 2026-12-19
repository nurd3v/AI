"""Дымовой тест дашборда: запуск и ручная корректировка через Streamlit AppTest."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def _edits(at):
    return next(iter(at.session_state["edits"].values()))


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def _select(at, label, text):
    box = next(b for b in at.selectbox if b.label == label)
    box.select_index(next(i for i, o in enumerate(box.options) if text in o))


def _submit(at, label):
    next(b for b in at.button if b.label == label).click()
    at.run()
    assert not at.exception, at.exception


def test_dashboard_runs(app):
    assert any("Не является заключением о правдивости" in w.value for w in app.warning)
    assert "Ручная корректировка" in [h.value for h in app.subheader]


def test_category_override_logged(app):
    _select(app, "Что изменить", "вопрос R1")
    _select(app, "Категория", "сомнительно")
    next(t for t in app.text_input if t.label == "Обоснование").input("проверка")
    _submit(app, "Применить")
    e = _edits(app)
    assert e.categories["R1"]["category"] == "inconclusive"
    assert e.log[-1]["comment"] == "проверка"
    assert any("✎ вручную" in m.value for m in app.markdown)


def test_artifact_remove_and_add(app):
    box = next(b for b in app.selectbox if b.label == "Отметка")
    box.select_index(0)
    _submit(app, "Снять отметку")
    assert len(_edits(app).removed) == 1
    _submit(app, "Поставить отметку")                 # канал по умолчанию, 0–1 с
    e = _edits(app)
    assert len(e.added) == 1 and [x["action"] for x in e.log] == ["artifact_removed",
                                                                  "artifact_added"]
    assert any(b.label == "Вернуть отметку" for b in app.button)


def test_protocol_download(app):
    next(t for t in app.text_area if t.label == "Комментарий специалиста").input("ок")
    _submit(app, "Сформировать протокол")
    key, data = app.session_state["pdf"]
    assert data[:5] == b"%PDF-"
