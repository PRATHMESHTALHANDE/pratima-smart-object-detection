"""Headless Streamlit UI smoke tests via AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_boots_cleanly() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    assert len(at.title) == 1
    assert "Pratima" in at.title[0].value
    assert len(at.chat_input) == 1
