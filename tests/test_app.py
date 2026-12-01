"""Дымовой тест приложения (шаг 5.1): каждая страница открывается без исключений и ошибок, кнопки расчёта работают.

Страницы вызываются напрямую (AppTest.from_function): AppTest в Streamlit 1.67 не переключает страницы,
заданные функциями через st.navigation. Главный файл проверяется отдельно — он строит навигацию и первую страницу.
Сутки — по умолчанию (архив, 12.07.2025), без интернета.
"""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest

APP = Path(__file__).resolve().parent.parent / "app"
PAGES = {"page_weather": "1 · Погода", "page_load": "2 · Нагрузка", "page_ratings": "3 · Допустимый ток",
         "page_regime": "4 · Режим", "page_n1": "5 · Карта риска N-1", "page_preventive": "6 · Превентивные меры",
         "page_about": "О модели"}


def _run_page(name, app_dir):
    import sys
    sys.path.insert(0, app_dir)
    import streamlit as st
    import views as V
    st.session_state["ctx"] = V.sidebar()
    getattr(V, name)()


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_main_script():
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=300)
    at.run()
    _ok(at)
    assert at.header[0].value.startswith("1 · Погода")


@pytest.mark.parametrize("name", list(PAGES))
def test_page(name):
    at = AppTest.from_function(_run_page, args=(name, str(APP)), default_timeout=300)
    at.run()
    _ok(at)
    assert at.header[0].value.startswith(PAGES[name])
    if len(at.button):                       # «Рассчитать N-1», «Рассчитать меры»
        at.button[0].click().run()
        _ok(at)
        assert len(at.metric) >= 3 and len(at.dataframe) >= 1
