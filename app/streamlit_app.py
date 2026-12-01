"""MANGYSTAU AI DIGITAL TWIN — приложение на Python-ядре (шаг 5.1).

Запуск из корня:  .venv\Scripts\streamlit run app\streamlit_app.py
Цепочка: погода → нагрузка → допустимые токи → режим по часам → N-1 → превентивные меры. Расчёт — twin/day.py
(сверен с экспериментами A и C: validation/check_app.py); страницы — app/views.py; здесь только навигация.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import views as V  # noqa: E402

st.set_page_config(page_title="Цифровой двойник Мангистау", page_icon="⚡", layout="wide")

PAGES = [st.Page(V.page_weather, title="1 · Погода", icon="🌤️", default=True, url_path="weather"),
         st.Page(V.page_load, title="2 · Нагрузка", icon="📈", url_path="load"),
         st.Page(V.page_ratings, title="3 · Допустимый ток", icon="🌡️", url_path="ratings"),
         st.Page(V.page_about, title="О модели", icon="ℹ️", url_path="about")]

st.session_state["ctx"] = V.sidebar()
st.navigation(PAGES).run()
