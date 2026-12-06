# MANGYSTAU AI DIGITAL TWIN

Прототип интеллектуального цифрового двойника региональной электрической сети Мангистауской области.
Задача: заранее, на сутки вперёд, находить часы и отказы оборудования, при которых режим сети станет
недопустимым, и предлагать превентивные меры.

**Цепочка:** погода → прогноз нагрузки (ML) → динамический допустимый ток линий (DLR) →
проверка N-1 по каждому часу → превентивная оптимизация → корректирующие действия.

## Статус

Прототип. Расчётные методы реальные и проверены, **исходные данные условные** (см. ниже).
Корректное название на текущем этапе — *прототип* цифрового двойника, а не цифровой двойник реальной сети.

| Компонент | Состояние |
|---|---|
| Расчёт режима (AC, Ньютон–Рафсон → демпфированный Ньютон → метод продолжения) | реализован, независимо проверен |
| Острова с местной генерацией, АЧР | реализовано |
| Предел передаваемой мощности (P–V), отделение от численной несходимости | реализовано, проверено |
| DLR (упрощённый тепловой баланс IEEE 738) | реализовано в JS; в Python — `twin/dlr.py`: угол ветра по пролётам, ветер ERA5 приведён к станциям, проверка по таблицам ПУЭ |
| Прогноз нагрузки (нейросеть vs линейная модель) | реализовано на **синтетической** истории; эксперимент B (на реальной погоде): нейросеть лишь на 4–5 % точнее честной линейной модели |
| N-1 по 24 часам (336 расчётов), превентивные меры, ограничения скорости набора | реализовано |
| Схема сети Мангистау | **условная** (`network.yaml`): 8 узлов, 11 линий — для сверок; **по открытым источникам** (`network_real.yaml`): 2 острова 110 кВ по OSM, без Актау/Жетыбая/Жанаозена |
| Реальная погода (Open-Meteo: архив ERA5 2023–2025, прогноз) | загружается (`twin/weather.py`), сверена со станциями; **в расчёты ещё не подключена** |
| Реальная нагрузка | почасовых данных **нет**; годовое потребление и максимумы МРЭК — в `data/network_sources/load_facts.yaml`, оценки по ПС для `network_real.yaml` |
| Трансформаторы 220/110 и 110/10 | в Python-ядре и `network_real.yaml` (П-схема, типовые параметры ГОСТ; РПН и реакторы — нет); JS-ядро — без трансформаторов |
| Суточный график агрегатов (минимальная загрузка, пуск, скорость набора, мин. время работы/простоя) | `twin/dispatch.py`, MILP; параметры МАЭК — допущения |
| Интервалы P10–P90 прогноза погоды на сутки | `twin/uncertainty.py`, калиброваны по ERA5 2023–2024, проверены на 2025 |
| Динамика, релейная защита | **не моделируются** |

## Структура

```
data/           параметры сети: network.yaml (условная), network_real.yaml (по открытым источникам), точки погоды
                (weather_points.yaml) — у каждого значения пометка «источник» или «допущение»;
                data/weather/ — почасовая погода Open-Meteo (CSV); data/osm/ — снимок OpenStreetMap;
                data/network_sources/ — таблицы OSM, факты из документов (documents.yaml), опознание ПС
twin/           Python-ядро: network.py — загрузка данных, powerflow.py — расчёт режима, pp_model.py — модель в pandapower,
                weather.py — погода Open-Meteo, osm.py — снимок OSM, substation_match.py — опознание ПС,
                build_real.py — сборка network_real.yaml, dispatch.py — суточный график агрегатов,
                uncertainty.py — интервалы P10–P90 прогноза погоды, dlr.py — DLR по IEEE 738
tests/          автотесты pytest
core_js/        расчётное ядро (JavaScript): engine2.js — режим сети и оптимизация, day.js — сутки вперёд
validation/     независимая проверка ядра (Node.js + Python/numpy/scipy) и сверка с pandapower
experiments/    эксперименты для научной работы (этап 4): отчёты, рисунки, проверки
web_prototype/  веб-прототип интерфейса (один HTML-файл, открывается в браузере)
docs/           аудит, план работ, журнал решений
```

## Как запустить

**Приложение (Python, шаг 5.1):** из корня репозитория

```
.venv\Scripts\streamlit run app\streamlit_app.py
```

Откроется в браузере (http://localhost:8501). Страницы: погода на сутки с P10–P90, нагрузка (модель), допустимый ток ПУЭ / DLR, режим по часам с картой сети, карта риска N-1, превентивные меры, «О модели». Архивные сутки (20.01.2024–31.12.2025) считаются без интернета; «завтра» — по текущему прогнозу Open-Meteo. Расчёт — `twin/day.py`, сверка с экспериментами A и C — `validation/check_app.py`.

**Онлайн (шаг 5.2):** https://mangystau-twin.streamlit.app — Streamlit Community Cloud, Python 3.13. Если у приложения 12 часов не было посетителей, оно засыпает: откройте адрес и нажмите кнопку пробуждения, запуск занимает около минуты. Первый расчёт суток после пробуждения медленнее, потому что кэш пуст. Проверка доступности: `python validation/check_deploy.py https://mangystau-twin.streamlit.app`.

**Веб-прототип (JS, старый):** открыть `web_prototype/index.html` в браузере.

**Версия Python: 3.13** (проверено на 3.13.17). На Python 3.15 зависимости не ставятся:
у pandas нет готовой сборки под эту версию. На Windows окружение создаётся так: `py -V:3.13 -m venv .venv`.

**Все проверки одной командой** (Windows: `py` вместо `python`), из корня репозитория:

```
python -m pip install -r requirements.txt
python -m pytest
```

Тест сверки с pandapower запускается, только если pandapower установлен; без Node.js тесты,
которым нужны результаты JS-ядра, пропускаются.

**Проверка ядра по отдельности** (нужны Node.js и Python 3 с numpy и scipy):

```
node validation/export.js
python validation/check.py
python validation/check_pv.py
python validation/compare_pandapower.py   # нужен pandapower
python validation/check_weather.py        # погода: целостность и сверка со станциями NOAA ISD (нужен интернет при первом запуске)
python validation/check_network_real.py   # сеть по открытым источникам: ядро vs pandapower → check_network_real_report.md
python validation/compare_network.py      # условная сеть vs реальная → validation/compare_network_report.md
python validation/check_load.py           # нагрузка: факты vs допущения → validation/check_load_report.md (нужен Node.js)
python validation/check_dispatch.py       # суточный график: перебор, ограничения, режим по часам → check_dispatch_report.md
python validation/check_uncertainty.py    # покрытие P10–P90 прогноза погоды на 2025 г. → check_uncertainty_report.md
python validation/fit_wind_mapping.py     # поправка ветра ERA5 к станциям → data/weather/wind_mapping.csv
python validation/check_dlr.py            # DLR: ПУЭ, сверка с JS, физика → check_dlr_report.md
python validation/dlr_2025.py             # почасовой DLR линий за 2025 г. → dlr_2025_report.md
python experiments/exp_a_ratings.py --stress 1.0 1.2 1.4 1.6   # эксперимент A → exp_a_results.json
python experiments/check_exp_a.py         # проверка эксперимента A без интерполяции (~4 мин)
python experiments/exp_a_report.py        # отчёт и рисунки эксперимента A
python experiments/check_exp_b_port.py    # эксперимент B: перенос моделей прототипа = JS
python experiments/exp_b_run.py           # эксперимент B → exp_b_results.json
python experiments/exp_b_report.py        # отчёт и рисунки эксперимента B
python -m twin.dispatch                   # графики на средние и пиковые сутки (2023 и 2026)
python validation/check_app.py           # приложение: twin/day.py = эксперименты A и C, pandapower, время → check_app_report.md
python validation/check_deploy.py <адрес> # опубликованное приложение отвечает → check_deploy_report.md (нужен интернет)
python validation/make_map.py             # проверочная карта → validation/network_map.html
python -m twin.build_real                 # пересобрать data/network_real.yaml из снимка OSM и документов
```

Результаты на 09.11.2026:
- аналитический якобиан совпадает с конечными разностями (расхождение 4e-6 при элементах до 40);
- 368 сошедшихся режимов из 400 совпадают с независимым решателем: |U| до 0,002 В, потоки до 1e-6 МВт;
- небаланс мощности < 1e-6 МВт;
- все 32 случая «предел P–V» подтверждены.

Ограничение проверки: оба решателя используют одну модель сети. Проверена правильность решения
уравнений, а не соответствие реальной энергосистеме.

## Что условно

- В условной сети (`network.yaml`) названия подстанций настоящие, но топология, длины и марки проводов, нагрузки и мощности станций — допущения.
- В сети по открытым источникам (`network_real.yaml`) трассы и длины — из OSM, но марки проводов, нагрузки и питание от 220 кВ — допущения;
  сетей Актау, Жетыбая и Жанаозена в ней нет (в OSM у этих линий нет тега напряжения). Доли источников — в разделе `summary` файла.
- Уровень нагрузки условной сети (160 МВт) и синтетической истории (макс 239 МВт) примерно в 2–3 раза ниже
  реального максимума сети МРЭК (546–608 МВт, шаг 2.3).
- История нагрузки — синтетическая (2 года по часам), поэтому точность прогноза (MAPE ≈ 2 %) показывает
  работоспособность метода, а не точность на реальных данных.
- Погода в веб-прототипе и в `core_js/day.js` — по-прежнему сценарий, а не прогноз: реальные данные
  Open-Meteo загружены (шаг 2.1), но к расчётам ещё не подключены.
- «Риск» — число отказов, после которых режим недопустим, а не вероятность аварии.

## Источники данных

- **Погода:** [Open-Meteo](https://open-meteo.com/) — архив ERA5 (Hersbach et al., 2020), прогнозы, прогнозы прошлых выпусков.
  Лицензия [CC BY 4.0](https://open-meteo.com/en/licence); бесплатный API — для некоммерческого использования.
- **Координаты точек:** [GeoNames](https://www.geonames.org/), CC BY 4.0.
- **Наблюдения станций (только для проверки):** NOAA NCEI, [Integrated Surface Database](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database).
- **Схема сети:** © участники [OpenStreetMap](https://www.openstreetmap.org/copyright), данные по лицензии
  [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Снимок `data/osm/power_*.json`
  и производные `data/network_sources/osm_*.csv`, `data/network_real.yaml`, `validation/network_map.html` распространяются
  на условиях ODbL 1.0 с указанием авторства OpenStreetMap.
- **Документы о сети:** годовые отчёты АО «МРЭК» (kase.kz, mrek.kz), отчёт ТОО «Казахстанские коммунальные системы»,
  сайт и пресс-релизы KEGOC, экологические документы (ecoportal.kz), новости — полный список со страницами
  и цитатами в `data/network_sources/documents.yaml`.

План работ — в [docs/roadmap.md](docs/roadmap.md).
