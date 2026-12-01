
# Прогнозирование спроса на такси в Чикаго

Проект выполнен в рамках дисциплины «Прогнозно-аналитические системы». Система оценивает почасовой спрос на такси по районам Чикаго, используя исторические данные о поездках и метеорологические наблюдения.

## Предметная область

**Предметная область:** городской трафик и такси.

**Прогнозируемый показатель:** количество поездок такси по районам Чикаго с почасовой агрегацией.

**Пользователь системы:** аналитик транспортной компании или городской администрации. Прогноз может использоваться при планировании распределения автомобилей с учётом времени и района.

## Архитектура

Система построена как последовательность отдельных модулей. Скрипты отвечают за сбор данных, подготовку признаков, обучение моделей и интерпретацию результатов. SQLite используется для хранения основных таблиц, а файлы в `data/processed/` — для сохранения результатов отдельных этапов.

### Схема архитектуры

```mermaid
flowchart TD
    subgraph Sources["Источники и настройки"]
        TAXI["Chicago Taxi Trips 2024<br/>CSV"]
        NOAA["NOAA Climate Data Online API<br/>JSON"]
        CONFIG["config.yaml<br/>токен и параметры"]
    end

    COLLECT["src/data_collection.py<br/>Загрузка данных и журнал ETL"]

    subgraph Storage["Хранилище"]
        DB[("SQLite<br/>data/taxi_chicago.db")]
        TRIPS[("taxi_trips")]
        WEATHER[("weather_data")]
        FEATURES[("features")]
        ETL[("etl_log")]
        DB --- TRIPS
        DB --- WEATHER
        DB --- FEATURES
        DB --- ETL
    end

    FE["src/feature_engineering.py<br/>Формирование признаков"]
    FS["src/feature_selection.py<br/>Отбор признаков"]
    MODELS["src/models.py<br/>Обучение и сравнение моделей"]
    INTERP["src/interpretability.py<br/>SHAP и PDP"]
    ARTIFACTS[("data/processed/<br/>CSV, JSON, графики")]
    DASH["src/dashboard.py<br/>Streamlit"]
    USER["Пользователь"]

    TAXI --> COLLECT
    NOAA --> COLLECT
    CONFIG -.-> COLLECT
    COLLECT --> DB

    TRIPS --> FE
    WEATHER --> FE
    FE --> FEATURES

    FEATURES --> FS
    FS --> MODELS
    FS --> ARTIFACTS
    MODELS --> ARTIFACTS
    MODELS --> INTERP
    INTERP --> ARTIFACTS

    DB --> DASH
    ARTIFACTS --> DASH
    DASH --> USER
```

### Как проходят данные по системе

1. `data_collection.py` загружает поездки из CSV и метеорологические наблюдения через NOAA API. Данные записываются в таблицы `taxi_trips` и `weather_data`. Информация о запусках сохраняется в `etl_log`.
2. `feature_engineering.py` объединяет данные по времени, формирует лаговые, оконные и календарные признаки, кодирует районы и сохраняет результат в таблицу `features`.
3. `feature_selection.py` оценивает важность признаков двумя способами: CatBoost Gain и Permutation Importance. Также сравнивается качество моделей до и после отбора признаков.
4. `models.py` обучает и сравнивает три модели. Результаты экспериментов сохраняются в `model_results.csv`.
5. `interpretability.py` рассчитывает SHAP-значения, строит PDP-графики и сравнивает важность признаков по месяцам.
6. `dashboard.py` использует данные из базы и сохранённые артефакты для отображения результатов в интерфейсе Streamlit.

Повторный запуск этапов предусмотрен логикой загрузки и сохранения результатов. Для таблиц базы используются ограничения `UNIQUE`, а при записи применяется `INSERT OR REPLACE`.

## Технологический стек

| Назначение | Инструменты |
|---|---|
| Язык программирования | Python 3.10+ |
| Хранение данных | SQLite |
| Промежуточные данные и результаты | CSV, JSON |
| Получение данных из API | `requests` |
| Чтение и обработка таблиц | `pandas` |
| Основная модель машинного обучения | `catboost` 1.2+ |
| Модель временных рядов | `prophet` 1.1+ |
| Метрики и инструменты анализа моделей | `scikit-learn` |
| Интерпретация прогнозов | `shap` 0.44+ |
| Дашборд | `streamlit` 1.30+ |
| Интерактивные графики | `plotly` |
| Дополнительные графики | `matplotlib` |
| Чтение конфигурации | `pyyaml` |

## Источники данных

### Chicago Taxi Trips 2024

Структурированный источник с информацией о поездках такси. Используются временные характеристики поездки, район подачи и координаты. Данные загружаются из CSV.

### NOAA Climate Data Online API

Источник метеорологических наблюдений. В проекте используются данные метеостанции Chicago O'Hare (`GHCND:USW00094846`): осадки (`PRCP`), средняя температура (`TAVG`) и скорость ветра (`AWND`). Ответ API обрабатывается в формате JSON. Для доступа необходим бесплатный токен NOAA: [получить токен](https://www.ncdc.noaa.gov/cdo-web/token).

## Установка и настройка

### Требования

- Python 3.10 или выше;
- Git;
- доступ к интернету для обращения к NOAA API и установки зависимостей;
- токен NOAA API.

### Клонирование репозитория

```bash
git clone <url-репозитория>
cd taxi-demand-chicago
```

### Создание виртуального окружения

```bash
python -m venv venv
```

Активация в Windows:

```powershell
venv\Scripts\activate
```

Активация в Linux или macOS:

```bash
source venv/bin/activate
```

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Настройка конфигурации

Откройте `config.yaml` и задайте параметры:

- `noaa_token` — токен для обращения к NOAA API;
- `database.path` — путь к файлу SQLite. По умолчанию используется `data/taxi_chicago.db`;
- параметры моделей — при необходимости их можно изменить в соответствующих настройках.

Не публикуйте файл конфигурации с действующим токеном в открытом репозитории. Если токен хранится непосредственно в `config.yaml`, добавьте этот файл в `.gitignore` и предоставьте пример конфигурации без секретных значений.

## Запуск

Команды выполняются из корневой директории проекта. Для полного запуска пайплайна выполните их последовательно.

```bash
# 1. Сбор данных из CSV и NOAA API
python src/data_collection.py

# 2. Формирование признаков
python src/feature_engineering.py

# 3. Отбор признаков и сравнение результатов
python src/feature_selection.py

# 4. Обучение и сравнение моделей
python src/models.py

# 5. Интерпретация результатов моделей
python src/interpretability.py

# 6. Запуск дашборда
streamlit run src/dashboard.py
```

После запуска Streamlit выведет адрес локального веб-интерфейса в терминале.

## Повторный запуск и обновление данных

Загрузка данных поддерживает инкрементальный режим. При повторном запуске `data_collection.py` система ориентируется на последнюю сохранённую дату в журнале `etl_log` и загружает новые записи.

Остальные этапы можно запускать повторно после обновления данных. Они пересчитывают признаки, результаты отбора, модели и файлы интерпретации.

## Полная очистка данных

Если требуется выполнить расчёт с нуля, удалите базу данных и содержимое каталога `data/processed/`.

Linux или macOS:

```bash
rm -f data/taxi_chicago.db
rm -f data/processed/*
```

Windows PowerShell:

```powershell
Remove-Item data/taxi_chicago.db -ErrorAction SilentlyContinue
Remove-Item data/processed/* -Recurse -Force -ErrorAction SilentlyContinue
```

После очистки запустите пайплайн заново, начиная со сбора данных.

## Структура проекта

```text
taxi-demand-chicago/
├── config.yaml
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                       # Исходные CSV-файлы
│   └── processed/                 # Результаты обработки и анализа
│       ├── feature_importance.csv
│       ├── feature_selection_results.json
│       ├── model_results.csv
│       ├── shap_values.csv
│       ├── pdp_plots.png
│       └── feature_importance_comparison.csv
├── logs/                          # Журналы выполнения
└── src/
    ├── database.py                # Работа со слоем хранения SQLite
    ├── data_collection.py         # Загрузка данных из CSV и NOAA API
    ├── feature_engineering.py     # Формирование витрины признаков
    ├── feature_selection.py       # Отбор признаков
    ├── models.py                  # Обучение и сравнение моделей
    ├── interpretability.py        # SHAP, PDP и сравнение периодов
    ├── dashboard.py               # Дашборд Streamlit
    ├── check_db.py                # Проверка базы данных
    ├── check_shap.py              # Проверка файла SHAP
    └── check_shap_dates.py        # Анализ диапазона дат в SHAP
```
