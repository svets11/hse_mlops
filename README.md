# Airbnb London Price Prediction (MLOps)

Учебный MLOps-проект для предсказания стоимости аренды жилья за ночь на данных Inside Airbnb London: от исследовательских ноутбуков до воспроизводимого обучения и контейнеризованного REST API на FastAPI.

## Описание задачи

Решается задача регрессии — предсказание целевой переменной `price` (цена за ночь) по характеристикам объявления Airbnb в Лондоне.

- Фильтрация выбросов: перед обучением остаются объявления с `price <= 1000`.
- Модель: `RandomForestRegressor`, объединённая с предобработкой признаков в `sklearn.pipeline.Pipeline` через `ColumnTransformer` (импутация пропусков, масштабирование/кодирование числовых и категориальных признаков).

## Источник данных

Датасет загружается из Yandex Object Storage (S3-совместимое хранилище):

- **URI**: `s3://mlops26-course-bucket/prepared/listings.csv`
- **Endpoint**: `https://storage.yandexcloud.net`
- **Регион**: `ru-central1`

Используются **10 признаков**:

- **7 числовых**: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`
- **3 категориальных**: `neighbourhood_cleansed`, `property_type`, `room_type`

## Структура проекта

```text
airbnb-mlops/
├── 01_training.ipynb            # Базовое обучение и исследование данных
├── 02_pipeline.ipynb            # Построение sklearn Pipeline и оценка качества
├── 03_mlflow.ipynb              # Трекинг экспериментов в MLflow
├── common.py                    # Общие константы, загрузка данных и схема признаков
├── train.py                     # Скрипт обучения и сохранения артефактов модели
├── app.py                       # FastAPI-сервис для инференса
├── streamlit_app.py             # Streamlit-приложение для анализа предсказаний
├── Dockerfile.train             # Образ для обучения модели
├── Dockerfile.api               # Образ для API-сервиса
├── compose.yaml                 # Оркестрация обучения и API через Docker Compose
├── requirements.txt             # Полный список зависимостей для локальной разработки
├── requirements-train.txt       # Зависимости контейнера обучения
├── requirements-api.txt         # Зависимости контейнера API
├── requirements-test.txt        # Зависимости для запуска тестов в CI
├── .env.example                 # Шаблон переменных окружения для доступа к S3
├── .gitignore                   # Исключения для Git
├── request.json                 # Пример одиночного запроса к /predict
├── batch.json                   # Пример пакетного запроса к /predict-batch
├── sample_predictions/          # Готовые CSV-примеры предсказаний для Streamlit
├── tests/                       # Автотесты на pytest
└── .github/workflows/tests.yml  # GitHub Actions workflow для запуска тестов
```

## Настройка переменных окружения (S3)

Скопируйте шаблон `.env.example` в `.env` и заполните ключи доступа к Yandex Object Storage:

```bash
cp .env.example .env
```

Переменные в `.env`:

| Переменная | Описание | Значение по умолчанию |
| --- | --- | --- |
| `AWS_ACCESS_KEY_ID` | Идентификатор статического ключа доступа | `your_access_key_id` |
| `AWS_SECRET_ACCESS_KEY` | Секретный ключ доступа | `your_secret_access_key` |
| `AWS_DEFAULT_REGION` | Регион S3-хранилища | `ru-central1` |
| `S3_ENDPOINT_URL` | URL S3-совместимого эндпоинта | `https://storage.yandexcloud.net` |
| `S3_BUCKET` | Имя бакета | `mlops26-course-bucket` |
| `S3_KEY` | Ключ (путь) к CSV-файлу в бакете | `prepared/listings.csv` |

Файл `.env` добавлен в `.gitignore` и `.dockerignore`, чтобы секретные ключи не попадали в репозиторий и Docker-образы.

## Локальный запуск

1. Создайте и активируйте виртуальное окружение, затем установите зависимости:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

2. Запуск Jupyter Lab для работы с ноутбуками (`01_training.ipynb`, `02_pipeline.ipynb`, `03_mlflow.ipynb`):

```bash
jupyter lab
```

3. Запуск обучения и локального API-сервера из командной строки:

```bash
python train.py
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Запуск через Docker Compose

Перед запуском убедитесь, что файл `.env` создан и содержит валидные ключи доступа к S3.

Сборка образов и запуск в интерактивном режиме:

```bash
docker compose up --build
```

Запуск в фоновом режиме с ожиданием готовности сервисов:

```bash
docker compose up -d --build --wait
```

Просмотр логов контейнера обучения:

```bash
docker compose logs train
```

Остановка и удаление контейнеров:

```bash
docker compose down
```

Остановка с удалением томов (включая сохранённые артефакты модели):

```bash
docker compose down --volumes
```

## Примеры запросов к API

После запуска сервис доступен по адресу `http://localhost:8000`, интерактивная документация Swagger UI — по адресу `http://localhost:8000/docs`.

Проверка работоспособности, готовности и метаданных модели:

```bash
curl -s http://localhost:8000/health
curl -s http://localhost:8000/ready
curl -s http://localhost:8000/model
```

Одиночное предсказание (`POST /predict`) с телом запроса в командной строке:

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 4.0,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Одиночное предсказание из файла `request.json`:

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @request.json
```

Пакетное предсказание (`POST /predict-batch`) из файла `batch.json`:

```bash
curl -s -X POST http://localhost:8000/predict-batch \
  -H "Content-Type: application/json" \
  --data-binary @batch.json
```

## Трекинг экспериментов в MLflow (`03_mlflow.ipynb`)

Ноутбук `03_mlflow.ipynb` реализует локальный трекинг экспериментов в базе `sqlite:///mlflow.db`:

- логирование гиперпараметров, метрик качества и обученного `sklearn`-пайплайна;
- программное сравнение запусков через `mlflow.search_runs()`.

Опциональный запуск веб-интерфейса MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Тестирование (`tests/`)

Тесты запускаются локально без Docker и без S3-секретов:

```bash
python -m pytest -v
```

Покрываются 4 группы проверок:

- **Данные и загрузка из S3 (mock)**: фильтрация выбросов, схема признаков и чтение CSV с подменой S3-клиента;
- **Пайплайн обучения**: сборка, обучение `sklearn.pipeline.Pipeline` и корректность предсказаний;
- **Сериализация модели**: сохранение и загрузка артефакта через `pickle`, совпадение предсказаний после загрузки;
- **FastAPI-сервис**: проверка эндпоинтов `/health`, `/ready`, `/model`, `/predict` и `/predict-batch` через `TestClient`.

## CI (`.github/workflows/tests.yml`)

Настроен GitHub Actions workflow, который автоматически запускает `pytest` при каждом `push` и `pull_request` на Python 3.11 с установкой зависимостей из `requirements-test.txt`.

## Анализ предсказаний в Streamlit (`streamlit_app.py`)

Приложение `streamlit_app.py` предназначено для визуального анализа распределения предсказаний и сравнения базовой и новой выборок (сдвиг средних, квантилей и гистограмм):

```bash
streamlit run streamlit_app.py
```

Доступны готовые примеры CSV в директории `sample_predictions/`, а также загрузка собственных CSV-файлов через интерфейс.
