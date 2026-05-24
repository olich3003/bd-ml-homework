# Big Data и ML Homework

Учебный проект по нефтегазовым данным. Я собрала полный pipeline:

```text
PostgreSQL -> ETL -> MinIO -> Data Marts -> ML -> Superset
```

## Что сделано

- Поднята инфраструктура через Docker Compose: PostgreSQL, MinIO, Jupyter Notebook и Superset.
- SQL-таблицы и тестовые данные автоматически загружаются в PostgreSQL.
- Написан ETL: данные читаются из PostgreSQL, очищаются и выгружаются в MinIO в parquet.
- Собраны витрины:
  - `mart_production`
  - `mart_failures`
  - `mart_logistics`
- Обучена ML-модель для прогноза суточного дебита скважин.
- Сохранены ML-предсказания и метрики MAE/RMSE.
- В Superset собран dashboard `BD ML Analytics`.
- Скрины dashboard лежат в `screenshots/superset/`.

## Запуск

```bash
cp .env.example .env
docker compose up -d --build
```

Полный pipeline:

```bash
docker compose exec jupyter python src/run_pipeline.py
```

Создать или обновить графики в Superset:

```bash
docker compose exec superset python /app/pythonpath/setup_assets.py
```

## Доступы

- Superset: `http://localhost:8088`, логин `admin`, пароль `admin`
- Jupyter: `http://localhost:8888`, token `bd-ml`
- MinIO: `http://localhost:9001`, логин `minioadmin`, пароль `minioadmin`
- PostgreSQL: `localhost:5432`, база `bd_ml`, пользователь `bd_ml_user`, пароль `bd_ml_password`

## Результат

Таблицы в PostgreSQL:

- `mart_production` - добыча, давление, температура и простой по скважинам.
- `mart_failures` - сенсоры насосов, аномалии и риск отказов.
- `mart_logistics` - доставки, задержки, стоимость и загрузка транспорта.
- `ml_debit_predictions` - факт и прогноз дебита.
- `ml_model_metrics` - качество моделей.

В MinIO данные лежат в bucket `bd-ml-data`:

- `bronze/` - исходные таблицы после выгрузки;
- `marts/` - аналитические витрины;
- `ml/` - ML-предсказания и метрики.

Модель сохранена в `models/debit_model.joblib`.

## Графики в Superset

Dashboard содержит 10 графиков:

- добыча по времени;
- топ скважин по добыче;
- давление vs дебит;
- факт vs прогноз дебита;
- качество моделей по MAE/RMSE;
- аномалии насосов по времени;
- вибрация перед отказами;
- задержки по погоде;
- стоимость доставки vs расстояние;
- KPI по водителям.

## Выводы

- Общая добыча по дням стабильная.
- Больше всего добычи дают `Well-101`, `Well-305` и `Well-102`.
- Между давлением и дебитом видна положительная связь.
- Самый проблемный насос в тестовых данных - `pump_id = 5`: у него серия аномалий и рост вибрации.
- Плохая погода увеличивает задержки доставок, особенно видно на графиках снег и дождь.
- `random_forest` показал лучшие MAE/RMSE, но данных мало для нормальной интерпретации.

## Проверка

```bash
docker compose ps
docker compose exec jupyter python src/run_pipeline.py
docker compose exec superset python /app/pythonpath/setup_assets.py
docker compose exec postgres psql -U bd_ml_user -d bd_ml -c "\dt"
```
