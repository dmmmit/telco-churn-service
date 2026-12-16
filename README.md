# Прогноз оттока клиентов оператора связи

Сервис оценивает риск ухода клиента по восьми признакам. По этой оценке менеджер решает, с кем связаться в первую очередь.

## Запуск на компьютере

Нужен Python 3.12. Выполняйте команды из корня проекта.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

В Windows вместо `source` используйте `.venv\Scripts\Activate.ps1`. При запущенном сервисе откройте [страницу запросов](http://127.0.0.1:8000/docs) или выполните в отдельном терминале `python smoke.py`. Эта проверка сверяет пять оценок и код ошибки 422. По умолчанию загружается версия 1.1.0.

## Как повторить обучение

```sh
python train.py --out artifacts_reproduced
```

Исходный снимок находится в `data/Telco-Customer-Churn.csv`. В обеих версиях модель и обработка признаков одинаковы. Меняется только порог решения. В 1.0.0 порог равен 0,50. В 1.1.0 порог подобран на проверочной выборке. `meta.json` хранит признаки, контрольную сумму данных, размеры частей и метрики. `etalon.json` содержит контрольные запросы. Полный эксперимент в `artifacts/experiment.json`, перебор порогов в `artifacts/thresholds.csv`.

## Запуск контейнера и откат

```sh
docker build --build-arg MODEL_VERSION=1.1.0 -t churn-service:1.1.0 .
docker build --build-arg MODEL_VERSION=1.0.0 -t churn-service:1.0.0 .
docker run -d --rm --name churn-service -p 127.0.0.1:8000:8000 churn-service:1.1.0
python smoke.py --version 1.1.0
docker stop churn-service
docker run -d --rm --name churn-service -p 127.0.0.1:8000:8000 churn-service:1.0.0
python smoke.py --version 1.0.0
docker stop churn-service
```

Перед проверкой дождитесь, пока `docker ps` покажет healthy. Первый запрос в обоих наборах тестовых примеров совпадает. По нему видна смена класса при откате.

## Контракт

- `GET /health` сообщает версию модели и готовность сервиса.
- `GET /model-info` отдаёт метаданные.
- `POST /predict` принимает восемь полей и отдаёт `probability`, `prediction` и `model_version`. Для `TotalCharges` допускается null. При ошибке ввода сервис возвращает 422, при недоступности модели 503.
- `GET /docs` показывает поля и допустимые значения.

В таблице IBM собраны данные о 7 043 клиентах вымышленного оператора. Дат в таблице нет, поэтому мы разделили клиентов случайным образом и сохранили долю ушедших в каждой части. При пороге 0,42 модель нашла 63,4 % ушедших клиентов в тестовой выборке. Из тех, кого она отнесла к группе риска, ушли 56,6 %. Как изменится качество прогноза со временем, по этим данным проверить нельзя.

[Источник IBM и лицензия проекта](https://github.com/IBM/telco-customer-churn-on-icp4d).
