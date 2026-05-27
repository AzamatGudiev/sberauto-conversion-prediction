# Анализ сайта «СберАвтоподписка»

Учебный проект по курсу Data Science. Задача — предсказать, совершит ли пользователь целевое действие на сайте (оставит заявку, закажет звонок и т.д.) на основе данных Google Analytics.

Метрика качества: ROC-AUC

## Структура проекта

```
├── analysis.ipynb      # основной ноутбук с EDA и обучением
├── train.py            # скрипт для запуска обучения без jupyter
├── src/
│   ├── features.py     # загрузка данных и построение признаков
│   ├── model.py        # обучение и сохранение модели
│   └── api.py          # FastAPI для предсказаний
├── models/
│   ├── model.pkl
│   └── metrics.json
├── plots/              # графики EDA и модели
└── requirements.txt
```

> Файлы данных (`ga_sessions.csv`, `ga_hits.csv`) не включены — слишком большие (~5 GB).

## Данные

| Файл | Строк | Описание |
|------|-------|----------|
| `ga_sessions.csv` | ~1.86M | сессии: UTM, устройство, гео |
| `ga_hits.csv` | ~15.7M | хиты: события, страницы |

Целевые события — submit заявки, callback, открытие диалога и др. Полный список в `src/features.py`.

## Запуск

```bash
pip install -r requirements.txt

# обучение
python train.py

# ноутбук
jupyter notebook analysis.ipynb

# API
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

## API

`POST /predict` — вероятность конверсии для сессии

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "visit_number": 1,
    "utm_source": "google",
    "utm_medium": "cpc",
    "device_category": "desktop",
    "device_browser": "Chrome",
    "geo_city": "Moscow",
    "hour": 14,
    "day_of_week": 2,
    "hit_count": 8,
    "unique_pages": 5,
    "session_duration_s": 180
  }'
```

```json
{
  "probability": 0.0721,
  "prediction": 0,
  "threshold": 0.5
}
```

`GET /health` — проверка статуса

## Результаты

| Модель | ROC-AUC |
|--------|---------|
| Baseline | 0.5012 |
| LightGBM CV (3 fold) | 0.8805 ± 0.0008 |
| LightGBM hold-out | 0.8785 |
| Целевой порог | ≥ 0.65 ✅ |

## Выводы из EDA

- Конверсия ~2.4% — мало, но ожидаемо для продукта с длинным циклом принятия решения
- Глубина сессии (кол-во страниц, хитов) — сильнейший предиктор
- Повторные визиты конвертируют заметно лучше
- Пик конверсий в рабочие часы (10–18), выходные хуже
- Москва даёт бо́льшую долю конверсий, чем остальные города
- Десктоп конвертирует лучше мобайла

## Стек

Python 3.9, LightGBM, SHAP, FastAPI, pandas, scikit-learn
