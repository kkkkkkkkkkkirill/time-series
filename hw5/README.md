# ДЗ № 5. Интерпретация нейросетевого прогноза

[Выполненный ноутбук](hw5_forecast_interpretation.ipynb) продолжает [ДЗ № 4](../hw4/). Глобальная MLP выдаёт прогноз на 14 календарных дней для 2 539 товаров. Прогноз складывается из уровня, линейного тренда, недельного вклада и поправки до нуля. Эпоха и ширина сети выбраны по validation. На test используются прежние четыре среза и P50 того же Seasonal Naive.

| Метрика на test | Seasonal Naive P50 | Additive MLP |
|---|---:|---:|
| MAE, шт. | 9,65 | 6,98 |
| Сезонная MASE | 3,02 | 2,12 |
| Медианная MASE по SKU | 1,17 | 0,80 |

Проверены все 142 184 пары «товар, день». Нейросеть выигрывает у baseline по MASE для 85,4% товаров. Ошибка выше на разреженных рядах в относительной шкале. Декомпозиция точно восстанавливает прогноз, но не объясняет причины спроса. На разобранных всплеске и повышении уровня модель сохранила низкий прогноз.

- [Вклады и факт для всех тестовых точек](results/test_components.csv.gz)
- [Метрики по группам](results/metrics.csv), [по товарам](results/metrics_by_sku.csv) и [по шагам](results/metrics_by_lead.csv)
- [Распределение ошибки между товарами](results/sku_error_distribution.png) и [ошибка по горизонту](results/error_by_lead.png)
- [Два окна разреженного товара](results/case_16015.png), [всплеск](results/case_79190A.png) и [сдвиг уровня](results/case_22283.png)

## Воспроизведение

Из корня репозитория с Python 3.12:

```bash
python3.12 -m venv hw5/.venv
source hw5/.venv/bin/activate
python -m pip install -r hw5/requirements.txt
cd hw5
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 hw5_forecast_interpretation.ipynb
```

Ноутбук читает панель из `hw4/input` и сверяет baseline с выгрузкой ДЗ № 4. Он повторно обучает модель на CPU. [Конфиг](config.json) задаёт параметры новой модели, а горизонт и временное разбиение берутся из конфига ДЗ № 4.
