# ДЗ № 4. Вероятностный прогноз спроса

Глобальная квантильная MLP и вероятностный Seasonal Naive прогнозируют P10, P50 и P90 на 14 календарных дней для 2 539 товаров из Online Retail. [Открыть выполненный ноутбук](hw4_probabilistic_demand.ipynb).

Из транзакций построена календарная панель на 373 дня. Эпоху и конфигурацию MLP выбрали по нормированной pinball loss на validation. Состав товаров, группы активности, масштаб и поправки Seasonal Naive рассчитаны по train. Итог оценён на четырёх срезах test с 14 октября по 8 декабря 2011 года, по 142 184 пары «товар, день» на модель.

| Группа по train | SKU | MAE Seasonal Naive | MAE MLP | Coverage Seasonal Naive | Coverage MLP |
|---|---:|---:|---:|---:|---:|
| Все товары | 2 539 | 9,65 | 7,08 | 74,85% | 85,38% |
| Разреженный спрос | 700 | 4,67 | 3,35 | 74,36% | 85,77% |
| Умеренный спрос | 868 | 7,27 | 5,36 | 71,39% | 85,45% |
| Регулярный спрос | 971 | 15,37 | 11,31 | 78,30% | 85,04% |

MLP снизила общий MAE на **26,6%**. Pinball loss улучшилась на каждом из трёх квантилей во всех группах. Средний интервал MLP шире (15,48 против 10,37 шт.), а покрытие выше номинальных 80%. Для разреженных товаров интервал MLP покрывает 85,8% всех дней и только 49,1% дней с положительными продажами. Для всплесков выше train P95 верхняя граница MLP часто оказывается слишком низкой.

- [Общие и групповые метрики](results/metrics.csv)
- [Все тестовые прогнозы с фактом и квантилями](results/test_forecasts.csv.gz)
- [Ошибки на нулях, положительных днях и всплесках](results/diagnostics.csv)
- [Графики прогнозов для трёх групп](results/test_forecasts.png)

## Запуск

Из корня репозитория с Python 3.12:

```bash
python3.12 -m venv hw4/.venv
source hw4/.venv/bin/activate
python -m pip install -r hw4/requirements.txt
cd hw4
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 hw4_probabilistic_demand.ipynb
```

Ноутбук обучает сеть на CPU и повторно записывает результаты. По умолчанию он читает [снимок дневных агрегатов](input/online_retail_daily.csv.gz). Установите `REBUILD_FROM_UCI=True`, чтобы скачать исходный Excel и повторить подготовку. Гиперпараметры собраны в [config.json](config.json).

Данные агрегированы из [Chen, D. (2015). Online Retail. UCI Machine Learning Repository](https://doi.org/10.24432/C5BW33) под CC BY 4.0.
