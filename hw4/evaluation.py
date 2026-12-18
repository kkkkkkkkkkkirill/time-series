"""Формирование rolling-origin прогнозов, метрик и диагностики."""

import numpy as np
import pandas as pd

from models import (
    QUANTILES,
    QuantileMLP,
    make_features,
    predict_neural,
    predict_seasonal_naive,
)
from panel import GROUPS

BASELINE = "Seasonal Naive"
NEURAL = "Global MLP"
QUANTILE_COLUMNS = ["p10", "p50", "p90"]


def rolling_predict(
    panel: pd.DataFrame,
    cohort: pd.DataFrame,
    origins: np.ndarray,
    model: QuantileMLP,
    offsets: np.ndarray,
    context: int,
    horizon: int,
    batch_size: int,
) -> pd.DataFrame:
    """На каждом срезе обе модели видят одну и ту же доступную историю."""
    values = panel.loc[cohort.index].to_numpy(dtype=np.float32)
    scales = cohort["scale"].to_numpy(dtype=np.float32)
    dates = panel.columns
    forecasts = []
    for origin in origins:
        history = values[:, :origin]
        future = dates[origin:origin + horizon]
        inputs = make_features(history, scales, dates, np.array([origin]), context)
        predicted = {
            BASELINE: predict_seasonal_naive(history, future, offsets),
            NEURAL: predict_neural(model, inputs, scales, batch_size),
        }
        actual = values[:, origin:origin + horizon].ravel()
        for name, quantiles in predicted.items():
            # Метрики и CSV используют одинаковую точность на границах интервала.
            quantiles = np.round(quantiles.astype(np.float64), decimals=8)
            assert quantiles.shape == (len(cohort), horizon, len(QUANTILES))
            assert np.isfinite(quantiles).all() and (quantiles >= 0).all()
            assert (quantiles[..., :-1] <= quantiles[..., 1:]).all()
            forecast = pd.DataFrame(quantiles.reshape(-1, len(QUANTILES)), columns=QUANTILE_COLUMNS)
            forecast.insert(0, "stock_code", np.repeat(cohort.index.to_numpy(), horizon))
            forecast.insert(1, "group", np.repeat(cohort["group"].to_numpy(), horizon))
            forecast.insert(2, "as_of", dates[origin - 1])
            forecast.insert(3, "date", np.tile(future.to_numpy(), len(cohort)))
            forecast.insert(4, "lead", np.tile(np.arange(1, horizon + 1), len(cohort)))
            forecast.insert(5, "model", name)
            forecast.insert(6, "actual", actual.astype(np.int64))
            forecasts.append(forecast)
    return pd.concat(forecasts, ignore_index=True)


def error_columns(forecasts: pd.DataFrame) -> pd.DataFrame:
    actual = forecasts["actual"].to_numpy(dtype=float)
    scores = forecasts[["stock_code", "model", "group"]].copy()
    errors = actual[:, None] - forecasts[QUANTILE_COLUMNS].to_numpy(dtype=float)
    for i, q in enumerate(QUANTILES):
        scores[f"pinball_{QUANTILE_COLUMNS[i]}"] = np.maximum(q * errors[:, i], (q - 1) * errors[:, i])
    scores["MAE"] = np.abs(errors[:, 1])
    scores["coverage"] = (errors[:, 0] >= 0) & (errors[:, 2] <= 0)
    scores["width"] = forecasts["p90"] - forecasts["p10"]
    scores["above_p90"] = errors[:, 2] > 0
    return scores


def compare_metrics(forecasts: pd.DataFrame) -> pd.DataFrame:
    scores = error_columns(forecasts)
    rows = []
    columns = ["MAE", "pinball_p10", "pinball_p50", "pinball_p90", "coverage", "width"]
    for group in ("Все товары", *GROUPS):
        cohort = scores if group == "Все товары" else scores.loc[scores["group"] == group]
        for model, sample in cohort.groupby("model"):
            rows.append({"group": group, "model": model, "products": sample["stock_code"].nunique(),
                         "n": len(sample), **sample[columns].mean().to_dict()})
    return pd.DataFrame(rows)


def diagnose(forecasts: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Ошибки на нулях, положительных днях и всплесках относительно train P95."""
    threshold = train.where(train > 0).quantile(0.95, axis=1)
    scores = error_columns(forecasts)
    rows = []
    for name, mask in {
        "Нулевые дни": forecasts["actual"].eq(0),
        "Положительные дни": forecasts["actual"].gt(0),
        "Выше train P95 положительных дней": forecasts["actual"].gt(forecasts["stock_code"].map(threshold)),
    }.items():
        sample = scores.loc[mask].groupby(["group", "model"]).agg(
            n=("MAE", "size"), MAE=("MAE", "mean"), coverage=("coverage", "mean"),
            above_p90=("above_p90", "mean")
        ).reset_index()
        sample.insert(0, "sample", name)
        rows.append(sample)
    return pd.concat(rows, ignore_index=True)
