"""Базовые прогнозы всех узлов моделями ДЗ № 2 и их согласование в скользящем бэктесте.

Модели (Naive, ETS с затуханием, градиентный бустинг) и недельная постановка
(тестовый хвост 17 недель, горизонты 1, 4, 8) импортируются из `hw2/forecasting.py`.
Для MinT/WLS дополнительно нужны одношаговые остатки на обучающем окне; они
считаются той же моделью с теми же настройками, только по прошлым данным.
"""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from hierarchy import Hierarchy
from reconciliation import METHODS, Reconciler

HW2 = Path(__file__).resolve().parents[1] / "hw2"
if str(HW2) not in sys.path:
    sys.path.insert(0, str(HW2))
import forecasting as hw2  # noqa: E402  модели и постановка ДЗ № 2

FREQ = "W"
SPEC = hw2.EXPERIMENTS[FREQ]          # горизонты (1, 4, 8), тест 17 недель
MODELS = hw2.MODELS                    # {"Naive", "ETS", "Gradient Boosting"}
MAX_H = max(SPEC.horizons)


# --------------------------------------------------------------------------------------
# Одношаговые остатки на обучающем окне (для оценки W)
# --------------------------------------------------------------------------------------
def _usable(history: pd.Series, start: int) -> np.ndarray:
    """Позиции, где факт наблюдался (закрытые недели не оцениваются)."""
    observed = history.notna().to_numpy()
    mask = np.zeros(len(history), dtype=bool)
    mask[start:] = observed[start:]
    return mask


def residuals(model: str, history: pd.Series) -> pd.Series:
    """Ошибки «факт − одношаговый прогноз» внутри обучающего окна."""
    values = hw2.train_values(history, SPEC.naive_lag)
    observed = history.to_numpy(dtype=float)
    if model == "Naive":
        fitted = np.r_[np.nan, values[:-1]]
        mask = _usable(history, 1)
    elif model == "ETS":
        scale = max(1.0, float(values.mean()))
        fit = ExponentialSmoothing(values / scale, trend="add", damped_trend=True,
                                   initialization_method="estimated").fit(damping_trend=0.90)
        fitted = np.asarray(fit.fittedvalues) * scale
        mask = _usable(history, 0)
    elif model == "Gradient Boosting":
        warmup = max(max(SPEC.lags), SPEC.window)
        mask = _usable(history, warmup)
        positions = np.flatnonzero(mask)
        x = [hw2.features(values, i, history.index[i], SPEC) for i in positions]
        reg = GradientBoostingRegressor(loss="huber", n_estimators=80, learning_rate=0.05, max_depth=2,
                                        min_samples_leaf=4, random_state=42).fit(x, observed[positions])
        fitted = np.full(len(values), np.nan)
        fitted[positions] = reg.predict(x)
    else:
        raise ValueError(model)
    resid = np.where(mask, observed - fitted, np.nan)
    return pd.Series(resid, index=history.index)


# --------------------------------------------------------------------------------------
# Бэктест
# --------------------------------------------------------------------------------------
def origins(table: pd.DataFrame) -> range:
    """Точки выпуска прогноза: как в ДЗ № 2, по одной на каждую неделю тестового хвоста."""
    cut = hw2.initial_size(table.iloc[:, 0], SPEC)
    return range(cut, len(table))


def common_targets(table: pd.DataFrame) -> pd.DatetimeIndex:
    """Целевые недели, на которых оцениваются все горизонты (одинаковые для всех методов)."""
    cut = hw2.initial_size(table.iloc[:, 0], SPEC)
    return table.index[cut + MAX_H - 1:][table.iloc[cut + MAX_H - 1:, 0].notna()]


def base_forecast(model: str, history: pd.Series, future: pd.DatetimeIndex) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.maximum(0.0, MODELS[model](history, future, SPEC))


def run_backtest(hierarchy: Hierarchy, table: pd.DataFrame, models=None, methods=METHODS):
    """Для каждой точки выпуска: базовые прогнозы всех узлов → согласование всеми методами.

    Возвращает (forecasts, diagnostics):
      forecasts — длинная таблица model, method, as_of, node, step, target_period, actual, forecast
                  (method == "Base" — несогласованные прогнозы);
      diagnostics — параметры согласования на каждом срезе (λ, число обнулённых листьев, S G S = S).
    """
    models = list(models or MODELS)
    nodes = hierarchy.all_nodes
    S = hierarchy.S
    parts, diag = [], []
    for stop in origins(table):
        history = table.iloc[:stop]
        future = table.index[stop:stop + MAX_H]
        actual = table.iloc[stop:stop + MAX_H][nodes].to_numpy().T          # n × h
        as_of = history.index[-1]
        hist_values = history[nodes].to_numpy()
        for model in models:
            base = np.vstack([base_forecast(model, history[node], future) for node in nodes])
            resid = pd.DataFrame({node: residuals(model, history[node]) for node in nodes}).dropna()
            results = {"Base": base}
            for method in methods:
                rec = Reconciler(S, method).fit(residuals=resid.to_numpy(), history=hist_values)
                results[method] = rec.transform(base)
                diag.append({"model": model, "as_of": as_of, "method": method,
                             "residual_rows": len(resid), "shrinkage_lambda": rec.shrinkage,
                             "clipped_leaves": rec.clipped,
                             "unbiased_SGS_eq_S": rec.is_unbiased()})
            for method, values in results.items():
                parts.append(pd.DataFrame({
                    "model": model,
                    "method": method,
                    "as_of": as_of,
                    "node": np.repeat(nodes, len(future)),
                    "step": np.tile(np.arange(1, len(future) + 1), len(nodes)),
                    "target_period": np.tile(future, len(nodes)),
                    "actual": actual.ravel(),
                    "forecast": values.ravel(),
                }))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(diag)


# --------------------------------------------------------------------------------------
# Оценка
# --------------------------------------------------------------------------------------
def mase_scales(table: pd.DataFrame) -> pd.Series:
    """Масштаб MASE каждого узла по первому обучающему окну (как в ДЗ № 2)."""
    cut = hw2.initial_size(table.iloc[:, 0], SPEC)
    return pd.Series({node: hw2.mase_scale(table[node].iloc[:cut], SPEC.naive_lag) for node in table})


def score_points(forecasts: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Ошибки ровно на шаге h ∈ {1, 4, 8} на общих целевых неделях."""
    targets = common_targets(table)
    points = forecasts.loc[forecasts["step"].isin(SPEC.horizons) & forecasts["target_period"].isin(targets)]
    points = points.rename(columns={"step": "horizon"}).assign(
        error=lambda t: t["forecast"] - t["actual"],
        abs_error=lambda t: t["error"].abs(),
    )
    counts = points.groupby(["model", "method", "node", "horizon"]).size()
    if counts.nunique() != 1 or counts.iloc[0] != len(targets):
        raise ValueError("Методы оценены на разных наборах целевых недель")
    return points.reset_index(drop=True)


def metrics_by_node(points: pd.DataFrame, hierarchy: Hierarchy, scales: pd.Series) -> pd.DataFrame:
    out = (points.groupby(["model", "method", "node", "horizon"], sort=False)
           .agg(n=("error", "size"), MAE=("abs_error", "mean"),
                MSE=("error", lambda e: float(np.mean(e**2))), bias=("error", "mean"))
           .reset_index())
    out["RMSE"] = np.sqrt(out.pop("MSE"))
    out["MASE"] = out["MAE"] / out["node"].map(scales)
    out["level"] = out["node"].map(hierarchy.levels)
    return out


def metrics_by_level(node_metrics: pd.DataFrame, hierarchy: Hierarchy, by_horizon: bool = False) -> pd.DataFrame:
    """Средние по узлам уровня MAE и MASE (все горизонты или по каждому h) + строка «Все узлы»."""
    keys = ["model", "method"] + (["horizon"] if by_horizon else [])
    level = (node_metrics.groupby(keys + ["level"])[["MAE", "RMSE", "MASE"]].mean().reset_index())
    level["level_name"] = level["level"].map(hierarchy.level_names)
    overall = node_metrics.groupby(keys)[["MAE", "RMSE", "MASE"]].mean().reset_index()
    overall["level"], overall["level_name"] = 3, "Все узлы"
    return pd.concat([level, overall], ignore_index=True)


def metrics_all_steps(forecasts: pd.DataFrame, hierarchy: Hierarchy, scales: pd.Series) -> pd.DataFrame:
    """Проверка устойчивости: MASE по всем парам (срез, шаг 1..8) с известным фактом.

    Набор пар одинаков для всех моделей и методов (≈ 108 прогнозов на узел вместо 30).
    """
    scored = forecasts.dropna(subset=["actual"]).assign(abs_error=lambda t: (t["forecast"] - t["actual"]).abs())
    counts = scored.groupby(["model", "method", "node"]).size()
    if counts.nunique() != 1:
        raise ValueError("Разное число прогнозов у методов")
    node = scored.groupby(["model", "method", "node"])["abs_error"].mean().rename("MAE").reset_index()
    node["MASE"] = node["MAE"] / node["node"].map(scales)
    node["level_name"] = node["node"].map(hierarchy.levels).map(hierarchy.level_names)
    level = node.groupby(["model", "method", "level_name"])["MASE"].mean().reset_index()
    overall = node.groupby(["model", "method"])["MASE"].mean().reset_index().assign(level_name="Все узлы")
    return pd.concat([level, overall], ignore_index=True), int(counts.iloc[0])
