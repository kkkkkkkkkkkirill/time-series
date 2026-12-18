"""Глобальная MLP с фиксированными базисами уровня, тренда и недели."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import autograd.numpy as anp
from autograd import value_and_grad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HW4 = ROOT.parent / "hw4"
sys.path.insert(0, str(HW4))
from models import AdamW, WEEK, init_weights, make_windows

LEVEL = "level"
TREND = "trend"
SEASON = "weekly"
FLOOR = "floor_adjustment"
COMPONENTS = (LEVEL, TREND, SEASON, FLOOR)


def load_settings() -> dict:
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def training_set(values, scales, dates, origins, context, horizon):
    x, y = make_windows(values, scales, dates, origins, context, horizon)
    weekday = np.tile(dates.dayofweek.to_numpy()[origins], len(scales))
    return x, y, weekday


def coefficients(weights, x, masks=(1.0, 1.0)):
    w1, b1, w2, b2, w3, b3 = weights
    z1 = anp.dot(x, w1) + b1
    a1 = z1 * anp.exp(-anp.logaddexp(0, -z1)) * masks[0]
    z2 = anp.dot(a1, w2) + b2
    a2 = z2 * anp.exp(-anp.logaddexp(0, -z2)) * masks[1]
    return anp.dot(a2, w3) + b3


def components_in_model_units(weights, x, weekday, horizon, masks=(1.0, 1.0)):
    raw = coefficients(weights, x, masks)
    steps = np.arange(horizon)
    positions = np.linspace(-1, 1, horizon, dtype=x.dtype)
    level = anp.logaddexp(0, raw[:, :1]) + np.zeros(horizon, dtype=x.dtype)
    trend = raw[:, 1:2] * positions
    week = raw[:, 2:] - anp.mean(raw[:, 2:], axis=1, keepdims=True)
    day = (weekday[:, None] + steps) % WEEK
    seasonal = week[np.arange(len(x))[:, None], day]
    return level, trend, seasonal


def loss_on_batch(weights, x, y, weekday, masks):
    level, trend, seasonal = components_in_model_units(weights, x, weekday, y.shape[1], masks)
    return anp.mean(anp.abs(y - (level + trend + seasonal)))


loss_and_grad = value_and_grad(loss_on_batch)


@dataclass(frozen=True)
class AdditiveMLP:
    weights: tuple[np.ndarray, ...]

    def decompose(self, x, weekday, scales, horizon) -> dict[str, np.ndarray]:
        parts = components_in_model_units(self.weights, x.astype(np.float64), weekday, horizon)
        level, trend, seasonal = (part.astype(np.float64) * scales[:, None] for part in parts)
        raw = level + trend + seasonal
        floor = np.maximum(-raw, 0.0)
        return {LEVEL: level, TREND: trend, SEASON: seasonal, FLOOR: floor,
                "raw_forecast": raw, "forecast": np.maximum(0.0, raw)}


def fit_candidate(train, validation, settings, candidate):
    x, y, days = train
    x_val, y_val, val_days = validation
    rng = np.random.default_rng(settings["seed"])
    width = candidate["width"]
    # Уровень, наклон и семь оценок для дней недели.
    weights = init_weights(rng, x.shape[1], width, 2 + WEEK)
    optimizer = AdamW(weights, candidate["learning_rate"], settings["weight_decay"])
    batch = settings["batch_size"]
    keep = 1 - candidate["dropout"]
    best_score = float("inf")
    patience_score = float("inf")
    stale = 0
    rows = []
    for epoch in range(1, settings["max_epochs"] + 1):
        total_loss = 0.0
        order = rng.permutation(len(x))
        for first in range(0, len(order), batch):
            ids = order[first:first + batch]
            masks = tuple(
                (rng.random((len(ids), width), dtype=np.float32) < keep).astype(np.float32) / keep
                for _ in range(2)
            )
            loss, gradient = loss_and_grad(weights, x[ids], y[ids], days[ids], masks)
            optimizer.update(weights, gradient)
            total_loss += float(loss) * len(ids)

        parts = components_in_model_units(weights, x_val, val_days, y.shape[1])
        score = float(np.abs(y_val - np.maximum(0.0, sum(parts))).mean())
        if not np.isfinite(score):
            raise FloatingPointError("Нечисловая ошибка на validation")
        rows.append({"candidate": candidate["name"], "epoch": epoch,
                     "train_scaled_MAE": total_loss / len(x), "val_scaled_MAE": score})
        if score < best_score:
            best_score = score
            best_weights = tuple(weight.copy() for weight in weights)
        if score < patience_score - settings["min_delta"]:
            patience_score, stale = score, 0
        else:
            stale += 1
            if stale >= settings["patience"]:
                break
    return AdditiveMLP(best_weights), pd.DataFrame(rows)


def select_model(train, validation, settings):
    models = {}
    traces = []
    for candidate in settings["candidates"]:
        model, trace = fit_candidate(train, validation, settings, candidate)
        models[candidate["name"]] = model
        traces.append(trace)
    log = pd.concat(traces, ignore_index=True)
    best = log.loc[log.groupby("candidate")["val_scaled_MAE"].idxmin()]
    best = best.sort_values("val_scaled_MAE", ignore_index=True)
    return models[best.at[0, "candidate"]], log, best
