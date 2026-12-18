"""Probabilistic seasonal-naive и глобальная MLP с квантильной головой."""

from dataclasses import dataclass

import autograd.numpy as anp
from autograd import value_and_grad
import numpy as np
import pandas as pd

QUANTILES = (0.1, 0.5, 0.9)
WEEK = 7


def fit_seasonal_naive(train: np.ndarray, dates: pd.DatetimeIndex, horizon: int) -> np.ndarray:
    """Квантили ошибки по SKU, дню недели и блоку горизонта из train."""
    offsets = []
    for lag in range(WEEK, horizon + WEEK, WEEK):
        errors = train[:, lag:] - train[:, :-lag]
        weekdays = dates.dayofweek.to_numpy()[lag:]
        offsets.append(np.stack(
            [np.quantile(errors[:, weekdays == day], QUANTILES, axis=1).T for day in range(WEEK)],
            axis=1,
        ))
    return np.stack(offsets, axis=1)


def predict_seasonal_naive(
    history: np.ndarray, future: pd.DatetimeIndex, offsets: np.ndarray
) -> np.ndarray:
    """Повторяет последнюю неделю и прибавляет train-квантили ошибок."""
    step = np.arange(len(future))
    point = history[:, -WEEK:][:, step % WEEK]
    return np.maximum(0, point[:, :, None] + offsets[:, step // WEEK, future.dayofweek, :])


def make_features(
    values: np.ndarray,
    scales: np.ndarray,
    dates: pd.DatetimeIndex,
    origins: np.ndarray,
    context: int,
) -> np.ndarray:
    """Входы в порядке SKU, затем в порядке первых дней горизонта."""
    lag_indices = origins[:, None] + np.arange(-context, 0)
    if lag_indices.min() < 0 or lag_indices.max() >= values.shape[1]:
        raise ValueError("Неполное окно истории")
    past = values[:, lag_indices] / scales[:, None, None]
    weekday = np.eye(WEEK, dtype=np.float32)[dates.dayofweek.to_numpy()[origins]]
    weekday = np.broadcast_to(weekday, (*past.shape[:2], WEEK))
    scale_feature = np.broadcast_to(np.log1p(scales)[:, None, None], (*past.shape[:2], 1))
    recent_mean = past[:, :, -WEEK:].mean(axis=2, keepdims=True)
    recent_share = (past[:, :, -28:] > 0).mean(axis=2, dtype=np.float32, keepdims=True)
    features = np.concatenate(
        [np.log1p(past), weekday, scale_feature, np.log1p(recent_mean), recent_share], axis=-1
    )
    return features.reshape(-1, features.shape[-1])


def make_windows(
    values: np.ndarray,
    scales: np.ndarray,
    dates: pd.DatetimeIndex,
    origins: np.ndarray,
    context: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    target_indices = origins[:, None] + np.arange(horizon)
    if target_indices.max() >= values.shape[1]:
        raise ValueError("Неполный таргет")
    target = values[:, target_indices] / scales[:, None, None]
    return make_features(values, scales, dates, origins, context), target.reshape(-1, horizon)


def quantile_forward(
    weights: tuple[np.ndarray, ...],
    x: np.ndarray,
    masks: tuple[np.ndarray | float, np.ndarray | float] = (1.0, 1.0),
) -> np.ndarray:
    """Два слоя SiLU и голова с упорядоченными квантилями."""
    w1, b1, w2, b2, w3, b3 = weights
    z1 = anp.dot(x, w1) + b1
    a1 = z1 * anp.exp(-anp.logaddexp(0, -z1)) * masks[0]
    z2 = anp.dot(a1, w2) + b2
    a2 = z2 * anp.exp(-anp.logaddexp(0, -z2)) * masks[1]
    raw = anp.reshape(anp.dot(a2, w3) + b3, (len(x), -1, len(QUANTILES)))
    median = raw[..., 1]
    lower = median - anp.logaddexp(0, raw[..., 0])
    upper = median + anp.logaddexp(0, raw[..., 2])
    return anp.stack((lower, median, upper), axis=-1)


@dataclass(frozen=True)
class QuantileMLP:
    """Один набор параметров для всех товаров и 14 шагов."""

    weights: tuple[np.ndarray, ...]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, quantile_forward(self.weights, x))


def init_weights(rng: np.random.Generator, inputs: int, width: int, outputs: int) -> tuple[np.ndarray, ...]:
    weights = []
    for fan_in, fan_out in ((inputs, width), (width, width), (width, outputs)):
        bound = np.sqrt(6 / (fan_in + fan_out))
        weights.extend((rng.uniform(-bound, bound, (fan_in, fan_out)).astype(np.float32),
                        np.zeros(fan_out, dtype=np.float32)))
    return tuple(weights)


def pinball(predicted: np.ndarray, target: np.ndarray) -> float:
    error = target[..., None] - predicted
    q = np.asarray(QUANTILES, dtype=np.float32)
    return anp.mean(anp.maximum(q * error, (q - 1) * error))


def loss_on_batch(
    weights: tuple[np.ndarray, ...],
    x: np.ndarray,
    y: np.ndarray,
    masks: tuple[np.ndarray, np.ndarray],
) -> float:
    return pinball(quantile_forward(weights, x, masks), y)


loss_and_grad = value_and_grad(loss_on_batch)


class AdamW:
    """Пакетные обновления Adam с отделённым затуханием матриц весов."""

    def __init__(self, weights: tuple[np.ndarray, ...], learning_rate: float, weight_decay: float):
        self.first = [np.zeros_like(w) for w in weights]
        self.second = [np.zeros_like(w) for w in weights]
        self.step = 0
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

    def update(self, weights: tuple[np.ndarray, ...], gradient: tuple[np.ndarray, ...]) -> None:
        self.step += 1
        for weight, grad, first, second in zip(weights, gradient, self.first, self.second, strict=True):
            first *= 0.9
            first += 0.1 * grad
            second *= 0.999
            second += 0.001 * grad ** 2
            mean = first / (1 - 0.9 ** self.step)
            variance = second / (1 - 0.999 ** self.step)
            if weight.ndim == 2:
                weight *= 1 - self.learning_rate * self.weight_decay
            weight -= self.learning_rate * mean / (np.sqrt(variance) + 1e-8)


def fit_candidate(
    training: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    settings: dict,
    candidate: dict,
) -> tuple[QuantileMLP, pd.DataFrame]:
    """Обучает на train и выбирает эпоху только по validation."""
    x, y = training
    x_val, y_val = validation
    rng = np.random.default_rng(settings["seed"])
    width = candidate["width"]
    weights = init_weights(rng, x.shape[1], width, y.shape[1] * len(QUANTILES))
    optimizer = AdamW(weights, candidate["learning_rate"], settings["weight_decay"])
    batch = settings["batch_size"]
    keep = 1 - candidate["dropout"]
    best_loss = float("inf")
    patience_loss = float("inf")
    stale = 0
    history = []
    for epoch in range(1, settings["max_epochs"] + 1):
        total_loss = 0.0
        order = rng.permutation(len(x))
        for first in range(0, len(order), batch):
            ids = order[first:first + batch]
            masks = tuple(
                (rng.random((len(ids), width), dtype=np.float32) < keep).astype(np.float32) / keep
                for _ in range(2)
            )
            loss, gradient = loss_and_grad(weights, x[ids], y[ids], masks)
            optimizer.update(weights, gradient)
            total_loss += float(loss) * len(ids)

        predicted = QuantileMLP(weights).predict(x_val)
        score = float(pinball(predicted, y_val))
        if not np.isfinite(score):
            raise FloatingPointError(f"Некорректный validation loss: {candidate['name']}")
        history.append({"candidate": candidate["name"], "epoch": epoch,
                        "train_pinball": total_loss / len(x), "val_pinball": score})
        if score < best_loss:
            best_loss = score
            best_weights = tuple(w.copy() for w in weights)
        if score < patience_loss - settings["min_delta"]:
            patience_loss, stale = score, 0
        else:
            stale += 1
            if stale == settings["patience"]:
                break
    return QuantileMLP(best_weights), pd.DataFrame(history)


def select_model(
    training: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    settings: dict,
) -> tuple[QuantileMLP, pd.DataFrame, pd.DataFrame]:
    models = {}
    logs = []
    for candidate in settings["candidates"]:
        model, history = fit_candidate(training, validation, settings, candidate)
        models[candidate["name"]] = model
        logs.append(history)
    log = pd.concat(logs, ignore_index=True)
    best = log.loc[log.groupby("candidate", sort=False)["val_pinball"].idxmin()]
    best = best.sort_values("val_pinball", ignore_index=True)
    return models[best.iloc[0]["candidate"]], log, best


def predict_neural(model: QuantileMLP, features: np.ndarray, scales: np.ndarray, batch: int) -> np.ndarray:
    normalized = np.concatenate([model.predict(features[i:i + batch])
                                 for i in range(0, len(features), batch)])
    return normalized * scales[:, None, None]
