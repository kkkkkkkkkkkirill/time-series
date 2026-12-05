"""Согласование иерархических прогнозов: y~ = S G y^.

Все методы задаются матрицей G (m × n), которая отображает базовые прогнозы всех n узлов
в прогнозы m листьев; согласованный прогноз всех узлов равен S G y^ и поэтому
по построению удовлетворяет условию «родитель = сумма детей».

* ``BU``          — bottom-up: берутся прогнозы листьев, G = [0 | I].
* ``TD``          — top-down по историческим средним долям (Gross & Sohl, метод A).
* ``OLS``         — оптимальное согласование с W = I (Hyndman et al., 2011).
* ``WLS-struct``  — W = diag(S·1): дисперсия пропорциональна числу листьев в узле.
* ``WLS-var``     — W = diag(σ²) по остаткам базовых моделей.
* ``MinT-shrink`` — W — ковариация остатков со сжатием к диагонали
  (Wickramasuriya, Athanasopoulos & Hyndman, 2019; Schäfer & Strimmer, 2005).
"""

from __future__ import annotations

import numpy as np

METHODS = ("BU", "TD", "OLS", "WLS-struct", "WLS-var", "MinT-shrink")


def shrinkage_covariance(residuals: np.ndarray) -> tuple[np.ndarray, float]:
    """Ковариация со сжатием к диагонали (как ``hts::shrink.estim``).

    ``residuals``: T × n одношаговых ошибок, без пропусков. Возвращает (W, λ).
    """
    e = np.asarray(residuals, dtype=float)
    if np.isnan(e).any():
        raise ValueError("Остатки не должны содержать пропусков")
    t = e.shape[0]
    if t < 3:
        raise ValueError("Слишком мало остатков для оценки ковариации")
    cov = e.T @ e / t
    sd = np.sqrt(np.diag(cov))
    if (sd <= 0).any():
        raise ValueError("Нулевая дисперсия остатков")
    z = e / sd
    corr = cov / np.outer(sd, sd)
    v = (1.0 / (t * (t - 1))) * ((z**2).T @ (z**2) - (z.T @ z) ** 2 / t)
    np.fill_diagonal(v, 0.0)
    d = (corr - np.diag(np.diag(corr))) ** 2
    lam = float(np.clip(v.sum() / d.sum(), 0.0, 1.0)) if d.sum() > 0 else 1.0
    target = np.diag(np.diag(cov))
    return lam * target + (1.0 - lam) * cov, lam


class Reconciler:
    """Метод согласования как объект: ``fit`` оценивает G, ``transform`` применяет S G.

    Parameters
    ----------
    S : суммирующая матрица n × m (строки — все узлы, последние m строк — листья).
    method : один из :data:`METHODS`.
    nonnegative : если согласованный лист < 0, он обнуляется, а верхние уровни
        пересчитываются суммированием (условие иерархии сохраняется).
    """

    def __init__(self, S: np.ndarray, method: str = "MinT-shrink", nonnegative: bool = True):
        if method not in METHODS:
            raise ValueError(f"Неизвестный метод: {method}")
        self.S = np.asarray(S, dtype=float)
        n, m = self.S.shape
        if not np.allclose(self.S[n - m:], np.eye(m)):
            raise ValueError("Последние m строк S должны быть единичной матрицей (листья)")
        self.method = method
        self.nonnegative = nonnegative
        self.G: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.shrinkage: float | None = None
        self.clipped = 0

    def fit(self, residuals: np.ndarray | None = None, history: np.ndarray | None = None) -> "Reconciler":
        """``residuals``: T × n остатков базовых моделей (для WLS-var и MinT);
        ``history``: T × n обучающих значений всех узлов (для TD). Только прошлое!"""
        S = self.S
        n, m = S.shape
        if self.method == "BU":
            self.G = np.hstack([np.zeros((m, n - m)), np.eye(m)])
            return self
        if self.method == "TD":
            if history is None:
                raise ValueError("TD требует историю")
            hist = history[~np.isnan(history).any(axis=1)]
            hist = hist[hist[:, 0] > 0]
            shares = (hist[:, n - m:] / hist[:, [0]]).mean(axis=0)
            self.G = np.zeros((m, n))
            self.G[:, 0] = shares
            return self
        if self.method == "OLS":
            W = np.eye(n)
        elif self.method == "WLS-struct":
            W = np.diag(S.sum(axis=1))
        else:
            if residuals is None:
                raise ValueError(f"{self.method} требует остатки")
            if self.method == "WLS-var":
                W = np.diag(np.mean(np.asarray(residuals) ** 2, axis=0))
            else:
                W, self.shrinkage = shrinkage_covariance(residuals)
        self.W = W
        Winv_S = np.linalg.solve(W, S)                      # W⁻¹ S
        self.G = np.linalg.solve(S.T @ Winv_S, Winv_S.T)    # (S'W⁻¹S)⁻¹ S'W⁻¹
        return self

    @property
    def P(self) -> np.ndarray:
        """Проекционная матрица S G (n × n)."""
        if self.G is None:
            raise RuntimeError("Сначала вызовите fit")
        return self.S @ self.G

    def is_unbiased(self, tol: float = 1e-8) -> bool:
        """S G S = S: согласование не меняет уже согласованные несмещённые прогнозы."""
        return bool(np.allclose(self.P @ self.S, self.S, atol=tol))

    def transform(self, base: np.ndarray) -> np.ndarray:
        """``base``: n × h базовых прогнозов (столбец — шаг горизонта)."""
        base = np.asarray(base, dtype=float)
        if base.ndim == 1:
            base = base[:, None]
        bottom = self.G @ base
        if self.nonnegative:
            self.clipped = int((bottom < 0).sum())
            bottom = np.maximum(bottom, 0.0)
        return self.S @ bottom


def coherence_gap(S: np.ndarray, forecasts: np.ndarray) -> np.ndarray:
    """|y − S y_bottom| для каждого узла и шага: ноль у согласованных прогнозов."""
    n, m = S.shape
    forecasts = np.asarray(forecasts, dtype=float)
    return np.abs(forecasts - S @ forecasts[n - m:])
