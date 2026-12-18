"""Распределения, примеры рядов и тестовые прогнозы."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation import BASELINE, NEURAL
from panel import GROUPS

COLORS = {BASELINE: "#8d5233", NEURAL: "#176b86"}
INK = "#202e40"


def date_axis(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.grid(axis="y", alpha=0.25)


def plot_distributions(train: pd.DataFrame, cutoffs: list[float]) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    fig.suptitle("Распределение дневных продаж на train")
    zero_share = train.eq(0).mean(axis=1)
    axes[0].hist(zero_share, bins=np.linspace(0, 1, 31), color="#45849a")
    for boundary in cutoffs:
        axes[0].axvline(1 - boundary, color=INK, linestyle="--", label=f"{1 - boundary:.0%}")
    axes[0].set(xlabel="Доля дней с нулём", ylabel="Число товаров", xlim=(0, 1))
    axes[0].legend(title="Границы групп")
    positive = train.to_numpy().ravel()
    positive = positive[positive > 0]
    bins = np.geomspace(1, positive.max() + 1, 35)
    axes[1].hist(positive, bins=bins, color="#45849a")
    axes[1].set(xlabel="Продажи в положительный день, шт. (лог. шкала)",
                ylabel="Число пар товар × день (лог. шкала)", xscale="log", yscale="log")
    return fig


def representative_skus(cohort: pd.DataFrame) -> dict[str, str]:
    """Выбор только по train, ближайший SKU к медиане активности группы."""
    examples = {}
    for group in GROUPS:
        share = cohort.loc[cohort["group"] == group, "train_active_share"]
        examples[group] = (share - share.median()).abs().idxmin()
    return examples


def plot_series(train: pd.DataFrame, cohort: pd.DataFrame, examples: dict[str, str]) -> plt.Figure:
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.0), sharex=True, layout="constrained")
    fig.suptitle("Продажи товаров с разной регулярностью на train")
    for ax, (group, sku) in zip(axes, examples.items(), strict=True):
        series = train.loc[sku]
        share = cohort.at[sku, "train_active_share"]
        ax.plot(series.index, series, color=INK, linewidth=1.05, label="Факт")
        ax.set(title=f"{group} · {sku} · {share:.1%} дней с продажами", ylabel="Шт. за день")
        date_axis(ax)
    axes[-1].set_xlabel("Дата")
    return fig


def plot_forecasts(
    panel: pd.DataFrame, forecasts: pd.DataFrame, examples: dict[str, str], context: int
) -> plt.Figure:
    as_of = forecasts["as_of"].max()
    subset = forecasts.loc[forecasts["as_of"] == as_of]
    fig, axes = plt.subplots(3, 2, figsize=(13, 8.5), sharex=True, layout="constrained")
    fig.suptitle(f"Прогноз на 14 дней по состоянию на {as_of:%d.%m.%Y}")
    for row, (group, sku) in enumerate(examples.items()):
        history = panel.loc[sku, :as_of].iloc[-context:]
        item = subset.loc[subset["stock_code"] == sku]
        ceiling = max(history.max(), item["actual"].max(), item["p90"].max(), 1) * 1.1
        for col, name in enumerate((BASELINE, NEURAL)):
            ax = axes[row, col]
            model = item.loc[item["model"] == name].sort_values("date")
            label = COLORS[name]
            ax.plot(history.index, history, linewidth=1.1, color="#7d8895", label="История")
            ax.axvline(as_of, linewidth=0.9, color="#687382", linestyle=":")
            ax.fill_between(model["date"], model["p10"], model["p90"], color=label, alpha=0.22,
                            label="P10–P90")
            ax.plot(model["date"], model["p50"], color=label, linewidth=1.9,
                    linestyle="--", label="P50")
            ax.plot(model["date"], model["actual"], color=INK, linewidth=1.35, marker=".",
                    markersize=5, label="Факт")
            ax.set(title=f"{group} · {sku} · {name}", ylabel="Шт. за день", ylim=(0, ceiling))
            date_axis(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Дата")
        ax.legend(loc="upper left", ncols=2, fontsize=8)
    return fig
