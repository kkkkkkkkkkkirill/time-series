"""Графики точности и исходных компонент в штуках."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from decomposition import FLOOR, LEVEL, SEASON, TREND
from panel import GROUPS
from review import BASELINE, NEURAL

INK = "#1d2937"
COLORS = {NEURAL: "#185f85", BASELINE: "#995a35"}
PARTS = {
    LEVEL: ("Уровень", "#6c7484"),
    TREND: ("Тренд", "#a35135"),
    SEASON: ("Неделя", "#17726e"),
    FLOOR: ("Поправка до нуля", "#875499"),
}


def plot_leads(table):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.7), layout="constrained")
    fig.suptitle("Ошибка по шагам 14-дневного горизонта")
    for ax, metric, label in zip(axes, ("MAE", "MASE"), ("MAE, шт.", "Сезонная MASE"), strict=True):
        for name in (BASELINE, NEURAL):
            data = table.loc[table["model"] == name]
            ax.plot(data["lead"], data[metric], "o-", markersize=3, color=COLORS[name], label=name)
        ax.set(xlabel="Шаг прогноза, дни", ylabel=label, xticks=np.arange(1, 15))
        ax.grid(axis="y", alpha=.24)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig


def plot_sku_errors(table):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True, layout="constrained")
    fig.suptitle("Распределение сезонной MASE между товарами")
    for ax, group in zip(axes, GROUPS, strict=True):
        for name in (BASELINE, NEURAL):
            values = np.sort(table.loc[(table["group"] == group) & (table["model"] == name), "MASE"])
            ax.step(values, np.arange(1, len(values) + 1) / len(values),
                    where="post", color=COLORS[name], label=name)
        ax.axvline(1, linewidth=1, linestyle=":", color="#8d99a6")
        ax.set(title=group, xlabel="MASE (симлогарифмическая шкала)", xscale="symlog", xlim=(0, None))
        ax.grid(axis="y", alpha=.24)
    axes[0].set_ylabel("Доля товаров с MASE ≤ x")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig


def set_dates(ax):
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.grid(axis="y", alpha=.22)


def plot_cases(panel, forecasts, selected):
    sku = selected["stock_code"].iat[0]
    group = selected["group"].iat[0]
    fig, axes = plt.subplots(len(selected), 2, figsize=(12.8, 3.3 * len(selected) + .55),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"{group} спрос · {sku} · два среза test 2011 года", fontsize=15)
    axes[-1, 1].sharey(axes[0, 1])
    for (main, sub), case in zip(axes, selected.itertuples(), strict=True):
        subset = forecasts.loc[(forecasts["stock_code"] == sku) & (forecasts["as_of"] == case.as_of)]
        subset = subset.sort_values("date")
        history = panel.loc[sku, :case.as_of].iloc[-28:]
        main.plot(history.index, history, color="#8290a1", linewidth=1.15, label="История")
        main.plot(subset["date"], subset["actual"], "o-", color=INK, markersize=3, label="Факт")
        main.plot(subset["date"], subset["forecast"], color=COLORS[NEURAL], linestyle="--",
                  linewidth=1.85, label=NEURAL)
        main.plot(subset["date"], subset["baseline_p50"], color=COLORS[BASELINE], linestyle=":",
                  linewidth=1.45, label=BASELINE)
        main.axvline(case.as_of, color="#a9b2bb", linewidth=.9, linestyle=":")
        main.set(title=f"{case.case} · выпуск {case.as_of:%d.%m}", ylabel="Продажи, шт.")
        for key, (name, color) in PARTS.items():
            sub.plot(subset["date"], subset[key], "o-", markersize=2.5, color=color, label=name)
        sub.axhline(0, color="#c4cad2", linewidth=1)
        sub.set(title="Аддитивные вклады на горизонте", ylabel="Вклад, шт.")
        for ax in (main, sub):
            set_dates(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Дата")
    first_handles, first_labels = axes[0, 0].get_legend_handles_labels()
    part_handles, part_labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(first_handles + part_handles, first_labels + part_labels, loc="outside lower center",
               ncols=4, fontsize=9)
    return fig
