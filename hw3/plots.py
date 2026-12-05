"""Графики ДЗ № 3: структура иерархии, ряды по уровням, прогнозы до/после согласования, метрики."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hierarchy import Hierarchy

ACTUAL = "#182831"
METHOD_COLORS = {
    "Base": "#8a8f98",
    "BU": "#2f7d4f",
    "TD": "#c08a1e",
    "OLS": "#7a5aa6",
    "WLS-struct": "#3d8fb6",
    "WLS-var": "#1a5f86",
    "MinT-shrink": "#b7502c",
}
CATEGORY_COLORS = {"JUMBO": "#b7502c", "LUNCH": "#1a6f9b", "CHARLOTTE": "#2f7d4f"}
LEVEL_ORDER = ["Всего", "Категория", "Товар", "Все узлы"]


def _dates(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def save(fig: plt.Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=150, facecolor="white", bbox_inches="tight")


# --------------------------------------------------------------------------------------
def plot_tree(h: Hierarchy) -> plt.Figure:
    """Дерево иерархии: корень → 3 категории → 15 товаров."""
    nodes = h.nodes.set_index("node")
    fig, ax = plt.subplots(figsize=(17, 5.6))
    leaves = h.bottom
    x = {leaf: i for i, leaf in enumerate(leaves)}
    for cat in h.children(h.all_nodes[0]):
        x[cat] = np.mean([x[leaf] for leaf in h.leaves_of(cat)])
    x[h.all_nodes[0]] = np.mean([x[c] for c in h.children(h.all_nodes[0])])
    y = {0: 2.0, 1: 1.0, 2: 0.0}
    for node, row in nodes.iterrows():
        if row["parent"] is not None and isinstance(row["parent"], str):
            ax.plot([x[row["parent"]], x[node]], [y[row["level"]] + 1 - 0.13, y[row["level"]] + 0.13],
                    color="#b6bec5", linewidth=1.1, zorder=1)
    short = {"JUMBO": "Jumbo Bag", "LUNCH": "Lunch Bag", "CHARLOTTE": "Charlotte Bag"}
    for node, row in nodes.iterrows():
        level = row["level"]
        color = "#182831" if level == 0 else CATEGORY_COLORS.get(node if level == 1 else row["parent"], "#555")
        if level == 2:
            words = [w for w in row["label"].replace(".", "").split()
                     if w not in {"JUMBO", "BAG", "LUNCH", "CHARLOTTE", "DESIGN"}][:2]
            text = node + "\n" + "\n".join(w.title() for w in words)
            ax.text(x[node], y[level], text, ha="center", va="top", fontsize=7.4, color="white",
                    bbox=dict(boxstyle="round,pad=0.3", fc=color, ec="none", alpha=0.85), zorder=2)
        else:
            label = node if level == 0 else f"{node}\n{short.get(node, '')}"
            ax.text(x[node], y[level], label, ha="center", va="center", fontsize=10.5, color="white",
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.5", fc=color, ec="none"), zorder=2)
    for level, name in h.level_names.items():
        count = int((h.nodes["level"] == level).sum())
        ax.text(-1.35, y[level], f"Уровень {level}\n{name}\n({count} узл.)", ha="right", va="center",
                fontsize=9.5, color="#46525b")
    ax.set_xlim(-2.6, len(leaves) - 0.4)
    ax.set_ylim(-0.75, 2.4)
    ax.axis("off")
    ax.set_title("Иерархия временных рядов: все сумки → категория → товар (StockCode)", fontsize=14)
    return fig


def plot_levels(h: Hierarchy, table: pd.DataFrame, test_start: pd.Timestamp) -> plt.Figure:
    """История на трёх уровнях; вертикальная линия — начало тестового хвоста ДЗ № 2."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.2), sharex=True, layout="constrained")
    fig.suptitle("Недельные продажи на уровнях иерархии (шт. на 6 рабочих дней)", fontsize=14)
    total = h.all_nodes[0]
    axes[0].plot(table.index, table[total], color=ACTUAL, linewidth=2, marker=".", label=f"{total} (всего)")
    categories = h.children(total)
    open_weeks = table.dropna()  # закрытая рождественская неделя не рисуется как ноль
    axes[1].stackplot(open_weeks.index, open_weeks[categories].T.to_numpy(),
                      colors=[CATEGORY_COLORS[c] for c in categories], alpha=0.8, labels=categories)
    axes[1].plot(table.index, table[total], color=ACTUAL, linewidth=1.2, linestyle=":",
                 label=f"{total} = сумма категорий")
    for cat in categories:
        for i, leaf in enumerate(h.children(cat)):
            axes[2].plot(table.index, table[leaf], color=CATEGORY_COLORS[cat], linewidth=1.0,
                         alpha=0.95 - 0.13 * i, label=cat if i == 0 else None)
    titles = ["Уровень 0. Все сумки", "Уровень 1. Категории (площади складываются в уровень 0)",
              "Уровень 2. Товары (15 рядов; цвет — категория-родитель)"]
    for ax, title in zip(axes, titles, strict=True):
        ax.axvline(test_start, color="#9aa4ab", linestyle="--", linewidth=1)
        ax.set(title=title, ylabel="шт. / неделю", ylim=(0, None))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left", fontsize=8.5, ncols=4)
        _dates(ax)
    axes[0].text(test_start, axes[0].get_ylim()[1] * 0.93, "  тестовый хвост", color="#6b757d", fontsize=9)
    axes[2].set_xlabel("Неделя (окончание, суббота)")
    return fig


def plot_base_incoherence(forecasts: pd.DataFrame, h: Hierarchy, model: str, horizon: int) -> plt.Figure:
    """Несогласованность базовых прогнозов: прогноз родителя vs сумма прогнозов детей."""
    base = forecasts.query("model == @model and method == 'Base' and step == @horizon")
    wide = base.pivot(index="target_period", columns="node", values="forecast")
    actual = base.pivot(index="target_period", columns="node", values="actual")
    total = h.all_nodes[0]
    parents = [total] + h.children(total)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0), layout="constrained")
    fig.suptitle(f"Базовые прогнозы {model} на h = {horizon} до согласования: родитель ≠ сумма детей",
                 fontsize=14)
    for ax, node in zip(axes, parents, strict=True):
        kids = h.children(node)
        ax.plot(actual.index, actual[node], color=ACTUAL, linewidth=2, marker="o", markersize=3, label="Факт")
        ax.plot(wide.index, wide[node], color="#b7502c", linestyle="--", marker=".",
                label="Прогноз узла")
        ax.plot(wide.index, wide[kids].sum(axis=1), color="#1a6f9b", linestyle="-.", marker=".",
                label="Сумма прогнозов детей")
        if node == total:
            ax.plot(wide.index, wide[h.bottom].sum(axis=1), color="#2f7d4f", linestyle=":",
                    marker=".", label="Сумма прогнозов 15 товаров")
        ax.set(title=node, xlabel="Целевая неделя", ylabel="шт. / неделю", ylim=(0, None))
        ax.grid(axis="y", alpha=0.25)
        _dates(ax)
    handles = {}
    for ax in axes:
        for hd, lb in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lb, hd)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4)
    return fig


def plot_gap_table(gaps: pd.DataFrame) -> plt.Figure:
    """Максимальное и среднее |родитель − Σ детей| до и после согласования (логарифмическая шкала)."""
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    order = gaps.sort_values("max_gap", ascending=False)
    bars = ax.barh(order["label"], order["max_gap"].clip(lower=1e-16),
                   color=[METHOD_COLORS.get(m, "#999") for m in order["method"]])
    ax.set_xscale("log")
    ax.axvline(1e-6, color="#c0392b", linestyle=":", linewidth=1.2, label="допуск 1e-6")
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    ax.set(title="Нарушение условия суммирования: max |узел − S·листья| по всем срезам, шагам и узлам",
           xlabel="Максимальное расхождение, шт. (лог. шкала)", ylabel="Модель / метод")
    for bar, value in zip(bars, order["max_gap"], strict=True):
        ax.text(bar.get_width() * 1.4, bar.get_y() + bar.get_height() / 2, f"{value:.2e}",
                va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    return fig


def plot_paths(forecasts: pd.DataFrame, table: pd.DataFrame, nodes: list[str], model: str,
               as_of: pd.Timestamp, methods: tuple[str, ...] = ("Base", "BU", "MinT-shrink")) -> plt.Figure:
    """Траектории на 8 недель из одного среза: факт, базовый и согласованные прогнозы."""
    cols = 3
    rows = int(np.ceil(len(nodes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.5 * rows + 0.6), layout="constrained")
    fig.suptitle(f"Прогноз на 8 недель от среза {as_of:%d.%m.%Y} ({model}): до и после согласования",
                 fontsize=14)
    selected = forecasts.query("model == @model and as_of == @as_of")
    for ax, node in zip(axes.flat, nodes):
        hist = table[node].loc[:as_of].tail(14)
        future = table[node].loc[as_of:].iloc[1:9]
        ax.plot(hist.index, hist, color=ACTUAL, linewidth=1.3, marker=".", label="История")
        ax.plot(future.index, future, color=ACTUAL, linewidth=2.2, marker="o", markersize=3, label="Факт")
        for method in methods:
            path = selected.query("method == @method and node == @node").sort_values("step")
            base = method == "Base"
            ax.plot(path["target_period"], path["forecast"], color=METHOD_COLORS[method],
                    linestyle="--" if base else "-", marker=".", linewidth=1.6, label=method,
                    zorder=5 if base else 3)
        ax.axvline(as_of, color="#adb7bf", linestyle=":")
        ax.set(title=node, xlabel="Неделя", ylabel="шт. / неделю", ylim=(0, None))
        ax.grid(axis="y", alpha=0.25)
        _dates(ax)
    for ax in axes.flat[len(nodes):]:
        ax.axis("off")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncols=len(methods) + 2)
    return fig


def plot_level_metrics(level_metrics: pd.DataFrame, models: list[str], metric: str = "MASE") -> plt.Figure:
    """Средний MASE по уровням для всех методов; отдельная панель на каждую базовую модель."""
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4.4), sharey=True,
                             layout="constrained")
    axes = np.atleast_1d(axes)
    fig.suptitle(f"Качество по уровням иерархии (средний {metric} по узлам и горизонтам 1, 4, 8). "
                 "Меньше — лучше", fontsize=14)
    methods = [m for m in METHOD_COLORS if m in set(level_metrics["method"])]
    width = 0.8 / len(methods)
    for ax, model in zip(axes, models, strict=True):
        subset = level_metrics.query("model == @model")
        for i, method in enumerate(methods):
            values = subset.query("method == @method").set_index("level_name").reindex(LEVEL_ORDER)[metric]
            ax.bar(np.arange(len(LEVEL_ORDER)) + (i - (len(methods) - 1) / 2) * width, values, width,
                   color=METHOD_COLORS[method], label=method)
        ax.set_xticks(range(len(LEVEL_ORDER)), LEVEL_ORDER)
        ax.set(title=f"Базовая модель: {model}", xlabel="Уровень иерархии", ylabel=metric)
        ax.grid(axis="y", alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=len(methods))
    return fig


def plot_change_heatmap(level_metrics: pd.DataFrame, metric: str = "MASE") -> plt.Figure:
    """Изменение метрики относительно несогласованного базового прогноза, %."""
    base = level_metrics.query("method == 'Base'").set_index(["model", "level_name"])[metric]
    rec = level_metrics.query("method != 'Base'").copy()
    rec["change"] = 100 * (rec.set_index(["model", "level_name"])[metric].to_numpy()
                           / base.reindex(rec.set_index(["model", "level_name"]).index).to_numpy() - 1)
    methods = [m for m in METHOD_COLORS if m != "Base" and m in set(rec["method"])]
    rec["row"] = rec["model"] + " · " + rec["method"]
    rows = [f"{model} · {method}" for model in rec["model"].unique() for method in methods]
    grid = rec.pivot(index="row", columns="level_name", values="change").reindex(index=rows, columns=LEVEL_ORDER)
    lim = np.nanpercentile(np.abs(grid.to_numpy()), 95)
    fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(rows) + 1.6), layout="constrained")
    image = ax.imshow(grid.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), value in np.ndenumerate(grid.to_numpy()):
        ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=8,
                color="white" if abs(value) > 0.6 * lim else "#1d2a33")
    ax.set_xticks(range(len(LEVEL_ORDER)), LEVEL_ORDER)
    ax.set_yticks(range(len(rows)), rows)
    for k in range(1, len(rec["model"].unique())):
        ax.axhline(k * len(methods) - 0.5, color="white", linewidth=3)
    ax.set(title=f"Изменение {metric} после согласования относительно базового прогноза, %\n"
                 "(синий — ошибка уменьшилась, красный — выросла)",
           xlabel="Уровень иерархии", ylabel="Базовая модель · метод")
    fig.colorbar(image, ax=ax, label="Δ MASE, %")
    return fig


def plot_horizon_metrics(level_h: pd.DataFrame, model: str, metric: str = "MASE") -> plt.Figure:
    """Средний MASE по горизонтам на каждом уровне."""
    levels = LEVEL_ORDER[:3]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), layout="constrained")
    fig.suptitle(f"{metric} по горизонту прогноза ({model}) на каждом уровне", fontsize=14)
    methods = [m for m in METHOD_COLORS if m in set(level_h["method"])]
    for ax, level in zip(axes, levels, strict=True):
        subset = level_h.query("model == @model and level_name == @level")
        for method in methods:
            line = subset.query("method == @method").sort_values("horizon")
            ax.plot(line["horizon"].astype(str), line[metric], color=METHOD_COLORS[method], marker="o",
                    linestyle="--" if method == "Base" else "-", linewidth=1.7, label=method)
        ax.set(title=f"Уровень: {level}", xlabel="Горизонт h, недель", ylabel=metric)
        ax.grid(axis="y", alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=len(methods))
    return fig
