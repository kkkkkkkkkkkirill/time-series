"""Иерархия «Сумки → категория → товар» и подготовка недельных рядов.

Очистка транзакций, календарь магазина и недельная агрегация берутся из ДЗ № 1
(`hw1/retail_ts/data.py`), частота и тестовый хвост — из ДЗ № 2 (`hw2/forecasting.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HW3 = Path(__file__).resolve().parent
ROOT = HW3.parent
INPUT = HW3 / "input" / "hierarchy_weekly.csv"
NODES = HW3 / "input" / "hierarchy_nodes.csv"
DIRECT = HW3 / "input" / "direct_aggregates.csv"

# Недельная сетка и календарная поправка — как в ДЗ № 2 (неделя Вс–Сб, 6 рабочих дней).
STANDARD_DAYS = 6
# Последняя неделя первого обучающего окна ДЗ № 2. Всё, что от неё зависит (отбор товаров,
# доли top-down, масштаб MASE), считается только по данным до этой даты включительно.
TRAIN_END = pd.Timestamp("2011-08-06")

TOTAL = "BAGS"
CATEGORIES = {
    "JUMBO": ("JUMBO BAG", "Большие сумки Jumbo Bag"),
    "LUNCH": ("LUNCH BAG", "Сумки для ланча Lunch Bag"),
    "CHARLOTTE": ("CHARLOTTE BAG", "Сумки-шопперы Charlotte Bag"),
}
SKUS_PER_CATEGORY = 5


def _hw1():
    """Подключает пакет `retail_ts` из ДЗ № 1."""
    path = str(ROOT / "hw1")
    if path not in sys.path:
        sys.path.insert(0, path)
    from retail_ts import data

    return data


# --------------------------------------------------------------------------------------
# Структура иерархии
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Hierarchy:
    """Строгая древовидная иерархия: у каждого узла ровно один родитель.

    Порядок узлов: корень, затем промежуточные узлы, затем листья (bottom level).
    Суммирующая матрица ``S`` (n × m) переводит вектор листьев в вектор всех узлов:
    ``y_all = S @ y_bottom``.
    """

    nodes: pd.DataFrame  # node, level, level_name, parent, label

    @classmethod
    def from_mapping(cls, total: str, categories: dict[str, str], leaves: pd.DataFrame) -> "Hierarchy":
        """``leaves``: столбцы node, parent, label; ``categories``: код → подпись."""
        if leaves["node"].duplicated().any():
            raise ValueError("Лист встречается в иерархии дважды")
        unknown = set(leaves["parent"]) - set(categories)
        if unknown:
            raise ValueError(f"Родитель не найден среди категорий: {unknown}")
        empty = set(categories) - set(leaves["parent"])
        if empty:
            raise ValueError(f"Категория без дочерних узлов: {empty}")
        order = {code: i for i, code in enumerate(categories)}
        leaves = leaves.assign(_o=leaves["parent"].map(order)).sort_values(["_o"], kind="stable")
        rows = [{"node": total, "level": 0, "level_name": "Всего", "parent": None,
                 "label": f"Все сумки ({len(leaves)} товаров)"}]
        rows += [{"node": code, "level": 1, "level_name": "Категория", "parent": total, "label": label}
                 for code, label in categories.items()]
        rows += [{"node": r.node, "level": 2, "level_name": "Товар", "parent": r.parent, "label": r.label,
                  "units_train": getattr(r, "units_train", np.nan)}
                 for r in leaves.itertuples()]
        return cls(pd.DataFrame(rows))

    # ---- свойства ------------------------------------------------------------------
    @property
    def all_nodes(self) -> list[str]:
        return self.nodes["node"].tolist()

    @property
    def bottom(self) -> list[str]:
        return self.nodes.loc[self.nodes["level"] == self.nodes["level"].max(), "node"].tolist()

    @property
    def levels(self) -> pd.Series:
        return self.nodes.set_index("node")["level"]

    @property
    def level_names(self) -> dict[int, str]:
        return self.nodes.drop_duplicates("level").set_index("level")["level_name"].to_dict()

    def children(self, node: str) -> list[str]:
        return self.nodes.loc[self.nodes["parent"] == node, "node"].tolist()

    def leaves_of(self, node: str) -> list[str]:
        kids = self.children(node)
        if not kids:
            return [node]
        return [leaf for kid in kids for leaf in self.leaves_of(kid)]

    @property
    def S(self) -> np.ndarray:
        """Суммирующая матрица: S[i, j] = 1, если лист j входит в узел i."""
        bottom = self.bottom
        position = {leaf: j for j, leaf in enumerate(bottom)}
        S = np.zeros((len(self.all_nodes), len(bottom)))
        for i, node in enumerate(self.all_nodes):
            for leaf in self.leaves_of(node):
                S[i, position[leaf]] = 1.0
        return S

    def S_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.S.astype(int), index=self.all_nodes, columns=self.bottom)

    # ---- агрегация и проверки ----------------------------------------------------------
    def aggregate(self, bottom: pd.DataFrame) -> pd.DataFrame:
        """Строит все уровни из листьев: столбцы — узлы, строки — периоды.

        Пропуск (закрытая неделя) сохраняется: если все листья NaN, узел тоже NaN.
        """
        values = bottom[self.bottom].to_numpy(dtype=float)
        if np.isnan(values).any(axis=1).any() and not (
            np.isnan(values).all(axis=1) | ~np.isnan(values).any(axis=1)
        ).all():
            raise ValueError("Пропуски листьев в одной неделе должны совпадать")
        closed = np.isnan(values).all(axis=1)
        result = np.nan_to_num(values) @ self.S.T
        result[closed] = np.nan
        return pd.DataFrame(result, index=bottom.index, columns=self.all_nodes)

    def coherence_report(self, table: pd.DataFrame, tol: float = 1e-8) -> pd.DataFrame:
        """Для каждого родителя: макс. |родитель − Σ детей| по всем строкам таблицы."""
        rows = []
        for parent in self.nodes.loc[self.nodes["level"] < self.nodes["level"].max(), "node"]:
            kids = self.children(parent)
            gap = (table[parent] - table[kids].sum(axis=1, min_count=1)).abs()
            rows.append({"parent": parent, "children": len(kids), "rows": int(gap.notna().sum()),
                         "max_abs_gap": float(gap.max()), "coherent": bool(gap.max() <= tol)})
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Данные
# --------------------------------------------------------------------------------------
def category_of(description: str) -> str | None:
    for code, (keyword, _) in CATEGORIES.items():
        if keyword in description:
            return code
    return None


def select_leaves(raw: pd.DataFrame, per_category: int = SKUS_PER_CATEGORY) -> pd.DataFrame:
    """Отбор товаров без заглядывания в тестовый период.

    Кандидаты — товары категории, которые продавались уже в первую неделю данных
    (т. е. есть полная история). Ранжирование — по проданным штукам до ``TRAIN_END``.
    """
    sales = raw.loc[(raw["Quantity"] > 0) & ~raw["InvoiceNo"].str.startswith("C") & (raw["UnitPrice"] > 0)]
    first_week_end = raw["InvoiceDate"].min().normalize() + pd.offsets.Week(weekday=5)
    descriptions = (sales.dropna(subset=["Description"])
                    .groupby("StockCode")["Description"].agg(lambda s: s.value_counts().index[0].strip()))
    stats = sales.groupby("StockCode").agg(first=("InvoiceDate", "min"))
    stats["units_train"] = (sales.loc[sales["InvoiceDate"] < TRAIN_END + pd.Timedelta(days=1)]
                            .groupby("StockCode")["Quantity"].sum())
    stats["label"] = descriptions
    stats["parent"] = stats["label"].fillna("").map(category_of)
    stats = stats.dropna(subset=["parent"])
    stats = stats.loc[stats["first"] < first_week_end + pd.Timedelta(days=1)]
    chosen = (stats.sort_values("units_train", ascending=False)
              .groupby("parent", sort=False).head(per_category).reset_index())
    return chosen.rename(columns={"StockCode": "node"})[["node", "parent", "label", "units_train"]]


def weekly_series(transactions: pd.DataFrame, calendar) -> pd.Series:
    """Недельные продажи (W-SAT) в пересчёте на 6 рабочих дней, только полные недели — как в ДЗ № 2."""
    builder = _hw1().SalesSeriesBuilder(transactions, calendar)
    weekly = builder.weekly().query("not is_partial")
    return builder.calendar_adjusted(weekly, standard_days=STANDARD_DAYS)


def build_from_uci(data_dir: Path | None = None) -> tuple[Hierarchy, pd.DataFrame, pd.DataFrame]:
    """Полная подготовка из сырых транзакций.

    Возвращает иерархию, таблицу всех узлов (сумма листьев) и таблицу уровней,
    агрегированных напрямую из транзакций (для независимой проверки согласованности).
    """
    hw1 = _hw1()
    raw = hw1.load_online_retail(data_dir or ROOT / "hw1" / "data")
    calendar = hw1.StoreCalendar(raw)
    leaves = select_leaves(raw)
    hierarchy = Hierarchy.from_mapping(TOTAL, {c: v[1] for c, v in CATEGORIES.items()}, leaves)

    cleaned = {}
    for code in hierarchy.bottom:
        cleaned[code] = hw1.TransactionCleaner(code).transform(raw)
    bottom = pd.DataFrame({code: weekly_series(tx, calendar) for code, tx in cleaned.items()})
    table = hierarchy.aggregate(bottom)

    # Независимая агрегация: родительский ряд строится из объединённых транзакций его товаров.
    direct = {}
    for node in hierarchy.nodes.loc[hierarchy.nodes["level"] < 2, "node"]:
        tx = pd.concat([cleaned[leaf] for leaf in hierarchy.leaves_of(node)], ignore_index=True)
        direct[node] = weekly_series(tx, calendar)
    direct = pd.DataFrame(direct)
    return hierarchy, table, direct


def _to_long(table: pd.DataFrame) -> pd.DataFrame:
    return table.rename_axis("week_end").reset_index().melt("week_end", var_name="node", value_name="units")


def _from_long(path: Path, columns: list[str]) -> pd.DataFrame:
    long = pd.read_csv(path, parse_dates=["week_end"], dtype={"node": str})
    table = long.pivot(index="week_end", columns="node", values="units")[columns]
    table.columns.name = None
    return table


def save_snapshot(hierarchy: Hierarchy, table: pd.DataFrame, direct: pd.DataFrame) -> None:
    """Снимок подготовленных рядов: структура, все узлы и родители, собранные напрямую из транзакций."""
    INPUT.parent.mkdir(parents=True, exist_ok=True)
    hierarchy.nodes.to_csv(NODES, index=False)
    _to_long(table).to_csv(INPUT, index=False, float_format="%.12g")
    _to_long(direct).to_csv(DIRECT, index=False, float_format="%.12g")


def load_snapshot() -> tuple[Hierarchy, pd.DataFrame, pd.DataFrame]:
    nodes = pd.read_csv(NODES, dtype={"node": str, "parent": str})
    nodes["parent"] = nodes["parent"].where(nodes["parent"].notna(), None)
    hierarchy = Hierarchy(nodes)
    table = _from_long(INPUT, hierarchy.all_nodes)
    parents = hierarchy.nodes.loc[hierarchy.nodes["level"] < hierarchy.nodes["level"].max(), "node"].tolist()
    return hierarchy, table, _from_long(DIRECT, parents)


def validate_grid(table: pd.DataFrame) -> pd.DataFrame:
    """Одинаковая частота W-SAT, уникальный возрастающий индекс, неотрицательные значения."""
    index = pd.DatetimeIndex(table.index)
    expected = pd.date_range(index[0], index[-1], freq="W-SAT")
    observed = table.stack().dropna()
    checks = {
        "частота W-SAT без разрывов": index.equals(expected),
        "индекс уникален и возрастает": index.is_unique and index.is_monotonic_increasing,
        "пропуски совпадают во всех рядах": bool((table.isna().all(axis=1) | table.notna().all(axis=1)).all()),
        "значения конечны и неотрицательны": bool(np.isfinite(observed).all() and (observed >= 0).all()),
    }
    if not all(checks.values()):
        raise ValueError(f"Нарушена сетка рядов: {checks}")
    return pd.DataFrame({"проверка": checks.keys(), "выполнено": checks.values()})
