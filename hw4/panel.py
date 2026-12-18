"""Очистка Online Retail и формирование календарной панели."""

import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "input" / "online_retail_daily.csv.gz"
UCI_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
XLSX_NAME = "Online Retail.xlsx"
GROUPS = ("Разреженный", "Умеренный", "Регулярный")


@dataclass(frozen=True)
class Split:
    train_end: int
    validation: np.ndarray
    test: np.ndarray


def load_config() -> dict:
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def read_transactions(source: Path | None = None) -> pd.DataFrame:
    """Берёт локальный Excel или скачивает оригинал с UCI."""
    if source is not None:
        return pd.read_excel(source, dtype={"InvoiceNo": str, "StockCode": str})
    with urllib.request.urlopen(UCI_URL, timeout=120) as response:
        archive = io.BytesIO(response.read())
    with zipfile.ZipFile(archive) as package, package.open(XLSX_NAME) as workbook:
        return pd.read_excel(io.BytesIO(workbook.read()), dtype={"InvoiceNo": str, "StockCode": str})


def aggregate_transactions(raw: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Положительные продажи товаров в штуках без отмен и точных дублей."""
    sku = raw["StockCode"].astype("string").str.strip().str.upper()
    invoice = raw["InvoiceNo"].astype("string").str.strip().str.upper()
    date = pd.to_datetime(raw["InvoiceDate"]).dt.normalize()
    clean = raw.loc[
        sku.str.fullmatch(r"[0-9]{5}[A-Z]*", na=False)
        & invoice.notna() & ~invoice.str.startswith("C", na=False)
        & raw["Quantity"].gt(0) & raw["UnitPrice"].gt(0)
        & date.between(config["start"], config["end"])
    ].drop_duplicates()
    return (
        clean.assign(stock_code=sku.loc[clean.index], date=date.loc[clean.index])
        .groupby(["stock_code", "date"], as_index=False)["Quantity"]
        .sum()
        .rename(columns={"Quantity": "quantity"})
    )


def load_panel(config: dict, rebuild: bool = False, source: Path | None = None) -> pd.DataFrame:
    if rebuild:
        daily = aggregate_transactions(read_transactions(source), config)
    else:
        daily = pd.read_csv(SNAPSHOT, dtype={"stock_code": str}, parse_dates=["date"])
    dates = pd.date_range(config["start"], config["end"], freq="D", name="date")
    panel = daily.pivot(index="stock_code", columns="date", values="quantity")
    return panel.reindex(columns=dates).fillna(0).sort_index().astype(np.float32)


def get_split(dates: pd.DatetimeIndex, spec: dict) -> Split:
    horizon = spec["horizon"]
    first_test = len(dates) - horizon * spec["test_origins"]
    first_val = first_test - horizon * spec["validation_origins"]
    if first_val < spec["context"] + horizon or not dates.equals(
        pd.date_range(dates[0], dates[-1], freq="D", name=dates.name)
    ):
        raise ValueError("Недостаточная длина или нарушена дневная сетка")
    return Split(first_val, np.arange(first_val, first_test, horizon),
                 np.arange(first_test, len(dates), horizon))


def get_cohort(panel: pd.DataFrame, split: Split, config: dict) -> pd.DataFrame:
    """Единый набор SKU, группа активности и масштаб по первому train."""
    train = panel.iloc[:, :split.train_end]
    positive = train.gt(0)
    active_days = positive.sum(axis=1)
    eligible = (
        active_days.ge(config["min_train_positive_days"])
        & positive.iloc[:, -config["recent_train_days"]:].any(axis=1)
    )
    share = active_days.loc[eligible] / split.train_end
    return pd.DataFrame({
        "train_active_days": active_days.loc[eligible],
        "train_active_share": share,
        "scale": train.sum(axis=1).loc[eligible].div(active_days.loc[eligible]).clip(lower=1),
        "group": pd.cut(share, [0, *config["active_share_cutoffs"], 1], labels=GROUPS,
                        include_lowest=True),
    })


def split_table(dates: pd.DatetimeIndex, split: Split, horizon: int) -> pd.DataFrame:
    rows = [{"split": "train", "as_of": pd.NaT, "target_start": dates[0],
             "target_end": dates[split.train_end - 1], "days": split.train_end}]
    for name, origins in (("validation", split.validation), ("test", split.test)):
        for origin in origins:
            rows.append({"split": name, "as_of": dates[origin - 1], "target_start": dates[origin],
                         "target_end": dates[origin + horizon - 1], "days": horizon})
    return pd.DataFrame(rows)
