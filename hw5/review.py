"""Проверка сопоставимости, декомпозиции и отчёт по точечным прогнозам."""

import numpy as np
import pandas as pd

from decomposition import COMPONENTS, HW4, AdditiveMLP, FLOOR, LEVEL, SEASON, TREND
from models import WEEK, fit_seasonal_naive, make_features, predict_seasonal_naive
from panel import GROUPS

BASELINE = "Seasonal Naive P50"
NEURAL = "Additive MLP"
KEYS = ["stock_code", "as_of", "date"]


def forecast_test(panel, cohort, split, model: AdditiveMLP, protocol) -> pd.DataFrame:
    dates = panel.columns
    horizon, context = protocol["horizon"], protocol["context"]
    values = panel.loc[cohort.index].to_numpy(dtype=np.float32)
    scales = cohort["scale"].to_numpy(dtype=np.float32)
    prior = fit_seasonal_naive(values[:, :split.train_end], dates[:split.train_end], horizon)
    rows = []
    for origin in split.test:
        history = values[:, :origin]
        future = dates[origin:origin + horizon]
        x = make_features(history, scales, dates, np.array([origin]), context)
        weekday = np.full(len(cohort), future[0].dayofweek)
        contributions = model.decompose(x, weekday, scales, horizon)
        baseline = np.round(predict_seasonal_naive(history, future, prior)[..., 1], 8)
        data = {
            "stock_code": np.repeat(cohort.index.to_numpy(), horizon),
            "group": np.repeat(cohort["group"].to_numpy(), horizon),
            "as_of": dates[origin - 1],
            "date": np.tile(future.to_numpy(), len(cohort)),
            "lead": np.tile(np.arange(1, horizon + 1), len(cohort)),
            "actual": values[:, origin:origin + horizon].ravel().astype(np.int64),
            "baseline_p50": baseline.ravel(),
        }
        data.update({name: part.ravel() for name, part in contributions.items()})
        rows.append(pd.DataFrame(data))
    return pd.concat(rows, ignore_index=True)


def verify_hw4(forecasts: pd.DataFrame) -> pd.DataFrame:
    reference = pd.read_csv(HW4 / "results/test_forecasts.csv.gz",
                            dtype={"stock_code": str}, parse_dates=["as_of", "date"])
    reference = reference.loc[reference["model"] == "Seasonal Naive"].set_index(KEYS).sort_index()
    current = forecasts.set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(current.index, reference.index)
    pd.testing.assert_frame_equal(current[["lead", "actual", "group"]],
                                  reference[["lead", "actual", "group"]], check_dtype=False)
    difference = float((current["baseline_p50"] - reference["p50"]).abs().max())
    if difference > 1e-8:
        raise ValueError("P50 baseline отличается от ДЗ № 4")
    return pd.DataFrame([{"SKU": current.index.get_level_values("stock_code").nunique(),
                          "origins": current.index.get_level_values("as_of").nunique(),
                          "pairs": len(current), "max_baseline_p50_diff": difference}])


def check_decomposition(forecasts: pd.DataFrame, horizon: int) -> pd.DataFrame:
    assert forecasts.groupby(["stock_code", "as_of"]).size().eq(horizon).all()
    assert np.isfinite(forecasts[[*COMPONENTS, "forecast", "raw_forecast"]]).all().all()
    assert not forecasts.duplicated(KEYS).any()
    assert (forecasts["date"] - forecasts["as_of"]).dt.days.eq(forecasts["lead"]).all()
    parts = forecasts.loc[:, list(COMPONENTS)]
    actual_sum = parts.sum(axis=1)
    raw = parts[[LEVEL, TREND, SEASON]].sum(axis=1)
    ordered = forecasts.sort_values(["stock_code", "as_of", "lead"])
    weekly = ordered[SEASON].to_numpy().reshape(-1, horizon)
    trend = ordered[TREND].to_numpy().reshape(-1, horizon)
    stats = {
        "max_abs_sum_minus_forecast": float((actual_sum - forecasts["forecast"]).abs().max()),
        "max_abs_raw_reconstruction": float((raw - forecasts["raw_forecast"]).abs().max()),
        "max_abs_week_repeat": float(np.abs(weekly[:, WEEK:] - weekly[:, :-WEEK]).max()),
        "max_abs_week_mean": float(np.abs(weekly.mean(axis=1)).max()),
        "max_abs_trend_second_diff": float(np.abs(np.diff(trend, n=2, axis=1)).max()),
    }
    assert max(stats.values()) < 1e-9
    assert (forecasts["forecast"] >= 0).all()
    stats["floor_share"] = float(forecasts[FLOOR].gt(0).mean())
    return pd.DataFrame([stats])


def quality(forecasts: pd.DataFrame, train: pd.DataFrame):
    # Сезонная MASE с масштабом каждого SKU, рассчитанным только на train.
    scale = train.diff(WEEK, axis=1).abs().mean(axis=1)
    if scale.le(0).any() or not np.isfinite(scale).all():
        raise ValueError("Нулевой или некорректный знаменатель MASE")
    scores = []
    for name, column in ((BASELINE, "baseline_p50"), (NEURAL, "forecast")):
        run = forecasts[["stock_code", "group", "as_of", "lead"]].copy()
        run["model"] = name
        run["MAE"] = (forecasts["actual"] - forecasts[column]).abs()
        run["MASE"] = run["MAE"] / run["stock_code"].map(scale)
        scores.append(run)
    error = pd.concat(scores, ignore_index=True)
    by_sku = error.groupby(["group", "stock_code", "model"], as_index=False)[["MAE", "MASE"]].mean()
    by_lead = error.groupby(["lead", "model"], as_index=False)[["MAE", "MASE"]].mean()
    summary = []
    for group in ("Все товары", *GROUPS):
        sample = error if group == "Все товары" else error.loc[error["group"] == group]
        per_sku = by_sku if group == "Все товары" else by_sku.loc[by_sku["group"] == group]
        wide = per_sku.pivot(index="stock_code", columns="model", values="MASE")
        for name, subset in sample.groupby("model"):
            distribution = wide[name]
            summary.append({
                "group": group, "model": name, "products": len(wide), "n": len(subset),
                "MAE": subset["MAE"].mean(), "MASE": distribution.mean(),
                "SKU_MASE_p10": distribution.quantile(0.10),
                "SKU_MASE_median": distribution.median(),
                "SKU_MASE_p90": distribution.quantile(0.90),
                "share_SKU_better": (distribution < wide.drop(columns=name).iloc[:, 0]).mean(),
            })
    return pd.DataFrame(summary), by_sku, by_lead


def window_table(forecasts, panel, train) -> pd.DataFrame:
    group = forecasts.groupby(["stock_code", "group", "as_of"], sort=False)
    table = group.agg(actual_mean=("actual", "mean"), actual_max=("actual", "max"),
                      positive_days=("actual", lambda s: s.gt(0).sum()), level=(LEVEL, "first"),
                      trend_start=(TREND, "first"), trend_end=(TREND, "last"),
                      weekly_min=(SEASON, "min"), weekly_max=(SEASON, "max"),
                      floor_days=(FLOOR, lambda s: s.gt(0).sum()),
                      forecast_max=("forecast", "max")).reset_index()
    prior_rows = []
    for as_of, part in table.groupby("as_of", sort=False):
        old = panel.loc[part["stock_code"], :as_of].iloc[:, -14:]
        prior_rows.append(pd.DataFrame({
            "stock_code": old.index, "as_of": as_of,
            "previous_mean": old.mean(axis=1).to_numpy(), "previous_positive": old.gt(0).sum(axis=1).to_numpy(),
        }))
    table = table.merge(pd.concat(prior_rows, ignore_index=True),
                        on=["stock_code", "as_of"], validate="one_to_one")
    table["train_positive_p95"] = table["stock_code"].map(train.where(train > 0).quantile(.95, axis=1))
    table["trend_change"] = table["trend_end"] - table["trend_start"]
    table["weekly_range"] = table["weekly_max"] - table["weekly_min"]
    return table


def choose_cases(windows, cohort) -> pd.DataFrame:
    """Примеры для ретроспективной диагностики после расчёта всех ошибок."""
    earliest = windows["as_of"].min()
    sparse = windows.loc[windows["group"] == GROUPS[0]]
    spread = sparse.groupby("stock_code")["positive_days"].agg(["min", "max"])
    eligible = spread.index[spread["min"].eq(0) & spread["max"].gt(0)]
    share = cohort.loc[eligible, "train_active_share"]
    sku = (share - cohort.loc[cohort["group"] == GROUPS[0], "train_active_share"].median()).abs().idxmin()
    sparse = sparse.loc[sparse["stock_code"] == sku]
    zero = sparse.loc[sparse["positive_days"] == 0].iloc[[0]]
    with_sales = sparse.nlargest(1, "positive_days")

    moderate = windows.loc[(windows["group"] == GROUPS[1]) & (windows["as_of"] > earliest)]
    multiple = moderate["actual_max"] / moderate["train_positive_p95"]
    spike = moderate.loc[multiple.ge(3) & moderate["actual_max"].ge(30)]
    spike = spike.loc[[(spike["actual_max"] / spike["train_positive_p95"] - 4).abs().idxmin()]]
    spike_ref = windows.loc[windows["stock_code"].eq(spike.iloc[0]["stock_code"]) & windows["as_of"].eq(earliest)]

    regular = windows.loc[(windows["group"] == GROUPS[2]) & (windows["as_of"] > earliest)
                          & windows["previous_positive"].ge(4) & windows["positive_days"].ge(7)]
    ratio = regular["actual_mean"] / regular["previous_mean"]
    change = regular.loc[ratio.ge(1.5)]
    change = change.loc[[(change["actual_mean"] / change["previous_mean"] - 2.5).abs().idxmin()]]
    change_ref = windows.loc[windows["stock_code"].eq(change.iloc[0]["stock_code"]) & windows["as_of"].eq(earliest)]
    names = ("Окно без продаж", "Окно с продажами", "Ранний срез", "Всплеск",
             "Ранний срез", "Повышение уровня")
    selected = [zero, with_sales, spike_ref, spike, change_ref, change]
    return pd.concat([part.assign(case=name) for part, name in zip(selected, names, strict=True)],
                     ignore_index=True)
