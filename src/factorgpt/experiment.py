"""End-to-end causal research workflow with auditable, reusable artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import (
    BacktestEngine,
    BacktestResult,
    CostModel,
    TargetWeightPolicy,
    build_target_weights,
)
from .config import ExperimentConfig
from .data import (
    generate_synthetic_data,
    interval_membership,
    point_in_time,
    validate_bars,
)
from .data.io import (
    dataframe_fingerprint,
    load_announcements,
    load_bars,
    load_membership,
    write_json,
)
from .factors import get_factor
from .factors.preprocess import preprocess_factor, winsorize_mad, zscore
from .labels import cross_sectional_rank_label, forward_returns
from .utils import sanitize_json
from .validation.gates import cscv_pbo, deflated_sharpe_ratio, newey_west_gate
from .validation.metrics import performance_summary, rank_ic, summarize_ic
from .validation.splits import walk_forward_splits

VERSION = "2.0.0"


@dataclass(frozen=True)
class DatasetBundle:
    bars: pd.DataFrame
    announcements: pd.DataFrame
    membership: pd.DataFrame
    synthetic: bool


@dataclass(frozen=True)
class ExperimentResult:
    run_dir: Path
    metrics: dict[str, Any]
    manifest: dict[str, Any]


def _load_dataset(config: ExperimentConfig) -> DatasetBundle:
    data = config.data
    if data.source == "synthetic":
        dataset = generate_synthetic_data(
            start=data.start,
            n_days=data.n_days,
            n_symbols=data.n_symbols,
            seed=data.seed,
        )
        return DatasetBundle(
            dataset.bars, dataset.announcements, dataset.membership, synthetic=True
        )
    bars = load_bars(
        data.bars_path or "",
        volume_unit=data.volume_unit,
        amount_unit=data.amount_unit,
        price_adjustment=data.price_adjustment,
        vwap_adjustment=data.vwap_adjustment,
    )
    return DatasetBundle(
        bars=bars,
        announcements=load_announcements(data.announcements_path or ""),
        membership=load_membership(data.membership_path or ""),
        synthetic=False,
    )


def _dated_universe(bundle: DatasetBundle) -> pd.DataFrame:
    bars = bundle.bars
    members = interval_membership(bundle.membership, pd.DatetimeIndex(bars["date"].unique()))
    keyed = bars.merge(members, on=["date", "symbol"], how="inner", validate="one_to_one")
    keyed.attrs = dict(bars.attrs)
    keyed = keyed.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)
    validate_bars(keyed)
    if keyed.empty:
        raise ValueError("point-in-time universe is empty")
    return keyed


def _feature_matrix(
    config: ExperimentConfig, bundle: DatasetBundle
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = _dated_universe(bundle)
    base_index = pd.MultiIndex.from_frame(bars[["date", "symbol"]])
    pit = point_in_time(bundle.announcements, pd.DatetimeIndex(bars["date"].unique()), lag=1)
    columns: list[pd.Series] = []
    has_covariates = {"industry", "market_cap"}.issubset(bars.columns)
    for name in config.factors:
        factor = get_factor(name)
        raw = factor.compute(bars, pit=pit) if name == "quality_roe" else factor.compute(bars)
        raw = raw.reindex(base_index)
        raw.name = name
        if has_covariates:
            processed = preprocess_factor(raw, bars[["date", "symbol", "industry", "market_cap"]])
            neutralization = "daily_industry_and_log_market_cap"
        else:
            processed = zscore(winsorize_mad(raw))
            neutralization = "skipped_missing_daily_industry_or_market_cap"
        processed.name = name
        columns.append(processed)
    features = pd.concat(columns, axis=1).reindex(base_index)
    features.columns = list(config.factors)
    features.attrs["neutralization"] = neutralization
    return bars, features


def _new_model(config: ExperimentConfig) -> Any:
    options = dict(config.model.options)
    if "seed" in options:
        raise ValueError("set model.seed, not model.options.seed")
    if config.model.kind == "ridge":
        from .models import RidgeBaseline

        return RidgeBaseline(seed=config.model.seed, **options)
    if config.model.kind == "hist_gradient_boosting":
        from .models import HistGradientBoostingBaseline

        return HistGradientBoostingBaseline(seed=config.model.seed, **options)
    from .models.sequence import GRUConfig, GRURegressor

    device = str(options.pop("device", "cpu"))
    gru_config = GRUConfig(seed=config.model.seed, **options)
    return GRURegressor(gru_config, device=device)


def _fit_predict(
    config: ExperimentConfig,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    train_dates: tuple[pd.Timestamp, ...],
    predict_dates: tuple[pd.Timestamp, ...],
    validation_dates: tuple[pd.Timestamp, ...] = (),
) -> tuple[pd.Series, Any]:
    if not train_dates or not predict_dates:
        raise ValueError("training and prediction dates must be non-empty")
    model = _new_model(config)
    if config.model.kind == "gru":
        X = features.reset_index(drop=False)
        y = target.reset_index(drop=True)
        model.fit(
            X,
            y,
            train_start=train_dates[0],
            train_end=train_dates[-1],
            validation_start=validation_dates[0] if validation_dates else None,
            validation_end=validation_dates[-1] if validation_dates else None,
            train_dates=train_dates,
            validation_dates=validation_dates or None,
        )
        raw_prediction = model.predict(X, start=predict_dates[0], end=predict_dates[-1])
        keys = X.loc[raw_prediction.index, ["date", "symbol"]]
        prediction = pd.Series(
            raw_prediction.to_numpy(),
            index=pd.MultiIndex.from_frame(keys),
            name="prediction",
        ).sort_index()
    else:
        train_mask = features.index.get_level_values("date").isin(train_dates) & target.notna()
        predict_mask = features.index.get_level_values("date").isin(predict_dates)
        if not train_mask.any() or not predict_mask.any():
            raise ValueError("no usable train/predict rows in fold")
        model.fit(features.loc[train_mask], target.loc[train_mask])
        prediction = model.predict(features.loc[predict_mask]).sort_index()
    return prediction, model


def _fold_ic(prediction: pd.Series, labels: pd.Series) -> dict[str, Any]:
    return summarize_ic(rank_ic(prediction, labels))


def _save_model(model: Any, run_dir: Path, kind: str) -> str:
    if kind == "gru":
        destination = run_dir / "model"
        model.save(destination)
        return "model"
    destination = run_dir / "model.joblib"
    model.save(destination)
    return "model.joblib"


def _backtest(
    config: ExperimentConfig,
    bars: pd.DataFrame,
    signals: pd.Series,
) -> BacktestResult:
    portfolio = config.portfolio
    policy = TargetWeightPolicy(
        top_k=portfolio.top_k,
        max_weight=portfolio.max_weight,
        industry_cap=portfolio.industry_cap,
        min_amount=portfolio.min_amount,
        execution_lag=config.split.execution_lag,
    )
    targets = build_target_weights(
        signals,
        bars,
        top_k=policy.top_k,
        top_frac=policy.top_frac,
        max_weight=policy.max_weight,
        industry_cap=policy.industry_cap,
        min_amount=policy.min_amount,
        execution_lag=policy.execution_lag,
        exclude_st=policy.exclude_st,
    )
    if targets.empty:
        raise ValueError("no executable target weights in evaluation period")
    active_dates = pd.DatetimeIndex(targets.index)
    active_bars = bars.loc[bars["date"].between(active_dates.min(), active_dates.max())].copy()
    active_bars.attrs = dict(bars.attrs)
    engine = BacktestEngine(
        cost_model=CostModel(**config.costs.__dict__),
        initial_cash=portfolio.initial_cash,
        max_participation=portfolio.max_participation,
    )
    return engine.run(active_bars, targets)


def _combine_fold_backtests(results: list[BacktestResult]) -> BacktestResult:
    """Compound only fold-test execution windows; never hold across fold gaps."""

    if not results:
        raise ValueError("at least one fold backtest is required")
    daily = pd.concat(
        [result.daily.assign(fold_id=fold_id) for fold_id, result in enumerate(results)]
    ).sort_index()
    if daily.index.has_duplicates:
        raise RuntimeError("fold execution windows overlap")
    daily["net_value"] = (1.0 + daily["net_return"]).cumprod()
    daily["nav"] = daily["net_value"]
    daily["gross_nav"] = (1.0 + daily["gross_return"]).cumprod()
    peaks = np.maximum.accumulate(np.concatenate(([1.0], daily["net_value"].to_numpy())))[1:]
    daily["drawdown"] = daily["net_value"].to_numpy() / peaks - 1.0
    annualization = int(results[0].assumptions["annualization"])
    net = performance_summary(daily["net_return"], periods_per_year=annualization)
    gross = performance_summary(daily["gross_return"], periods_per_year=annualization)
    net["n_obs"] = len(daily)
    gross["n_obs"] = len(daily)
    trades = pd.concat(
        [result.trades.assign(fold_id=fold_id) for fold_id, result in enumerate(results)]
    )
    metrics = {
        "net": net,
        "gross": gross,
        "total_fees": float(sum(result.metrics["total_fees"] for result in results)),
        "total_slippage": float(sum(result.metrics["total_slippage"] for result in results)),
        "total_cost": float(sum(result.metrics["total_cost"] for result in results)),
        "total_turnover": float(sum(result.metrics["total_turnover"] for result in results)),
        "total_unfilled_notional": float(
            sum(result.metrics["total_unfilled_notional"] for result in results)
        ),
    }
    assumptions = dict(results[0].assumptions)
    assumptions["fold_isolation"] = (
        "each fold starts with initial cash; only test execution windows are compounded; "
        "validation, purge, embargo and inter-fold gaps are excluded"
    )
    return BacktestResult(daily=daily, trades=trades, metrics=metrics, assumptions=assumptions)


def _benchmark_returns(bars: pd.DataFrame) -> pd.Series:
    frame = bars[["date", "symbol", "close"]].sort_values(["symbol", "date"]).copy()
    frame["return"] = frame.groupby("symbol", sort=False)["close"].pct_change(fill_method=None)
    result = frame.groupby("date")["return"].mean().rename("benchmark_return")
    result.index = pd.DatetimeIndex(result.index)
    return result


def _enrich_backtest(result: BacktestResult, benchmark: pd.Series) -> None:
    aligned = benchmark.reindex(result.daily.index)
    result.daily["benchmark_return"] = aligned
    result.daily["active_return"] = result.daily["net_return"] - aligned
    annualization = int(result.assumptions["annualization"])
    for regime in ("net", "gross"):
        returns = result.daily[f"{regime}_return"]
        joined = pd.concat([returns, aligned], axis=1, join="inner").dropna()
        if len(joined) >= 2:
            active = joined.iloc[:, 0] - joined.iloc[:, 1]
            dispersion = float(active.std(ddof=1))
            result.metrics[regime]["information_ratio"] = (
                float(active.mean() / dispersion * np.sqrt(annualization))
                if dispersion > 0
                else None
            )
    result.assumptions["terminal_liquidation"] = "not forced; final holdings are marked at close"
    result.assumptions["benchmark"] = (
        "daily equal-weight PIT-universe close return, without transaction costs"
    )
    result.metrics["net"]["n_obs"] = len(result.daily)
    result.metrics["gross"]["n_obs"] = len(result.daily)
    if len(result.daily) < 60:
        result.assumptions["short_sample_warning"] = (
            "fewer than 60 return observations; annualized metrics are unstable and descriptive only"
        )


def _gate_payload(
    backtest: BacktestResult,
    prediction: pd.Series,
    labels: pd.Series,
    *,
    n_trials: int,
) -> dict[str, Any]:
    rank_values = rank_ic(prediction, labels)
    nw = newey_west_gate(rank_values, min_obs=5)
    dsr = deflated_sharpe_ratio(backtest.daily["net_return"], n_trials=n_trials, min_obs=5)
    pbo = cscv_pbo(backtest.daily[["net_return"]], n_blocks=2)
    return sanitize_json(
        {
            "newey_west_rank_ic": nw,
            "deflated_sharpe": dsr,
            "cscv_pbo": pbo,
            "interpretation": "gates are diagnostics, not proof of investability; one model has no PBO distribution",
        }
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_hashes(run_dir: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path != run_dir / "manifest.json":
            result[path.relative_to(run_dir).as_posix()] = _file_sha256(path)
    return result


def _write_report(run_dir: Path, config: ExperimentConfig, metrics: dict[str, Any]) -> None:
    confirmation = metrics["confirmation"]
    net = confirmation["backtest"]["net"]
    lines = [
        f"# FactorGPT experiment: {config.experiment_id}",
        "",
        "> This report is research evidence, not an investment recommendation. Synthetic runs are not market performance.",
        "",
        "## Untouched confirmation period",
        "",
        f"- Return observations: {net.get('n_obs', 0)}",
        "- Short-sample annualized values are descriptive only when observations < 60.",
        f"- RankIC mean: {confirmation['rank_ic']['mean']}",
        f"- Annualized RankICIR: {confirmation['rank_ic']['icir']}",
        f"- Net annual return: {net['annual_return']}",
        f"- Net Sharpe: {net['sharpe']}",
        f"- Net maximum drawdown: {net['max_drawdown']}",
        f"- Total transaction cost: {confirmation['backtest']['total_cost']}",
        f"- Unfilled notional: {confirmation['backtest']['total_unfilled_notional']}",
        "",
        "Exact metrics, nulls, gates and execution assumptions are in `metrics.json`; no NaN is serialized as a number.",
        "",
    ]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_experiment(
    config: ExperimentConfig,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> ExperimentResult:
    """Train, evaluate once on confirmation data, backtest and persist evidence."""

    np.random.seed(config.seed)
    bundle = _load_dataset(config)
    bars, features = _feature_matrix(config, bundle)
    dates = pd.DatetimeIndex(bars["date"].unique()).sort_values()
    raw_labels = forward_returns(
        bars,
        horizon=config.split.horizon,
        execution_lag=config.split.execution_lag,
        trading_dates=dates,
    ).reindex(features.index)
    target = cross_sectional_rank_label(raw_labels)
    folds = walk_forward_splits(
        dates,
        train_size=config.split.train_size,
        validation_size=config.split.validation_size,
        test_size=config.split.test_size,
        n_splits=config.split.n_splits,
        step=config.split.step,
        expanding=config.split.expanding,
        execution_lag=config.split.execution_lag,
        horizon=config.split.horizon,
        embargo=config.split.embargo,
        confirmation_size=config.split.confirmation_size,
    )
    confirmation_dates = folds[-1].confirmation_dates
    if not confirmation_dates:
        raise ValueError("an untouched confirmation period is mandatory")

    fold_results: list[dict[str, Any]] = []
    fold_backtests: list[BacktestResult] = []
    oos_predictions: list[pd.Series] = []
    for fold in folds:
        prediction, model = _fit_predict(
            config,
            features,
            target,
            train_dates=fold.train_dates,
            validation_dates=fold.validation_dates,
            predict_dates=fold.test_dates,
        )
        oos_predictions.append(prediction)
        fold_backtest = _backtest(config, bars, prediction)
        fold_backtests.append(fold_backtest)
        fold_results.append(
            {
                "fold_id": fold.fold_id,
                "rank_ic": _fold_ic(prediction, raw_labels),
                "backtest": fold_backtest.metrics,
                "model_metadata": model.metadata.to_dict(),
            }
        )
    oos_prediction = pd.concat(oos_predictions).sort_index()
    if oos_prediction.index.has_duplicates:
        raise RuntimeError("walk-forward test predictions overlap")

    purge_length = config.split.execution_lag + config.split.horizon
    final_train_dates = tuple(dates[dates < confirmation_dates[0]][:-purge_length])
    confirmation_prediction, final_model = _fit_predict(
        config,
        features,
        target,
        train_dates=final_train_dates,
        predict_dates=confirmation_dates,
    )
    oos_backtest = _combine_fold_backtests(fold_backtests)
    confirmation_backtest = _backtest(config, bars, confirmation_prediction)
    benchmark = _benchmark_returns(bars)
    _enrich_backtest(oos_backtest, benchmark)
    _enrich_backtest(confirmation_backtest, benchmark)
    metrics = {
        "walk_forward": {
            "folds": fold_results,
            "rank_ic": _fold_ic(oos_prediction, raw_labels),
            "backtest": {**oos_backtest.metrics, "assumptions": oos_backtest.assumptions},
        },
        "confirmation": {
            "rank_ic": _fold_ic(confirmation_prediction, raw_labels),
            "backtest": {
                **confirmation_backtest.metrics,
                "assumptions": confirmation_backtest.assumptions,
            },
            "gates": _gate_payload(
                confirmation_backtest,
                confirmation_prediction,
                raw_labels,
                n_trials=config.n_trials,
            ),
            "n_trials": config.n_trials,
        },
    }

    root = Path(output_dir or config.output_dir).resolve()
    run_dir = (root / config.experiment_id).resolve()
    if run_dir.parent != root:
        raise ValueError("run directory must be a direct child of output_dir")
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory exists: {run_dir}; use overwrite explicitly")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)

    _save_model(final_model, run_dir, config.model.kind)
    predictions = pd.concat(
        [
            oos_prediction.rename("prediction").reset_index().assign(sample="walk_forward"),
            confirmation_prediction.rename("prediction")
            .reset_index()
            .assign(sample="confirmation"),
        ],
        ignore_index=True,
    )
    predictions.to_parquet(run_dir / "predictions.parquet", index=False)
    oos_backtest.daily.to_csv(run_dir / "walk_forward_daily.csv")
    confirmation_backtest.daily.to_csv(run_dir / "confirmation_daily.csv")
    confirmation_backtest.trades.reset_index().to_csv(
        run_dir / "confirmation_trades.csv", index=False
    )
    effective_config = config.to_dict()
    effective_config["output_dir"] = str(root)
    write_json(run_dir / "config.json", effective_config)
    write_json(run_dir / "folds.json", [fold.to_dict() for fold in folds])
    write_json(run_dir / "metrics.json", metrics)
    _write_report(run_dir, config, metrics)
    config_hash = hashlib.sha256(
        json.dumps(effective_config, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema_version": 1,
        "factorgpt_version": VERSION,
        "experiment_id": config.experiment_id,
        "run_dir": str(run_dir),
        "config_sha256": config_hash,
        "preprocessing": {"neutralization": features.attrs["neutralization"]},
        "data": {
            "synthetic": bundle.synthetic,
            "bars_sha256": dataframe_fingerprint(bundle.bars),
            "announcements_sha256": dataframe_fingerprint(bundle.announcements),
            "membership_sha256": dataframe_fingerprint(bundle.membership),
            "raw_rows": len(bundle.bars),
            "keyed_rows": len(bars),
            "start": dates.min(),
            "end": dates.max(),
        },
        "model": final_model.metadata.to_dict(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": os.getenv("GITHUB_SHA"),
        "artifacts": _artifact_hashes(run_dir),
    }
    write_json(run_dir / "manifest.json", manifest)
    return ExperimentResult(run_dir=run_dir, metrics=metrics, manifest=manifest)


__all__ = ["ExperimentResult", "run_experiment"]
