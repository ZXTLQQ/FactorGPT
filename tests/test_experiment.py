from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from factorgpt.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    PortfolioConfig,
    SplitConfig,
    config_from_dict,
)
from factorgpt.data import generate_synthetic_data
from factorgpt.experiment import DatasetBundle, _feature_matrix, run_experiment


def small_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="integration",
        factors=("momentum_20_5", "reversal_5", "quality_roe"),
        data=DataConfig(n_days=120, n_symbols=12, seed=11),
        split=SplitConfig(
            train_size=45,
            validation_size=10,
            test_size=10,
            n_splits=2,
            confirmation_size=20,
            embargo=1,
        ),
        portfolio=PortfolioConfig(
            top_k=3,
            max_weight=0.4,
            industry_cap=0.7,
            min_amount=0.0,
        ),
    )


def test_experiment_writes_strict_auditable_artifacts(tmp_path: Path) -> None:
    config = small_config()
    result = run_experiment(config, output_dir=tmp_path)
    run_dir = result.run_dir
    assert result.manifest["data"]["synthetic"] is True
    assert result.manifest["model"]["is_trained"] is True
    assert result.metrics["confirmation"]["gates"]["cscv_pbo"]["status"] == "insufficient"

    metrics_text = (run_dir / "metrics.json").read_text(encoding="utf-8")
    json.loads(metrics_text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    predictions = pd.read_parquet(run_dir / "predictions.parquet")
    assert set(predictions["sample"]) == {"walk_forward", "confirmation"}
    assert not predictions.duplicated(["sample", "date", "symbol"]).any()
    walk_forward_daily = pd.read_csv(run_dir / "walk_forward_daily.csv")
    assert len(walk_forward_daily) == config.split.n_splits * config.split.test_size
    assert walk_forward_daily["fold_id"].nunique() == config.split.n_splits
    assert result.metrics["walk_forward"]["backtest"]["net"]["n_obs"] == len(walk_forward_daily)

    folds = json.loads((run_dir / "folds.json").read_text(encoding="utf-8"))
    confirmation = set(folds[-1]["confirmation_dates"])
    assert confirmation
    for fold in folds:
        assert confirmation.isdisjoint(fold["train_dates"])
        assert confirmation.isdisjoint(fold["validation_dates"])
        assert confirmation.isdisjoint(fold["test_dates"])

    artifacts = result.manifest["artifacts"]
    assert len(artifacts) == 9
    for relative, expected in artifacts.items():
        actual = hashlib.sha256((run_dir / relative).read_bytes()).hexdigest()
        assert actual == expected

    with pytest.raises(FileExistsError):
        run_experiment(config, output_dir=tmp_path)


def test_config_rejects_unknown_fields_and_incomplete_file_source() -> None:
    with pytest.raises(ValueError, match="unknown configuration"):
        config_from_dict({"unknown": True})
    with pytest.raises(ValueError, match="file data requires"):
        DataConfig(source="files")


@pytest.mark.parametrize("unsafe", ["..", "../victim", "/victim", "C:/victim"])
def test_experiment_id_rejects_path_traversal(unsafe: str) -> None:
    with pytest.raises(ValueError, match="safe filename"):
        ExperimentConfig(experiment_id=unsafe)


def test_file_mode_requires_explicit_units() -> None:
    with pytest.raises(ValueError, match="explicit units"):
        DataConfig(
            source="files",
            bars_path="bars.parquet",
            announcements_path="announcements.parquet",
            membership_path="membership.parquet",
        )


def test_missing_daily_covariates_skip_neutralization_explicitly() -> None:
    dataset = generate_synthetic_data(n_days=40, n_symbols=8)
    bars = dataset.bars.drop(columns=["industry", "market_cap"])
    bundle = DatasetBundle(bars, dataset.announcements, dataset.membership, synthetic=True)
    _, features = _feature_matrix(ExperimentConfig(factors=("momentum_20_5",)), bundle)
    assert features.attrs["neutralization"] == "skipped_missing_daily_industry_or_market_cap"


def test_gru_end_to_end_writes_real_training_artifacts(tmp_path: Path) -> None:
    base = small_config()
    config = replace(
        base,
        experiment_id="gru_integration",
        factors=("momentum_20_5", "reversal_5"),
        split=replace(base.split, n_splits=1),
        model=ModelConfig(
            kind="gru",
            options={
                "lookback": 5,
                "hidden_size": 4,
                "batch_size": 16,
                "max_epochs": 1,
                "patience": 0,
            },
        ),
    )
    result = run_experiment(config, output_dir=tmp_path)
    history = json.loads((result.run_dir / "model" / "history.json").read_text())
    assert len(history) == 1
    assert result.manifest["model"]["n_samples"] > 0
    predictions = pd.read_parquet(result.run_dir / "predictions.parquet")
    assert predictions["prediction"].notna().all()
    assert (result.run_dir / "model" / "state.pt").is_file()
