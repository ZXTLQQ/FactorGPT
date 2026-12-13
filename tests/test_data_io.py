from __future__ import annotations

import json
from pathlib import Path

import pytest

from factorgpt.cli import main
from factorgpt.config import DataConfig, ExperimentConfig, PortfolioConfig, SplitConfig
from factorgpt.data import generate_synthetic_data
from factorgpt.data.io import (
    dataframe_fingerprint,
    load_announcements,
    load_bars,
    load_membership,
    read_table,
)
from factorgpt.experiment import run_experiment


def test_file_mode_round_trip_and_end_to_end(tmp_path: Path) -> None:
    dataset = generate_synthetic_data(n_days=60, n_symbols=12, seed=19)
    dataset.bars.to_parquet(tmp_path / "bars.parquet", index=False)
    dataset.announcements.to_csv(tmp_path / "announcements.csv", index=False)
    dataset.membership.to_csv(tmp_path / "membership.csv", index=False)

    bars = load_bars(
        tmp_path / "bars.parquet",
        volume_unit="shares",
        amount_unit="CNY",
        price_adjustment="none",
        vwap_adjustment="none",
    )
    announcements = load_announcements(tmp_path / "announcements.csv")
    membership = load_membership(tmp_path / "membership.csv")
    assert len(bars) == len(dataset.bars)
    assert announcements["symbol"].str.len().eq(9).all()
    assert not membership.empty

    data = DataConfig(
        source="files",
        bars_path=str(tmp_path / "bars.parquet"),
        announcements_path=str(tmp_path / "announcements.csv"),
        membership_path=str(tmp_path / "membership.csv"),
        volume_unit="shares",
        amount_unit="CNY",
        price_adjustment="none",
        vwap_adjustment="none",
    )
    config = ExperimentConfig(
        experiment_id="file_mode",
        factors=("momentum_20_5", "reversal_5"),
        data=data,
        split=SplitConfig(
            train_size=30,
            validation_size=5,
            test_size=5,
            n_splits=1,
            confirmation_size=10,
        ),
        portfolio=PortfolioConfig(
            top_k=2,
            max_weight=0.5,
            industry_cap=0.8,
            min_amount=0.0,
        ),
    )
    result = run_experiment(config, output_dir=tmp_path / "runs")
    assert result.manifest["data"]["synthetic"] is False
    assert result.manifest["data"]["keyed_rows"] > 0
    assert (result.run_dir / "manifest.json").is_file()


def test_csv_symbol_dtype_fingerprint_and_validate_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = generate_synthetic_data(n_days=30, n_symbols=2)
    path = tmp_path / "bars.csv"
    dataset.bars.to_csv(path, index=False)
    bars = read_table(path)
    assert bars["symbol"].str.len().eq(9).all()
    assert dataframe_fingerprint(bars) == dataframe_fingerprint(bars.copy())

    assert (
        main(
            [
                "validate-data",
                "--bars",
                str(path),
                "--volume-unit",
                "shares",
                "--amount-unit",
                "CNY",
                "--price-adjustment",
                "none",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "pass"
    assert report["rows"] == len(dataset.bars)

    compressed = tmp_path / "bars.csv.gz"
    compressed.write_bytes(b"")
    with pytest.raises(ValueError, match=r"only \.parquet and \.csv"):
        read_table(compressed)
