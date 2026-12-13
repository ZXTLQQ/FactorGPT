"""PyTorch 因果窗口与 GRU 一轮训练/存档测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

torch = pytest.importorskip("torch", reason="可选 PyTorch 未安装")

from factorgpt.models.base import NotFittedError  # noqa: E402
from factorgpt.models.sequence import (  # noqa: E402
    CausalWindowDataset,
    GRUConfig,
    GRURegressor,
)


def _panel(periods: int = 6) -> tuple[pd.DataFrame, pd.Series]:
    rows: list[dict[str, object]] = []
    dates = pd.date_range("2024-01-01", periods=periods, freq="D")
    for symbol in ("A", "B"):
        for position, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "f1": float(position),
                    "f2": float(position % 3),
                }
            )
    X = pd.DataFrame(rows, index=pd.Index([f"r{i}" for i in range(len(rows))]))
    y = pd.Series(0.25 * X["f1"] - 0.1 * X["f2"], index=X.index, name="external_target")
    return X, y


def test_causal_window_ignores_future_perturbation_and_masks_missing() -> None:
    X, y = _panel()
    X.loc["r1", "f1"] = np.nan
    dataset = CausalWindowDataset(X, y, lookback=3)
    changed = X.copy()
    changed.loc[changed["date"] > pd.Timestamp("2024-01-03"), "f1"] = 999999.0
    changed_dataset = CausalWindowDataset(changed, y, lookback=3)
    first = dataset[0]
    changed_first = changed_dataset[0]
    torch.testing.assert_close(first["features"], changed_first["features"])
    torch.testing.assert_close(first["mask"], changed_first["mask"])
    assert first["position"] == 2
    assert first["features"].shape == (3, 2)
    assert first["mask"][1, 0].item() == 0.0
    assert first["features"][1, 0].item() == 0.0
    assert dataset.dates[0] == pd.Timestamp("2024-01-03")


def test_one_epoch_fit_predict_save_load_with_external_dates(tmp_path: Path) -> None:
    X, y = _panel()
    config = GRUConfig(
        lookback=3,
        hidden_size=4,
        batch_size=2,
        max_epochs=1,
        patience=0,
        learning_rate=0.005,
        seed=13,
        model_version="gru-test",
    )
    model = GRURegressor(config)
    with pytest.raises(NotFittedError):
        model.predict(X)
    model.fit(
        X,
        y,
        train_start="2024-01-01",
        train_end="2024-01-04",
        validation_start="2024-01-05",
        validation_end="2024-01-06",
    )
    assert model.metadata.is_trained
    assert model.metadata.n_samples == 4
    assert model.metadata.feature_names == ("f1", "f2")
    assert model.metadata.seed == 13
    assert model.metadata.training_started_at and model.metadata.training_finished_at
    assert model.training_history == [
        {
            "epoch": 1,
            "train_loss": model.training_history[0]["train_loss"],
            "validation_loss": model.training_history[0]["validation_loss"],
        }
    ]
    assert model.normalizer is not None
    np.testing.assert_allclose(model.normalizer.mean, [1.5, 0.75])
    prediction = model.predict(X)
    assert len(prediction) == 8
    assert set(prediction.index) == set(X.index[2:6]) | set(X.index[8:12])

    destination = tmp_path / "gru"
    model.save(destination)
    assert {path.name for path in destination.iterdir()} == {
        "config.json",
        "history.json",
        "metadata.json",
        "normalization.json",
        "state.pt",
    }
    restored = GRURegressor.load(destination)
    np.testing.assert_allclose(restored.predict(X), prediction, rtol=0, atol=1e-7)
    assert restored.config == config
    assert restored.metadata.to_dict() == model.metadata.to_dict()


def test_validation_dates_are_not_randomly_inferred() -> None:
    X, y = _panel()
    model = GRURegressor(GRUConfig(lookback=2, hidden_size=2, max_epochs=1))
    with pytest.raises(ValueError, match="同时提供"):
        model.fit(
            X, y, train_start="2024-01-01", train_end="2024-01-03", validation_start="2024-01-04"
        )
    with pytest.raises(ValueError, match="晚于训练区间"):
        model.fit(
            X,
            y,
            train_start="2024-01-01",
            train_end="2024-01-04",
            validation_start="2024-01-03",
            validation_end="2024-01-06",
        )


def test_exact_sample_dates_exclude_internal_embargo() -> None:
    X, y = _panel()
    allowed = pd.to_datetime(["2024-01-02", "2024-01-04"])
    dataset = CausalWindowDataset(
        X,
        y,
        lookback=2,
        start="2024-01-01",
        end="2024-01-04",
        sample_dates=allowed,
    )
    assert set(dataset.dates) == set(allowed)
    assert len(dataset) == 4

    model = GRURegressor(GRUConfig(lookback=1, hidden_size=2, max_epochs=1))
    model.fit(
        X,
        y,
        train_start="2024-01-01",
        train_end="2024-01-04",
        train_dates=pd.to_datetime(["2024-01-01", "2024-01-02"]),
    )
    assert model.normalizer is not None
    np.testing.assert_allclose(model.normalizer.mean, [0.5, 0.5])
    assert model.metadata.n_samples == 4
