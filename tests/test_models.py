"""sklearn 基线、元数据、序列化和漂移工具的离线测试。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

from factorgpt.models.base import NotFittedError  # noqa: E402
from factorgpt.models.baselines import (  # noqa: E402
    HistGradientBoostingBaseline,
    RidgeBaseline,
)
from factorgpt.models.drift import (  # noqa: E402
    DDG_DA_STATUS,
    rolling_retrain_plan,
    time_decay_weights,
)


def test_untrained_models_never_emit_random_predictions() -> None:
    X = pd.DataFrame({"x": [1.0]})
    for model in (RidgeBaseline(), HistGradientBoostingBaseline(max_iter=5)):
        assert model.metadata.is_trained is False
        assert model.metadata.n_samples == 0
        with pytest.raises(NotFittedError):
            model.predict(X)
        with pytest.raises(NotFittedError):
            model.save("unused.joblib")


def test_ridge_learns_simple_relationship_and_records_metadata() -> None:
    index = pd.Index([f"row-{i}" for i in range(80)])
    x = np.linspace(-2.0, 2.0, 80)
    z = np.linspace(1.0, 3.0, 80)
    X = pd.DataFrame({"x": x, "z": z}, index=index)
    y = pd.Series(4.0 * x - 0.5 * z + 2.0, index=index)
    model = RidgeBaseline(alpha=0.01, seed=7, model_version="ridge-test")
    returned = model.fit(X, y)
    assert returned is model
    prediction = model.predict(X.iloc[::-1])
    assert prediction.index.equals(X.iloc[::-1].index)
    assert np.max(np.abs(prediction.to_numpy() - y.iloc[::-1].to_numpy())) < 0.08
    metadata = model.metadata
    assert metadata.n_samples == 80
    assert metadata.feature_names == ("x", "z")
    assert metadata.seed == 7
    assert metadata.model_version == "ridge-test"
    assert metadata.training_started_at and metadata.training_finished_at
    assert metadata.is_trained


def test_preprocessor_is_not_refitted_by_test_data() -> None:
    X = pd.DataFrame({"x": [0.0, 1.0, np.nan, 3.0], "z": [2.0, 2.0, 2.0, 2.0]})
    y = pd.Series([0.0, 1.0, 1.0, 3.0])
    model = RidgeBaseline(alpha=0.1).fit(X, y)
    assert model.preprocessor is not None
    imputer = model.preprocessor.named_steps["imputer"]
    before = imputer.statistics_.copy()
    test = pd.DataFrame({"x": [np.inf, 1000000.0], "z": [-99999.0, 99999.0]})
    model.predict(test)
    model.predict(pd.DataFrame({"x": [-1000000.0], "z": [1000000.0]}))
    np.testing.assert_array_equal(imputer.statistics_, before)
    assert before[0] == 1.0


def test_hist_gradient_boosting_fit_save_load_and_missing_values(tmp_path: Path) -> None:
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0, np.nan]})
    y = pd.Series([0.0, 1.0, 4.0, 9.0, 16.0, 25.0])
    model = HistGradientBoostingBaseline(max_iter=30, max_leaf_nodes=7, seed=11)
    model.fit(X, y)
    path = tmp_path / "hist.joblib"
    model.save(path)
    restored = HistGradientBoostingBaseline.load(path)
    test = pd.DataFrame({"x": [2.0, np.nan]}, index=pd.Index(["a", "b"]))
    prediction = restored.predict(test)
    assert prediction.index.tolist() == ["a", "b"]
    np.testing.assert_allclose(prediction, model.predict(test))
    assert restored.metadata.seed == 11
    assert restored.metadata.is_trained


def test_rolling_retraining_and_decay_are_causal() -> None:
    dates = pd.date_range("2024-01-01", periods=7, freq="D")
    plan = rolling_retrain_plan(dates, train_periods=3, retrain_every=2)
    assert len(plan) == 2
    for window in plan:
        assert window.train_end < window.inference_start
        assert window.inference_start <= window.inference_end
    weights = time_decay_weights(
        pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]),
        half_life=2,
        index=pd.Index(["old", "middle", "new"]),
    )
    np.testing.assert_allclose(weights, [0.25, 0.5, 1.0])
    assert weights.index.tolist() == ["old", "middle", "new"]
    assert DDG_DA_STATUS.implemented is False
    assert "不生成未来分布" in DDG_DA_STATUS.description


def test_baselines_do_not_import_torch_and_sequence_error_is_clear() -> None:
    code = f"""
import builtins
import sys
sys.path.insert(0, {str(_SRC)!r})
real_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise ImportError('torch intentionally blocked')
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocked
from factorgpt.models import RidgeBaseline
assert RidgeBaseline is not None
try:
    import factorgpt.models.sequence
except ImportError as exc:
    assert 'PyTorch' in str(exc)
    assert 'optional extra' in str(exc)
else:
    raise AssertionError('sequence import should fail without torch')
"""
    result = subprocess.run(  # noqa: S603 - fixed interpreter and constant test source
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
