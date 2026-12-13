from __future__ import annotations

import pytest

from factorgpt.backtest import CostModel, TargetWeightPolicy
from factorgpt.config import CostConfig, ExperimentConfig, PortfolioConfig
from factorgpt.llm.client import OpenAICompatibleClient, _NoRedirectHandler


def test_cost_rejects_invalid_values_and_supports_zero_notional() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        CostModel(commission_bps=-1)
    model = CostModel()
    assert model.breakdown(0, "buy").total == 0
    with pytest.raises(ValueError, match="side"):
        model.execution_price(10, "hold")
    with pytest.raises(ValueError, match="price"):
        model.execution_price(0, "buy")


def test_portfolio_and_experiment_config_reject_invalid_ranges() -> None:
    with pytest.raises(ValueError, match="top_k"):
        TargetWeightPolicy(top_k=0)
    with pytest.raises(ValueError, match="one of top_k"):
        TargetWeightPolicy(top_k=None, top_frac=None)
    with pytest.raises(ValueError, match="commission_bps"):
        CostConfig(commission_bps=-1)
    with pytest.raises(ValueError, match="max_participation"):
        PortfolioConfig(max_participation=0)
    with pytest.raises(ValueError, match="initial_cash"):
        PortfolioConfig(initial_cash=0)
    with pytest.raises(ValueError, match="n_trials"):
        ExperimentConfig(n_trials=0)


def test_llm_url_and_redirect_guards() -> None:
    with pytest.raises(ValueError, match="HTTP"):
        OpenAICompatibleClient(base_url="ftp://example.invalid", model="m", provider="p")
    with pytest.raises(ValueError, match="用户信息"):
        OpenAICompatibleClient(
            base_url="https://user:secret@example.invalid/v1", model="m", provider="p"
        )
    handler = _NoRedirectHandler()
    assert handler.redirect_request(None, None, 302, "Found", {}, "https://other.invalid") is None
