"""Public factor protocol, built-ins and cross-sectional preprocessing APIs."""

from .base import (
    Factor,
    FactorRegistry,
    FactorSpec,
    FunctionalFactor,
    registry,
    validate_factor_series,
)
from .library import (
    BUILTIN_FACTORS,
    amihud_20,
    factor_catalog,
    get_factor,
    momentum_20_5,
    quality_roe,
    reversal_5,
    volatility_20,
)
from .preprocess import (
    cross_sectional_zscore,
    industry_size_neutralize,
    mad_winsorize,
    neutralize,
    preprocess_factor,
    winsorize_mad,
    zscore,
)

__all__ = [
    "BUILTIN_FACTORS",
    "Factor",
    "FactorRegistry",
    "FactorSpec",
    "FunctionalFactor",
    "amihud_20",
    "cross_sectional_zscore",
    "factor_catalog",
    "get_factor",
    "industry_size_neutralize",
    "mad_winsorize",
    "momentum_20_5",
    "neutralize",
    "preprocess_factor",
    "quality_roe",
    "registry",
    "reversal_5",
    "validate_factor_series",
    "volatility_20",
    "winsorize_mad",
    "zscore",
]
