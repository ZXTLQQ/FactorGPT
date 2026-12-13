"""FactorGPT: auditable factor research without hidden market-data assumptions."""

from .config import ExperimentConfig, load_config
from .experiment import ExperimentResult, run_experiment

__all__ = ["ExperimentConfig", "ExperimentResult", "load_config", "run_experiment"]
__version__ = "2.0.0"
