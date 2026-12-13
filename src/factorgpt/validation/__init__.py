"""Statistical validation and causal time splits."""

from .gates import GateResult, bh_fdr, cscv_pbo, deflated_sharpe_ratio, newey_west_gate
from .metrics import performance_summary, rank_ic, summarize_ic
from .splits import Fold, SplitError, WalkForwardSplitter, walk_forward_splits

__all__ = [
    "Fold",
    "GateResult",
    "SplitError",
    "WalkForwardSplitter",
    "bh_fdr",
    "cscv_pbo",
    "deflated_sharpe_ratio",
    "newey_west_gate",
    "performance_summary",
    "rank_ic",
    "summarize_ic",
    "walk_forward_splits",
]
