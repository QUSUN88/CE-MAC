"""Curated CE-MAC open-source subset.

This folder intentionally contains a small, non-runnable code subset that
captures the main ideas of the CE-MAC pipeline: runtime configuration,
non-IID partitioning, pruning/allocation logic, aggregation, and workflow
state definitions.
"""

from .pruning_core import (
    calculate_model_sparsity,
    apply_gentle_nm_pruning,
    apply_standard_nm_pruning,
    allocate_grad_budget,
)
from .aggregation import aggregate_edge_models
from .workflow import AgentState, build_supervisor_graph_stub
