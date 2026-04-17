from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AgentState:
    """Curated CE-MAC workflow state.

    This is a simplified snapshot of the multi-agent state carried through the
    supervisor/update/evaluate loop in the original project.
    """

    context: Dict[str, Any]
    tool_sequence: List[str]
    current_tool_index: int = 0
    current_edge_index: int = 0
    total_edges: int = 0
    processed_edges: List[int] = field(default_factory=list)
    evaluate_model_key: Optional[str] = None
    evaluate_stats_key: Optional[str] = None
    current_round: int = 0
    total_rounds: int = 0
    decision_history: List[str] = field(default_factory=list)
    supervisor_call_count: int = 0
    last_progress_state: Optional[str] = None
    pending_params: Dict[str, Any] = field(default_factory=dict)


def build_supervisor_graph_stub() -> Dict[str, List[str]]:
    """A non-runnable graph sketch of the CE-MAC agent workflow.

    The original system uses LangGraph nodes. This stub intentionally keeps only
    the topology of the workflow for open-source illustration.
    """
    return {
        "supervisor": ["update_agent", "evaluate_agent", "__end__"],
        "update_agent": ["supervisor"],
        "evaluate_agent": ["supervisor"],
        "chat_agent": ["supervisor"],
    }
