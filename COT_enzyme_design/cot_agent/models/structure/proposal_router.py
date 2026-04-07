from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.schemas.state import StructureObject
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec


class ProposalRouter:
    """Placeholder router for future slot-aware structure generation backends."""

    def __init__(self, backends: dict[str, Any] | None = None) -> None:
        self.backends = backends or {}

    def propose(
        self,
        slot: str,
        task_spec: TaskSpec,
        action_spec: dict[str, Any],
    ) -> list[StructureObject]:
        if "gold_state" not in self.backends:
            raise NotImplementedError("No structure proposal backend is registered yet.")
        return [self.backends["gold_state"].load_state(task_spec, slot)]

