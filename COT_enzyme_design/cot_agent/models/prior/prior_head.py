from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.schemas.state import StructureObject
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec


class PriorHead:
    """Placeholder biological-prior head for `Z -> E` inference."""

    def __init__(self, backends: dict[str, Any] | None = None) -> None:
        self.backends = backends or {}

    def infer(
        self,
        task_spec: TaskSpec,
        action_spec: dict[str, Any] | None = None,
    ) -> list[StructureObject]:
        del action_spec
        if "gold_state" not in self.backends:
            raise NotImplementedError("No prior backend is registered yet.")
        return self.backends["gold_state"].propose_states(task_spec, "E", memory=None)
