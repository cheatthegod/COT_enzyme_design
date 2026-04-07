from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.actions.base import ActionResult
from COT_enzyme_design.cot_agent.memory.design_memory import DesignMemory
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec


class PlanConstraintsAction:
    name = "plan_constraints"

    def run(
        self,
        task_spec: TaskSpec,
        memory: DesignMemory,
        action_spec: dict[str, Any],
        backends: dict[str, Any],
        artifact_store: Any,
    ) -> ActionResult:
        constraints = task_spec.requirement or {"goal_text": task_spec.goal_text}
        memory.set_constraints(constraints)
        artifact_store.write_constraints(constraints)
        return ActionResult(
            observation={
                "constraints_loaded": True,
                "constraint_keys": sorted(constraints.keys()),
            }
        )

