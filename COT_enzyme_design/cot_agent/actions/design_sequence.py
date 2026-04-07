from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.actions.base import ActionResult
from COT_enzyme_design.cot_agent.memory.design_memory import DesignMemory
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec


class DesignSequenceAction:
    name = "design_sequence"

    def run(
        self,
        task_spec: TaskSpec,
        memory: DesignMemory,
        action_spec: dict[str, Any],
        backends: dict[str, Any],
        artifact_store: Any,
    ) -> ActionResult:
        obj = backends["gold_state"].load_state(task_spec, "Q_seq")
        materialized = artifact_store.materialize_object(obj)
        memory.add_object(materialized)
        memory.select_object("Q_seq", materialized.object_id, branch_id=materialized.branch_id)
        return ActionResult(
            observation={
                "target_slot": "Q_seq",
                "produced_object_ids": [materialized.object_id],
                "sequence_length": len(materialized.sequence or ""),
                "selected_object_id": materialized.object_id,
            },
            produced_objects=[materialized],
        )
