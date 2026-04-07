from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.actions.base import ActionResult
from COT_enzyme_design.cot_agent.memory.design_memory import DesignMemory
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec


class InferBioPriorAction:
    name = "infer_bio_prior"

    def run(
        self,
        task_spec: TaskSpec,
        memory: DesignMemory,
        action_spec: dict[str, Any],
        backends: dict[str, Any],
        artifact_store: Any,
    ) -> ActionResult:
        objects = backends["gold_state"].propose_states(task_spec, "E", memory=memory)
        materialized_objects = []
        for obj in objects:
            materialized = artifact_store.materialize_object(obj)
            memory.add_object(materialized)
            materialized_objects.append(materialized)
        return ActionResult(
            observation={
                "target_slot": "E",
                "produced_object_ids": [obj.object_id for obj in materialized_objects],
                "produced_branches": sorted({obj.branch_id for obj in materialized_objects}),
            },
            produced_objects=materialized_objects,
        )
