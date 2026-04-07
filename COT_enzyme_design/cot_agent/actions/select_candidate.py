from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.actions.base import ActionResult
from COT_enzyme_design.cot_agent.memory.design_memory import DesignMemory
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec


class SelectCandidateAction:
    name = "select_candidate"

    def run(
        self,
        task_spec: TaskSpec,
        memory: DesignMemory,
        action_spec: dict[str, Any],
        backends: dict[str, Any],
        artifact_store: Any,
    ) -> ActionResult:
        del backends, artifact_store
        slot = action_spec["target_slot"]
        candidates = memory.get_slot_objects(slot)
        if not candidates:
            raise ValueError(f"No candidates are available for slot {slot}.")

        preferred_object_id = action_spec.get("object_id") or task_spec.get_preferred_state_id(slot)
        selected = None
        if preferred_object_id:
            for candidate in candidates:
                if candidate.object_id == preferred_object_id:
                    selected = candidate
                    break
        if selected is None:
            ranked_ids = memory.candidate_pool.top_k(k=1, slot=slot, branch_id=memory.branch_manager.get_active_branch())
            if ranked_ids:
                selected = memory.objects_by_id[ranked_ids[0]]
        if selected is None:
            for candidate in candidates:
                if candidate.labels.get("is_preferred") or candidate.labels.get("is_gold"):
                    selected = candidate
                    break
        if selected is None:
            selected = candidates[0]

        memory.select_object(slot, selected.object_id, branch_id=selected.branch_id)
        return ActionResult(
            observation={
                "target_slot": slot,
                "candidate_ids": [candidate.object_id for candidate in candidates],
                "selected_object_id": selected.object_id,
                "selected_branch_id": selected.branch_id,
            }
        )
