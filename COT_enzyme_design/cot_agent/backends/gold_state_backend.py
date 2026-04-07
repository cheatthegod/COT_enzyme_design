from __future__ import annotations

from COT_enzyme_design.cot_agent.schemas.state import StructureObject
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec


class GoldStateBackend:
    """Simple backend that replays canonical states from the task specification."""

    def load_state(self, task_spec: TaskSpec, slot: str) -> StructureObject:
        return task_spec.load_state_object(slot)

    def propose_states(self, task_spec: TaskSpec, slot: str, memory: object | None = None) -> list[StructureObject]:
        candidates = task_spec.load_state_candidates(slot)
        if memory is not None:
            selected_parent = None
            if slot == "S2" and hasattr(memory, "get_selected_object"):
                selected_parent = memory.get_selected_object("E")
            elif slot == "S3" and hasattr(memory, "get_selected_object"):
                selected_parent = memory.get_selected_object("S2")
            elif slot == "S4" and hasattr(memory, "get_selected_object"):
                selected_parent = memory.get_selected_object("S3")
            elif slot == "S5" and hasattr(memory, "get_selected_object"):
                selected_parent = memory.get_selected_object("Q_seq")
            if selected_parent is not None:
                filtered = [
                    candidate
                    for candidate in candidates
                    if selected_parent.object_id in candidate.parent_ids or candidate.branch_id == selected_parent.branch_id
                ]
                if filtered:
                    candidates = filtered
        preferred_state_id = task_spec.get_preferred_state_id(slot)
        candidates.sort(
            key=lambda candidate: (
                0
                if candidate.object_id == preferred_state_id or candidate.labels.get("is_preferred") or candidate.labels.get("is_gold")
                else 1,
                candidate.branch_id,
                candidate.candidate_id,
            )
        )
        return candidates
