from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.actions.base import ActionResult
from COT_enzyme_design.cot_agent.memory.design_memory import DesignMemory
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec


class FinalizeAction:
    name = "finalize"

    def run(
        self,
        task_spec: TaskSpec,
        memory: DesignMemory,
        action_spec: dict[str, Any],
        backends: dict[str, Any],
        artifact_store: Any,
    ) -> ActionResult:
        memory.mark_terminated()
        final_obj = memory.get_selected_object("S5") or memory.get_selected_object("Q_seq")
        summary = {
            "task_id": task_spec.task_id,
            "final_object_id": final_obj.object_id if final_obj else None,
            "final_pdb_path": final_obj.pdb_path if final_obj else None,
        }
        artifact_store.write_final_summary(summary)
        return ActionResult(observation=summary, terminate=True)
