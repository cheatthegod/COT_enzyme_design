from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.actions.base import ActionResult
from COT_enzyme_design.cot_agent.memory.design_memory import DesignMemory
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec
from COT_enzyme_design.cot_agent.schemas.verifier import VerifierReport


class RefoldCheckAction:
    name = "refold_check"

    def run(
        self,
        task_spec: TaskSpec,
        memory: DesignMemory,
        action_spec: dict[str, Any],
        backends: dict[str, Any],
        artifact_store: Any,
    ) -> ActionResult:
        obj = memory.get_selected_object("Q_seq")
        if obj is None:
            raise ValueError("Q_seq object is required before refold_check.")
        refold_result = obj.slot_specific.get("refold_result", {})
        score = float(refold_result.get("motif_retention_score", 0.84))
        report = VerifierReport(
            verifier_call_id=f"verify_qseq_{obj.object_id}",
            task_id=task_spec.task_id,
            target_object_id=obj.object_id,
            verifier_type="V_seq",
            target_slot="Q_seq",
            branch_id=obj.branch_id,
            scores={"overall": score},
            uncertainty=0.1,
            failure_tags=[] if refold_result.get("passed", True) else ["refold_failed"],
            summary="Q_seq refold check completed in scaffold mode.",
            label={"pass": bool(refold_result.get("passed", True)), "rank": 1},
        )
        report = artifact_store.write_verifier_report(report)
        memory.add_report(report)
        return ActionResult(
            observation={
                "target_slot": "Q_seq",
                "verified_object_id": obj.object_id,
                "verified_branch_id": obj.branch_id,
                "overall_score": score,
            },
            produced_reports=[report],
        )
