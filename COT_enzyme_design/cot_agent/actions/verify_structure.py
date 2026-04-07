from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.actions.base import ActionResult
from COT_enzyme_design.cot_agent.memory.design_memory import DesignMemory
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec
from COT_enzyme_design.cot_agent.schemas.verifier import VerifierReport


_DEFAULT_SCORES = {
    "E": 0.89,
    "S2": 0.92,
    "S3": 0.88,
    "S4": 0.81,
    "Q_seq": 0.84,
    "S5": 0.9,
}

_DEFAULT_VERIFIER = {
    "E": "V_prior",
    "S2": "V_geo",
    "S3": "V_pocket",
    "S4": "V_scaffold",
    "Q_seq": "V_seq",
    "S5": "V_complex",
}


class VerifyStructureAction:
    name = "verify_structure"

    def run(
        self,
        task_spec: TaskSpec,
        memory: DesignMemory,
        action_spec: dict[str, Any],
        backends: dict[str, Any],
        artifact_store: Any,
    ) -> ActionResult:
        slot = action_spec["target_slot"]
        object_id = action_spec.get("object_id")
        obj = memory.objects_by_id.get(object_id) if object_id else memory.get_selected_object(slot)
        if obj is None:
            raise ValueError(f"No object is available to verify for slot {slot}.")
        score = _DEFAULT_SCORES.get(slot, 0.75)
        if slot == "Q_seq":
            refold_result = obj.slot_specific.get("refold_result", {})
            score = float(refold_result.get("motif_retention_score", score))
        report = VerifierReport(
            verifier_call_id=f"verify_{slot.lower()}_{obj.object_id}",
            task_id=task_spec.task_id,
            target_object_id=obj.object_id,
            verifier_type=_DEFAULT_VERIFIER.get(slot, "V_generic"),
            target_slot=slot,
            branch_id=obj.branch_id,
            scores={"overall": score},
            uncertainty=0.1,
            failure_tags=[],
            summary=f"{slot} verification completed in scaffold mode.",
            label={"pass": True, "rank": 1},
        )
        report = artifact_store.write_verifier_report(report)
        memory.add_report(report)
        return ActionResult(
            observation={
                "target_slot": slot,
                "verified_object_id": obj.object_id,
                "verified_branch_id": obj.branch_id,
                "overall_score": score,
            },
            produced_reports=[report],
        )
