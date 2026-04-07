from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.schemas.state import StructureObject
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec
from COT_enzyme_design.cot_agent.schemas.verifier import VerifierReport


class VerifierSuite:
    """Placeholder verifier suite wrapper for future learned or tool-based checks."""

    def evaluate(
        self,
        obj: StructureObject,
        task_spec: TaskSpec,
        context: dict[str, Any] | None = None,
    ) -> list[VerifierReport]:
        del task_spec, context
        return [
            VerifierReport(
                verifier_call_id=f"placeholder_{obj.object_id}",
                task_id=obj.task_id,
                target_object_id=obj.object_id,
                target_slot=obj.slot,
                verifier_type="V_prior" if obj.slot == "E" else "V_placeholder",
                scores={"overall": 0.5},
                summary="Placeholder verifier result.",
            )
        ]
