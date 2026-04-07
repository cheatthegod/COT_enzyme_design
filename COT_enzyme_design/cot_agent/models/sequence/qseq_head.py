from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.schemas.state import StructureObject
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec


class QSeqHead:
    """Placeholder interface for sequence design and refold closure."""

    def run(
        self,
        task_spec: TaskSpec,
        s4_object: StructureObject,
        backends: dict[str, Any],
    ) -> StructureObject:
        if "gold_state" in backends:
            return backends["gold_state"].load_state(task_spec, "Q_seq")
        raise NotImplementedError("QSeqHead is not connected to a backend yet.")

