from __future__ import annotations

from typing import Any

from COT_enzyme_design.cot_agent.actions.design_sequence import DesignSequenceAction
from COT_enzyme_design.cot_agent.actions.finalize import FinalizeAction
from COT_enzyme_design.cot_agent.actions.infer_bio_prior import InferBioPriorAction
from COT_enzyme_design.cot_agent.actions.plan_constraints import PlanConstraintsAction
from COT_enzyme_design.cot_agent.actions.propose_structure import ProposeStructureAction
from COT_enzyme_design.cot_agent.actions.refold_check import RefoldCheckAction
from COT_enzyme_design.cot_agent.actions.rollback import RollbackAction
from COT_enzyme_design.cot_agent.actions.select_candidate import SelectCandidateAction
from COT_enzyme_design.cot_agent.actions.verify_structure import VerifyStructureAction


class ActionRegistry:
    def __init__(self) -> None:
        self._actions: dict[str, Any] = {}

    def register(self, action: Any) -> None:
        self._actions[action.name] = action

    def get(self, name: str) -> Any:
        if name not in self._actions:
            raise KeyError(f"Action '{name}' is not registered.")
        return self._actions[name]


def build_default_registry() -> ActionRegistry:
    registry = ActionRegistry()
    for action in (
        PlanConstraintsAction(),
        InferBioPriorAction(),
        ProposeStructureAction(),
        SelectCandidateAction(),
        VerifyStructureAction(),
        DesignSequenceAction(),
        RefoldCheckAction(),
        RollbackAction(),
        FinalizeAction(),
    ):
        registry.register(action)
    return registry
