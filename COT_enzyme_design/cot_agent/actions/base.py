from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from COT_enzyme_design.cot_agent.schemas.state import StructureObject
from COT_enzyme_design.cot_agent.schemas.verifier import VerifierReport


@dataclass
class ActionResult:
    observation: dict[str, Any] = field(default_factory=dict)
    produced_objects: list[StructureObject] = field(default_factory=list)
    produced_reports: list[VerifierReport] = field(default_factory=list)
    terminate: bool = False


class BaseAction(Protocol):
    name: str

    def run(self, *args: Any, **kwargs: Any) -> ActionResult:
        ...

