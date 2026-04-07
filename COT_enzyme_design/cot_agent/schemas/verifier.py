from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from COT_enzyme_design.cot_agent.utils.io import read_json


@dataclass
class VerifierReport:
    verifier_call_id: str
    task_id: str
    target_object_id: str
    verifier_type: str
    target_slot: str | None = None
    branch_id: str | None = None
    scores: dict[str, float] = field(default_factory=dict)
    uncertainty: float | None = None
    failure_tags: list[str] = field(default_factory=list)
    summary: str = ""
    label: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "VerifierReport":
        return cls(**read_json(path))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
