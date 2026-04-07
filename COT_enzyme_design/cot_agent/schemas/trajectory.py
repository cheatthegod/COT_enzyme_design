from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from COT_enzyme_design.cot_agent.utils.io import read_json


@dataclass
class TrajectoryStep:
    step_idx: int
    thought_text: str = ""
    thought_exec: dict[str, Any] = field(default_factory=dict)
    action: dict[str, Any] = field(default_factory=dict)
    observation: dict[str, Any] = field(default_factory=dict)
    memory_snapshot: dict[str, Any] = field(default_factory=dict)
    supervision: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Trajectory:
    trajectory_id: str
    task_id: str
    trajectory_type: str = "gold"
    version: str = "v1"
    start_state: dict[str, Any] = field(default_factory=dict)
    steps: list[TrajectoryStep] = field(default_factory=list)
    final_output_refs: list[str] = field(default_factory=list)
    outcome: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "Trajectory":
        data = read_json(path)
        data["steps"] = [TrajectoryStep(**item) for item in data.get("steps", [])]
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["steps"] = [step.to_dict() for step in self.steps]
        return data

