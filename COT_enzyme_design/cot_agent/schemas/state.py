from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from COT_enzyme_design.cot_agent.utils.io import read_json


@dataclass
class StructureObject:
    object_id: str
    slot: str
    task_id: str
    version: str = "v1"
    branch_id: str = "b0"
    candidate_id: str = "c0"
    status: str = "proposed"
    parent_ids: list[str] = field(default_factory=list)
    pdb_path: str | None = None
    token_path: str | None = None
    embedding_path: str | None = None
    sequence: str | None = None
    residue_summary: dict[str, Any] = field(default_factory=dict)
    labels: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    failure_tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    slot_specific: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "StructureObject":
        path = Path(path).resolve()
        data = read_json(path)
        base_dir = path.parent
        for key in ("pdb_path", "token_path", "embedding_path"):
            value = data.get(key)
            if value:
                data[key] = str((base_dir / value).resolve()) if not Path(value).is_absolute() else value
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_updates(self, **kwargs: Any) -> "StructureObject":
        return replace(self, **kwargs)
