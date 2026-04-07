from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from COT_enzyme_design.cot_agent.schemas.state import StructureObject


@dataclass
class StructureEncoding:
    object_id: str
    slot: str
    structure_tokens: list[str] = field(default_factory=list)
    structure_embedding_ref: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)


class StructureEncoder:
    """Placeholder encoder interface for PDB -> token/embedding conversion."""

    def encode(self, obj: StructureObject) -> StructureEncoding:
        return StructureEncoding(
            object_id=obj.object_id,
            slot=obj.slot,
            structure_tokens=[],
            structure_embedding_ref=obj.embedding_path,
            summary={
                "has_pdb": bool(obj.pdb_path),
                "sequence_length": len(obj.sequence or ""),
            },
        )

