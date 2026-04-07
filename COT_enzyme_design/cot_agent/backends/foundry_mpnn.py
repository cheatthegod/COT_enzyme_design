from __future__ import annotations

from typing import Any


class FoundryMPNNBackend:
    """Reserved integration point for future ProteinMPNN/LigandMPNN sequence design."""

    def design(self, context: dict[str, Any]) -> dict[str, Any]:
        del context
        raise NotImplementedError("MPNN integration is not wired into the scaffold yet.")

