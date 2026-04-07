from __future__ import annotations

from typing import Any


class FoundryRFD3Backend:
    """Reserved integration point for future RFD3-backed structure proposals."""

    def propose(self, context: dict[str, Any]) -> list[dict[str, Any]]:
        del context
        raise NotImplementedError("RFD3 integration is not wired into the scaffold yet.")

