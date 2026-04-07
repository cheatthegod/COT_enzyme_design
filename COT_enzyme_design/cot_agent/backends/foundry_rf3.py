from __future__ import annotations

from typing import Any


class FoundryRF3Backend:
    """Reserved integration point for future RF3 refold checks."""

    def refold(self, context: dict[str, Any]) -> dict[str, Any]:
        del context
        raise NotImplementedError("RF3 integration is not wired into the scaffold yet.")

