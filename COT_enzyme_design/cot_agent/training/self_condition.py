from __future__ import annotations

from typing import Any


class SelfConditionTrainer:
    """Placeholder self-conditioning training loop."""

    def step(self, batch: list[dict[str, Any]]) -> dict[str, float]:
        del batch
        return {"loss": 0.0}

