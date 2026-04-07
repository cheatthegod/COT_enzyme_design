from __future__ import annotations

from typing import Any


class PriorTrainer:
    """Placeholder trainer for `Z -> E` biological prior prediction."""

    def step(self, batch: list[dict[str, Any]]) -> dict[str, float]:
        del batch
        return {"loss": 0.0}
