from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SFTBatch:
    items: list[dict[str, Any]]


class SFTTrainer:
    """Placeholder trajectory SFT trainer."""

    def step(self, batch: SFTBatch) -> dict[str, float]:
        del batch
        return {"loss": 0.0}

