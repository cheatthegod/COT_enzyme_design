from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Prot2ChatConditioningOutput:
    query_tokens: list[str]
    metadata: dict[str, Any]


class Prot2ChatConditioningAdapter:
    """Reserved integration point for Prot2Chat-style text-conditioned adapters."""

    def condition(self, text_payload: dict[str, Any]) -> Prot2ChatConditioningOutput:
        return Prot2ChatConditioningOutput(
            query_tokens=[],
            metadata={"status": "placeholder", "keys": sorted(text_payload.keys())},
        )

