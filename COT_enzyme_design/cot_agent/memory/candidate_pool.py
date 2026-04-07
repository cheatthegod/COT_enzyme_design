from __future__ import annotations


class CandidatePool:
    def __init__(self) -> None:
        self._scores: dict[str, dict[str, object]] = {}

    def update(self, object_id: str, score: float, slot: str | None = None, branch_id: str | None = None) -> None:
        self._scores[object_id] = {
            "score": score,
            "slot": slot,
            "branch_id": branch_id,
        }

    def top_k(self, k: int, slot: str | None = None, branch_id: str | None = None) -> list[str]:
        items = self._scores.items()
        if slot is not None:
            items = ((object_id, payload) for object_id, payload in items if payload.get("slot") == slot)
        if branch_id is not None:
            items = (
                (object_id, payload)
                for object_id, payload in items
                if payload.get("branch_id") == branch_id
            )
        return [
            object_id
            for object_id, _ in sorted(
                items,
                key=lambda item: float(item[1]["score"]),
                reverse=True,
            )[:k]
        ]

    def snapshot(self) -> dict[str, dict[str, object]]:
        return dict(self._scores)
