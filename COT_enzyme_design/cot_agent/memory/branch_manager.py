from __future__ import annotations


class BranchManager:
    def __init__(self) -> None:
        self._active_branch = "b0"
        self._branches: dict[str, dict[str, str | None]] = {"b0": {"parent": None, "reason": "root"}}
        self._counter = 1

    def get_active_branch(self) -> str:
        return self._active_branch

    def set_active_branch(self, branch_id: str) -> None:
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch_id: {branch_id}")
        self._active_branch = branch_id

    def ensure_branch(self, branch_id: str, parent: str | None = None, reason: str = "external") -> None:
        if branch_id not in self._branches:
            self._branches[branch_id] = {"parent": parent, "reason": reason}

    def create_branch(self, reason: str, parent: str | None = None) -> str:
        parent_branch = parent or self._active_branch
        branch_id = f"b{self._counter}"
        self._counter += 1
        self._branches[branch_id] = {"parent": parent_branch, "reason": reason}
        self._active_branch = branch_id
        return branch_id

    def snapshot(self) -> dict[str, object]:
        return {
            "active_branch": self._active_branch,
            "branches": dict(self._branches),
        }
