from __future__ import annotations

from pathlib import Path

from COT_enzyme_design.cot_agent.schemas.task import TaskSpec
from COT_enzyme_design.cot_agent.utils.io import read_jsonl


class TaskDataset:
    def __init__(self, manifest_path: str | Path) -> None:
        self.rows = read_jsonl(manifest_path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> TaskSpec:
        return TaskSpec.from_file(self.rows[idx]["task_json"])

