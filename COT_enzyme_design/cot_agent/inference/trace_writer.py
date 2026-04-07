from __future__ import annotations

from pathlib import Path

from COT_enzyme_design.cot_agent.schemas.trajectory import TrajectoryStep
from COT_enzyme_design.cot_agent.utils.io import ensure_dir, write_json


class TraceWriter:
    def __init__(self, run_dir: str | Path) -> None:
        self.trace_dir = ensure_dir(Path(run_dir) / "trace")
        self.steps: list[TrajectoryStep] = []

    def add_step(self, step: TrajectoryStep) -> None:
        self.steps.append(step)

    def write(self) -> dict[str, str]:
        trace_path = self.trace_dir / "trace.json"
        cot_path = self.trace_dir / "cot.md"
        write_json(trace_path, {"steps": [step.to_dict() for step in self.steps]})
        with cot_path.open("w", encoding="utf-8") as handle:
            for step in self.steps:
                handle.write(f"## Step {step.step_idx}\n\n")
                handle.write(step.thought_text.strip() + "\n\n")
                handle.write(f"Action: `{step.action.get('name', '')}`\n\n")
        return {
            "trace_path": str(trace_path.resolve()),
            "cot_path": str(cot_path.resolve()),
        }

