from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil
from typing import Any

from COT_enzyme_design.cot_agent.schemas.state import StructureObject
from COT_enzyme_design.cot_agent.schemas.verifier import VerifierReport
from COT_enzyme_design.cot_agent.utils.io import ensure_dir, write_json


class ArtifactStore:
    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = ensure_dir(run_dir)
        self.input_dir = ensure_dir(self.run_dir / "input")
        self.trace_dir = ensure_dir(self.run_dir / "trace")
        self.states_dir = ensure_dir(self.run_dir / "states")
        self.verifier_dir = ensure_dir(self.run_dir / "verifier")
        self.final_dir = ensure_dir(self.run_dir / "final")

    def write_task_snapshot(self, task_spec: Any) -> None:
        write_json(self.input_dir / "task_snapshot.json", {
            "task_id": task_spec.task_id,
            "task_json": task_spec.raw_task_json_path,
            "goal_text": task_spec.goal_text,
            "requirement": task_spec.requirement,
        })

    def write_constraints(self, constraints: dict[str, Any]) -> None:
        write_json(self.input_dir / "planned_constraints.json", constraints)

    def materialize_object(self, obj: StructureObject) -> StructureObject:
        slot_dir = ensure_dir(self.states_dir / obj.slot.lower())
        new_pdb_path = None
        if obj.pdb_path:
            source = Path(obj.pdb_path)
            suffix = source.suffix or ".pdb"
            target = slot_dir / f"{obj.object_id}{suffix}"
            shutil.copy2(source, target)
            new_pdb_path = str(target.resolve())
        updated = replace(obj, pdb_path=new_pdb_path)
        write_json(slot_dir / f"{obj.object_id}.json", updated.to_dict())
        return updated

    def write_verifier_report(self, report: VerifierReport) -> VerifierReport:
        path = self.verifier_dir / f"{report.verifier_call_id}.json"
        write_json(path, report.to_dict())
        metadata = dict(report.metadata)
        metadata["report_path"] = str(path.resolve())
        return replace(report, metadata=metadata)

    def write_final_summary(self, summary: dict[str, Any]) -> None:
        write_json(self.final_dir / "final_summary.json", summary)

