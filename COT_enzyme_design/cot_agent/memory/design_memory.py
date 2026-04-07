from __future__ import annotations

from collections import defaultdict
from typing import Any

from COT_enzyme_design.cot_agent.memory.branch_manager import BranchManager
from COT_enzyme_design.cot_agent.memory.candidate_pool import CandidatePool
from COT_enzyme_design.cot_agent.schemas.state import StructureObject
from COT_enzyme_design.cot_agent.schemas.trajectory import TrajectoryStep
from COT_enzyme_design.cot_agent.schemas.verifier import VerifierReport


class DesignMemory:
    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self.z_constraints: dict[str, Any] = {}
        self.objects_by_id: dict[str, StructureObject] = {}
        self.objects_by_slot: dict[str, list[StructureObject]] = defaultdict(list)
        self.selected_by_slot_branch: dict[str, dict[str, str]] = defaultdict(dict)
        self.reports: list[VerifierReport] = []
        self.trace: list[TrajectoryStep] = []
        self.candidate_pool = CandidatePool()
        self.branch_manager = BranchManager()
        self.global_scores: dict[str, float] = {}
        self.global_uncertainty: dict[str, float] = {}
        self.terminated = False

    def set_constraints(self, constraints: dict[str, Any]) -> None:
        self.z_constraints = constraints

    def add_object(self, obj: StructureObject) -> None:
        self.objects_by_id[obj.object_id] = obj
        self.objects_by_slot[obj.slot].append(obj)
        self.branch_manager.ensure_branch(obj.branch_id, reason=f"object:{obj.slot}")

    def has_slot(self, slot: str, branch_id: str | None = None) -> bool:
        return bool(self.get_slot_objects(slot, branch_id=branch_id))

    def get_slot_objects(self, slot: str, branch_id: str | None = None) -> list[StructureObject]:
        objects = list(self.objects_by_slot.get(slot, []))
        if branch_id is not None:
            objects = [obj for obj in objects if obj.branch_id == branch_id]
        return objects

    def get_latest_object(self, slot: str, branch_id: str | None = None) -> StructureObject | None:
        objects = self.get_slot_objects(slot, branch_id=branch_id)
        return objects[-1] if objects else None

    def has_selected_object(self, slot: str, branch_id: str | None = None) -> bool:
        branch = branch_id or self.branch_manager.get_active_branch()
        return branch in self.selected_by_slot_branch.get(slot, {})

    def select_object(self, slot: str, object_id: str, branch_id: str | None = None) -> StructureObject:
        obj = self.objects_by_id[object_id]
        if obj.slot != slot:
            raise ValueError(f"Cannot select object {object_id} for slot {slot}.")
        branch = branch_id or obj.branch_id
        self.selected_by_slot_branch[slot][branch] = object_id
        self.branch_manager.ensure_branch(branch, reason=f"selected:{slot}")
        self.branch_manager.set_active_branch(branch)
        return obj

    def get_selected_object(self, slot: str, branch_id: str | None = None) -> StructureObject | None:
        branch = branch_id or self.branch_manager.get_active_branch()
        object_id = self.selected_by_slot_branch.get(slot, {}).get(branch)
        if object_id:
            return self.objects_by_id.get(object_id)
        return self.get_latest_object(slot, branch_id=branch)

    def get_reports_for_object(self, object_id: str) -> list[VerifierReport]:
        return [report for report in self.reports if report.target_object_id == object_id]

    def add_report(self, report: VerifierReport) -> None:
        self.reports.append(report)
        score = report.scores.get("overall")
        if score is not None:
            self.candidate_pool.update(
                report.target_object_id,
                score,
                slot=report.target_slot,
                branch_id=report.branch_id,
            )

    def has_verified_slot(self, slot: str, branch_id: str | None = None, selected_only: bool = True) -> bool:
        if selected_only:
            obj = self.get_selected_object(slot, branch_id=branch_id)
            if obj is None:
                return False
            return bool(self.get_reports_for_object(obj.object_id))
        branch = branch_id or self.branch_manager.get_active_branch()
        return any(
            report.target_slot == slot and (report.branch_id is None or report.branch_id == branch)
            for report in self.reports
        )

    def add_trace_step(self, step: TrajectoryStep) -> None:
        self.trace.append(step)

    def mark_terminated(self) -> None:
        self.terminated = True

    def snapshot(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "constraints_loaded": bool(self.z_constraints),
            "active_branch": self.branch_manager.get_active_branch(),
            "branches": self.branch_manager.snapshot()["branches"],
            "objects_by_slot": {
                slot: [
                    {
                        "object_id": obj.object_id,
                        "branch_id": obj.branch_id,
                        "candidate_id": obj.candidate_id,
                        "status": obj.status,
                    }
                    for obj in objects
                ]
                for slot, objects in self.objects_by_slot.items()
            },
            "selected_by_slot_branch": {
                slot: dict(branch_map)
                for slot, branch_map in self.selected_by_slot_branch.items()
            },
            "reports": [
                {
                    "target_object_id": report.target_object_id,
                    "target_slot": report.target_slot,
                    "branch_id": report.branch_id,
                    "verifier_type": report.verifier_type,
                    "overall": report.scores.get("overall"),
                }
                for report in self.reports
            ],
            "candidate_pool": self.candidate_pool.snapshot(),
            "terminated": self.terminated,
        }
