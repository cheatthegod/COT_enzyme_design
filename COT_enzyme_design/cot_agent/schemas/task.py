from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from COT_enzyme_design.cot_agent.schemas.state import StructureObject
from COT_enzyme_design.cot_agent.schemas.trajectory import Trajectory
from COT_enzyme_design.cot_agent.utils.io import read_json


def _normalize_slot_key(slot: str) -> str:
    normalized = slot.strip()
    if normalized.upper() in {"E", "S2", "S3", "S4", "S5"}:
        return normalized.lower()
    if normalized.upper() == "Q_SEQ":
        return "q_seq"
    if normalized == "Q_seq":
        return "q_seq"
    return normalized.lower()


@dataclass
class TaskSpec:
    task_id: str
    version: str = "v1"
    split: str = "train"
    source_type: str | None = None
    enzyme_family: str | None = None
    fold_class: str | None = None
    reaction_class: str | None = None
    substrate_name: str | None = None
    metal_type: list[str] = field(default_factory=list)
    text_source_tier: str | None = None
    paths: dict[str, str] = field(default_factory=dict)
    state_sets: dict[str, list[str]] = field(default_factory=dict)
    preferred_state_ids: dict[str, str] = field(default_factory=dict)
    trajectory_files: list[str] = field(default_factory=list)
    verifier_files: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    root_dir: str = ""
    goal_text: str = ""
    requirement: dict[str, Any] = field(default_factory=dict)
    cot_exec_gold: dict[str, Any] = field(default_factory=dict)
    raw_task_json_path: str = ""

    @classmethod
    def from_file(cls, path: str | Path) -> "TaskSpec":
        path = Path(path).resolve()
        data = read_json(path)
        root_dir = path.parent
        state_slot_keys = {"e", "s2", "s3", "s4", "s5", "q_seq"}
        resolved_paths = {}
        for key, value in data.get("paths", {}).items():
            resolved_paths[key] = str((root_dir / value).resolve()) if value else value
        resolved_state_sets: dict[str, list[str]] = {}
        for key, values in data.get("state_sets", {}).items():
            normalized_key = _normalize_slot_key(key)
            resolved_state_sets[normalized_key] = [
                str((root_dir / value).resolve()) if value else value
                for value in values
            ]
        if not resolved_state_sets:
            for key, value in resolved_paths.items():
                normalized_key = _normalize_slot_key(key)
                if normalized_key in state_slot_keys and value:
                    resolved_state_sets.setdefault(normalized_key, []).append(value)
        trajectory_files = [
            str((root_dir / value).resolve()) if value else value
            for value in data.get("trajectory_files", [])
        ]
        verifier_files = [
            str((root_dir / value).resolve()) if value else value
            for value in data.get("verifier_files", [])
        ]
        requirement = {}
        goal_text = ""
        requirement_path = resolved_paths.get("requirement_json")
        if requirement_path:
            requirement = read_json(requirement_path)
            goal_text = requirement.get("goal_text", "")
        cot_exec_gold = {}
        cot_exec_path = resolved_paths.get("cot_exec_gold_json")
        if cot_exec_path:
            cot_exec_gold = read_json(cot_exec_path)
        return cls(
            task_id=data["task_id"],
            version=data.get("version", "v1"),
            split=data.get("split", "train"),
            source_type=data.get("source_type"),
            enzyme_family=data.get("enzyme_family"),
            fold_class=data.get("fold_class"),
            reaction_class=data.get("reaction_class"),
            substrate_name=data.get("substrate_name"),
            metal_type=data.get("metal_type", []),
            text_source_tier=data.get("text_source_tier"),
            paths=resolved_paths,
            state_sets=resolved_state_sets,
            preferred_state_ids={
                _normalize_slot_key(key): value
                for key, value in data.get("preferred_state_ids", {}).items()
            },
            trajectory_files=trajectory_files,
            verifier_files=verifier_files,
            metadata=data.get("metadata", {}),
            root_dir=str(root_dir),
            goal_text=goal_text,
            requirement=requirement,
            cot_exec_gold=cot_exec_gold,
            raw_task_json_path=str(path),
        )

    def resolve_state_path(self, slot: str) -> str:
        key = _normalize_slot_key(slot)
        path = self.paths.get(key)
        if not path:
            paths = self.state_sets.get(key, [])
            if paths:
                return paths[0]
        if not path:
            raise KeyError(f"State path for slot '{slot}' is not defined in task '{self.task_id}'.")
        return path

    def resolve_state_paths(self, slot: str) -> list[str]:
        key = _normalize_slot_key(slot)
        if key in self.state_sets and self.state_sets[key]:
            return list(self.state_sets[key])
        path = self.paths.get(key)
        return [path] if path else []

    def get_preferred_state_id(self, slot: str) -> str | None:
        return self.preferred_state_ids.get(_normalize_slot_key(slot))

    def load_state_candidates(self, slot: str) -> list[StructureObject]:
        return [StructureObject.from_file(path) for path in self.resolve_state_paths(slot)]

    def load_state_object(self, slot: str) -> StructureObject:
        candidates = self.load_state_candidates(slot)
        preferred_state_id = self.get_preferred_state_id(slot)
        if preferred_state_id:
            for candidate in candidates:
                if candidate.object_id == preferred_state_id:
                    return candidate
        for candidate in candidates:
            if candidate.labels.get("is_preferred") or candidate.labels.get("is_gold"):
                return candidate
        if candidates:
            return candidates[0]
        return StructureObject.from_file(self.resolve_state_path(slot))

    def load_first_trajectory(self) -> Trajectory | None:
        if not self.trajectory_files:
            return None
        return Trajectory.from_file(self.trajectory_files[0])
