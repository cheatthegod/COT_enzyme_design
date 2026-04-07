from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from COT_enzyme_design.cot_agent.actions.registry import ActionRegistry
from COT_enzyme_design.cot_agent.inference.artifact_store import ArtifactStore
from COT_enzyme_design.cot_agent.inference.trace_writer import TraceWriter
from COT_enzyme_design.cot_agent.memory.design_memory import DesignMemory
from COT_enzyme_design.cot_agent.models.policy.backbone import DesignAgent
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec
from COT_enzyme_design.cot_agent.schemas.trajectory import TrajectoryStep


@dataclass
class InferenceResult:
    run_dir: str
    trace_path: str
    cot_path: str
    final_object_id: str | None
    final_pdb_path: str | None


class InferenceRunner:
    def __init__(
        self,
        agent: DesignAgent,
        registry: ActionRegistry,
        backends: dict[str, object],
        run_dir: str | Path,
        max_steps: int = 16,
    ) -> None:
        self.agent = agent
        self.registry = registry
        self.backends = backends
        self.max_steps = max_steps
        self.artifact_store = ArtifactStore(run_dir)

    def run(self, task_spec: TaskSpec) -> InferenceResult:
        memory = DesignMemory(task_spec.task_id)
        self.artifact_store.write_task_snapshot(task_spec)
        trace_writer = TraceWriter(self.artifact_store.run_dir)

        for step_idx in range(1, self.max_steps + 1):
            step_output = self.agent.plan_next(task_spec, memory)
            action = self.registry.get(step_output.action_spec["name"])
            result = action.run(
                task_spec=task_spec,
                memory=memory,
                action_spec=step_output.action_spec,
                backends=self.backends,
                artifact_store=self.artifact_store,
            )
            step = TrajectoryStep(
                step_idx=step_idx,
                thought_text=step_output.thought_text,
                thought_exec=step_output.thought_exec,
                action=step_output.action_spec,
                observation=result.observation,
                memory_snapshot=memory.snapshot(),
                supervision={},
            )
            memory.add_trace_step(step)
            trace_writer.add_step(step)
            if result.terminate or memory.terminated:
                break

        trace_files = trace_writer.write()
        final_obj = memory.get_selected_object("S5") or memory.get_selected_object("Q_seq")
        return InferenceResult(
            run_dir=str(Path(self.artifact_store.run_dir).resolve()),
            trace_path=trace_files["trace_path"],
            cot_path=trace_files["cot_path"],
            final_object_id=final_obj.object_id if final_obj else None,
            final_pdb_path=final_obj.pdb_path if final_obj else None,
        )
