from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from COT_enzyme_design.cot_agent.memory.design_memory import DesignMemory
from COT_enzyme_design.cot_agent.schemas.task import TaskSpec


@dataclass
class AgentStepOutput:
    thought_text: str
    thought_exec: dict[str, Any] = field(default_factory=dict)
    action_spec: dict[str, Any] = field(default_factory=dict)


class DesignAgent:
    """A minimal rule-based agent that defines the initial execution skeleton."""

    def plan_next(self, task_spec: TaskSpec, memory: DesignMemory) -> AgentStepOutput:
        if not memory.z_constraints:
            return AgentStepOutput(
                thought_text="Parse the input requirement into executable constraints.",
                thought_exec={"focus_slot": "Z", "reason": "bootstrap_constraints"},
                action_spec={"name": "plan_constraints"},
            )
        if not memory.has_slot("E"):
            return AgentStepOutput(
                thought_text="Infer biological priors before proposing the catalytic motif.",
                thought_exec={"focus_slot": "E", "reason": "need_family_and_residue_role_priors"},
                action_spec={"name": "infer_bio_prior"},
            )
        if not memory.has_selected_object("E"):
            return AgentStepOutput(
                thought_text="Select the most plausible biological prior candidate for the active branch.",
                thought_exec={"focus_slot": "E", "reason": "choose_candidate"},
                action_spec={"name": "select_candidate", "target_slot": "E"},
            )
        if not memory.has_verified_slot("E"):
            return AgentStepOutput(
                thought_text="Verify that the chosen biological prior is consistent with the text constraints.",
                thought_exec={"focus_slot": "E", "reason": "check_prior_consistency"},
                action_spec={"name": "verify_structure", "target_slot": "E"},
            )
        if not memory.has_slot("S2"):
            return AgentStepOutput(
                thought_text="Propose a catalytic motif object for S2.",
                thought_exec={"focus_slot": "S2", "reason": "need_catalytic_motif"},
                action_spec={"name": "propose_structure", "target_slot": "S2"},
            )
        if not memory.has_selected_object("S2"):
            return AgentStepOutput(
                thought_text="Select the most promising S2 candidate before verification.",
                thought_exec={"focus_slot": "S2", "reason": "choose_candidate"},
                action_spec={"name": "select_candidate", "target_slot": "S2"},
            )
        if not memory.has_verified_slot("S2"):
            return AgentStepOutput(
                thought_text="Verify the current S2 motif geometry before expanding the pocket.",
                thought_exec={"focus_slot": "S2", "reason": "check_motif_geometry"},
                action_spec={"name": "verify_structure", "target_slot": "S2"},
            )
        if not memory.has_slot("S3"):
            return AgentStepOutput(
                thought_text="Expand the validated motif into an S3 pocket environment.",
                thought_exec={"focus_slot": "S3", "reason": "need_local_pocket"},
                action_spec={"name": "propose_structure", "target_slot": "S3"},
            )
        if not memory.has_selected_object("S3"):
            return AgentStepOutput(
                thought_text="Select the best S3 pocket candidate for the active branch.",
                thought_exec={"focus_slot": "S3", "reason": "choose_candidate"},
                action_spec={"name": "select_candidate", "target_slot": "S3"},
            )
        if not memory.has_verified_slot("S3"):
            return AgentStepOutput(
                thought_text="Verify that the S3 pocket preserves access and chemistry.",
                thought_exec={"focus_slot": "S3", "reason": "check_pocket_environment"},
                action_spec={"name": "verify_structure", "target_slot": "S3"},
            )
        if not memory.has_slot("S4"):
            return AgentStepOutput(
                thought_text="Propose a scaffold backbone that supports the pocket.",
                thought_exec={"focus_slot": "S4", "reason": "need_global_support"},
                action_spec={"name": "propose_structure", "target_slot": "S4"},
            )
        if not memory.has_selected_object("S4"):
            return AgentStepOutput(
                thought_text="Select the scaffold candidate that will be sent into sequence design.",
                thought_exec={"focus_slot": "S4", "reason": "choose_candidate"},
                action_spec={"name": "select_candidate", "target_slot": "S4"},
            )
        if not memory.has_slot("Q_seq"):
            return AgentStepOutput(
                thought_text="Design a sequence and prepare Q_seq for refold checking.",
                thought_exec={"focus_slot": "Q_seq", "reason": "need_designability_closure"},
                action_spec={"name": "design_sequence"},
            )
        if not memory.has_verified_slot("Q_seq"):
            return AgentStepOutput(
                thought_text="Run the refold consistency check for Q_seq.",
                thought_exec={"focus_slot": "Q_seq", "reason": "validate_designability"},
                action_spec={"name": "refold_check"},
            )
        if not memory.has_slot("S5"):
            return AgentStepOutput(
                thought_text="Propose the final all-atom complex for S5.",
                thought_exec={"focus_slot": "S5", "reason": "complete_all_atom_complex"},
                action_spec={"name": "propose_structure", "target_slot": "S5"},
            )
        if not memory.has_selected_object("S5"):
            return AgentStepOutput(
                thought_text="Select the final S5 candidate to verify and potentially return.",
                thought_exec={"focus_slot": "S5", "reason": "choose_candidate"},
                action_spec={"name": "select_candidate", "target_slot": "S5"},
            )
        if not memory.has_verified_slot("S5"):
            return AgentStepOutput(
                thought_text="Verify the final all-atom complex before termination.",
                thought_exec={"focus_slot": "S5", "reason": "final_complex_check"},
                action_spec={"name": "verify_structure", "target_slot": "S5"},
            )
        return AgentStepOutput(
            thought_text="The current branch has completed the minimum design loop. Finalize outputs.",
            thought_exec={"focus_slot": "final", "reason": "minimum_rollout_complete"},
            action_spec={"name": "finalize"},
        )
