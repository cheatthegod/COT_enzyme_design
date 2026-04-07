"""Core package for the COT agent scaffold."""

from .schemas.task import TaskSpec
from .schemas.state import StructureObject
from .schemas.trajectory import Trajectory, TrajectoryStep
from .schemas.verifier import VerifierReport

__all__ = [
    "TaskSpec",
    "StructureObject",
    "Trajectory",
    "TrajectoryStep",
    "VerifierReport",
]

