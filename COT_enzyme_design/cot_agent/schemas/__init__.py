"""Schema objects used across the COT agent scaffold."""

from .task import TaskSpec
from .state import StructureObject
from .trajectory import Trajectory, TrajectoryStep
from .verifier import VerifierReport

__all__ = ["TaskSpec", "StructureObject", "Trajectory", "TrajectoryStep", "VerifierReport"]

