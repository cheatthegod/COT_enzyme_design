"""Structure-side model interfaces for the COT agent scaffold."""

from .encoder import StructureEncoding, StructureEncoder
from .proposal_router import ProposalRouter

__all__ = ["StructureEncoding", "StructureEncoder", "ProposalRouter"]

