from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LossBundle:
    reason_loss: float = 0.0
    action_loss: float = 0.0
    state_loss: float = 0.0
    struct_loss: float = 0.0
    seq_loss: float = 0.0
    verify_loss: float = 0.0
    cycle_loss: float = 0.0
    rank_loss: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.reason_loss
            + self.action_loss
            + self.state_loss
            + self.struct_loss
            + self.seq_loss
            + self.verify_loss
            + self.cycle_loss
            + self.rank_loss
        )

