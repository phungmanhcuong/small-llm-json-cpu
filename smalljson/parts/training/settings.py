"""TrainingSettings: every number that steers a run."""
import math
from dataclasses import dataclass


@dataclass
class TrainingSettings:
    steps: int = None  # planned optimizer steps; None means 60 for schedule "steps" and no limit for "time"
    minutes: float = 9.5  # the time budget: the loop stops before a step that would end past it
    batch: int = 8  # examples per step
    lr: float = 2e-4  # peak learning rate
    warmup: int = 5  # steps to reach the peak
    schedule: str = "steps"  # "steps" (StepSchedule) or "time" (TimeSchedule)
    balance_weight: float = 0.01  # MoE only: how much the load-balancing loss counts
    train_layers: int = 0  # dense only: train only the top N layers (0 = all)
    seed: int = 0

    def planned_steps(self):
        if self.steps is not None:
            return self.steps
        return 60 if self.schedule == "steps" else 1_000_000  # the clock schedule ends at the time limit

    def check(self, kind, speedtest=0):
        """Refuses settings that cannot work, before any weight changes."""
        if self.train_layers and kind.name != "dense":
            raise ValueError("train_layers works with the dense kind only: it would freeze the looped gates, or the "
                             "MoE routers and experts of the lower layers")
        if self.schedule not in ("steps", "time"):
            raise ValueError(f"unknown schedule {self.schedule!r}: use \"steps\" or \"time\"")
        finite = all(math.isfinite(number) for number in (self.minutes, self.lr, self.balance_weight))
        if not finite or self.minutes <= 0 or self.lr <= 0 or self.warmup < 0 or self.train_layers < 0 or \
                self.balance_weight < 0 or self.batch < 1 or (self.steps is not None and self.steps < 1):
            raise ValueError("minutes (a real number) and lr must be above 0, warmup, balance_weight and "
                             "train_layers 0 or more, batch and steps at least 1")
        if speedtest < 0:
            raise ValueError("speedtest must be 0 (train for real) or more")
