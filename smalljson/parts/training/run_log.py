"""RunLog: what a training run prints and records."""
import time
from dataclasses import asdict


class RunLog:
    """The clock of a run, one line per step, and the run record at the end."""

    def __init__(self, stop):
        self.started, self.stop, self.log = time.monotonic(), stop, []

    def elapsed(self):
        return time.monotonic() - self.started

    def stopped_by(self, reason):
        self.stop = reason

    def step(self, number, loss, seconds, tokens, lr):
        """number counts from 0 (as the schedules do); the log counts steps from 1. "loss" is the answer loss only,
        so it can be compared across the three kinds."""
        self.log.append({"step": number + 1, "loss": round(loss, 4), "seconds": round(seconds, 2), "tokens": tokens,
                         "lr": lr})
        print(f"step {number + 1:4d}  loss {loss:.4f}  {seconds:5.2f} s  elapsed {self.elapsed():6.1f} s", flush=True)

    def record(self, model, kind, settings, planned, train_rows):
        return {"arch": kind.to_dict(), "weights": f"{model.count_weights():,} weights", "steps_done": len(self.log),
                "steps_planned": planned, "stop": self.stop, "training_seconds": round(self.elapsed(), 1),
                "examples_seen": len(self.log) * settings.batch, "train_rows": train_rows,
                "training_settings": asdict(settings), "log": self.log}
