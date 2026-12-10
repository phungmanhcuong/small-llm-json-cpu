"""The learning rate's share at each step: warm up, then fall (by the step count, or by the clock)."""


class StepSchedule:
    """Share of the full learning rate at each step: warm up to 1, then fall in a straight line to 0.1.
    Both schedules take (step, elapsed seconds), so training can call either one the same way; this one
    ignores the seconds. Steps count from 0 here; the run record counts them from 1.

    With 60 planned steps and 5 of warm-up: step 0 gives 0.2, step 4 gives 1.0 (the peak), step 5 gives 0.984
    (the fall starts at once), and step 59, the last, gives 0.1."""

    def __init__(self, planned, warmup):
        self.planned, self.warm = planned, max(1, warmup)  # with no warm-up (0), step 0 gives (0 + 1) / 1 = 1.0

    def scale(self, step, elapsed):
        if step < self.warm:
            return (step + 1) / self.warm
        return max(0.1, 1 - 0.9 * (step - self.warm + 1) / max(1, self.planned - self.warm))


class TimeSchedule:
    """Like StepSchedule, but the fall follows the clock: the rate falls with the time since training started and
    reaches 10% at the time limit. Right after warm-up it is a little below the peak (about 0.96 in these runs,
    where warm-up takes about 4% of the time). It gives several kinds of model the same training time without
    guessing their speed. Warm-up still counts steps, not seconds: the length of a step is not known before it
    runs, and this way every kind warms up over the same 5 steps. Steps count from 0, as in StepSchedule."""

    def __init__(self, limit_seconds, warmup):
        if limit_seconds <= 0:
            raise ValueError("the time limit must be above 0")
        self.limit, self.warm = limit_seconds, max(1, warmup)

    def scale(self, step, elapsed):
        if step < self.warm:
            return (step + 1) / self.warm
        return max(0.1, 1 - 0.9 * elapsed / self.limit)
