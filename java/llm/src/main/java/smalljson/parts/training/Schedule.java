package smalljson.parts.training;

/**
 * The share of the full learning rate at each step (Python: StepSchedule and TimeSchedule in training.py). Both take
 * (step, elapsed seconds), so the core page calls either one the same way. Steps count from 0 here; the run record
 * counts them from 1.
 */
public interface Schedule {
    double scale(int step, double elapsed);

    /**
     * Warm up to 1, then fall in a straight line to 0.1 at the last planned step; it ignores the seconds. With 60
     * planned steps and 5 of warm-up: step 0 gives 0.2, step 4 gives 1.0 (the peak), step 5 gives 0.984 (the fall
     * starts at once), and step 59, the last, gives 0.1.
     */
    final class Steps implements Schedule {
        private final int planned;
        private final int warm;

        public Steps(int planned, int warmup) {
            this.planned = planned;
            this.warm = Math.max(1, warmup);  // with no warm-up (0), step 0 gives (0 + 1) / 1 = 1.0
        }

        @Override
        public double scale(int step, double elapsed) {
            if (step < warm) {
                return (step + 1) / (double) warm;
            }
            return Math.max(0.1, 1 - 0.9 * (step - warm + 1) / Math.max(1, planned - warm));
        }
    }

    /**
     * Like {@link Steps}, but the fall follows the clock: the rate falls with the time since training started and
     * reaches 10% at the time limit. Warm-up still counts steps, not seconds: the length of a step is not known before
     * it runs, and this way every kind warms up over the same 5 steps. So right after warm-up the rate drops to where
     * the clock says: about 0.95 after 30 seconds of an 8.5-minute run.
     */
    final class Time implements Schedule {
        private final double limit;
        private final int warm;

        public Time(double limitSeconds, int warmup) {
            if (limitSeconds <= 0) {
                throw new IllegalArgumentException("the time limit must be above 0");
            }
            this.limit = limitSeconds;
            this.warm = Math.max(1, warmup);
        }

        @Override
        public double scale(int step, double elapsed) {
            if (step < warm) {
                return (step + 1) / (double) warm;
            }
            return Math.max(0.1, 1 - 0.9 * elapsed / limit);
        }
    }
}
