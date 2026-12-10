package smalljson.parts.training;

import java.util.LinkedHashMap;
import java.util.Map;

/** Every number that steers a training run (Python: parts/training/settings.py), with the same defaults. */
public final class TrainingSettings {
    /** Planned optimizer steps; null means 60 for schedule "steps" and no limit for "time". */
    public Integer steps = null;
    /** The time budget in minutes: the loop stops before a step that would end past it, judged by the last step. */
    public double minutes = 9.5;
    /** Examples per step. */
    public int batch = 8;
    /** Peak learning rate. */
    public double lr = 2e-4;
    /** Steps to reach the peak. */
    public int warmup = 5;
    /** "steps" (StepSchedule) or "time" (TimeSchedule). */
    public String schedule = "steps";
    public long seed = 0;

    /** Throws when a setting makes no sense, saying which one. speedtest: 0 or more. */
    public void check(int speedtest) {
        if (!"steps".equals(schedule) && !"time".equals(schedule)) {
            throw new IllegalArgumentException("unknown schedule '" + schedule + "': use \"steps\" or \"time\"");
        }
        boolean finite = Double.isFinite(minutes) && Double.isFinite(lr);
        if (!finite || minutes <= 0 || lr <= 0 || warmup < 0 || batch < 1 || (steps != null && steps < 1)) {
            throw new IllegalArgumentException("minutes (a real number) and lr must be above 0, warmup 0 or more, "
                                               + "batch and steps at least 1");
        }
        if (speedtest < 0) {
            throw new IllegalArgumentException("speedtest must be 0 (train for real) or more");
        }
    }

    public int plannedSteps() {
        if (steps != null) {
            return steps;
        }
        return schedule.equals("steps") ? 60 : 1_000_000;  // the clock schedule ends at the time limit
    }

    /** The settings as the run record keeps them, in the Python version's order and names. */
    public Map<String, Object> toMap() {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("steps", steps);
        map.put("minutes", minutes);
        map.put("batch", batch);
        map.put("lr", lr);
        map.put("warmup", warmup);
        map.put("schedule", schedule);
        map.put("seed", seed);
        return map;
    }
}
