package smalljson.parts.training;

import java.util.LinkedHashMap;
import java.util.Map;

import smalljson.parts.kinds.ModelKind;

/** Every number that steers a training run (Python: TrainingSettings in training.py), with the same defaults. */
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
    /** MoE only: how much the load-balancing loss counts. */
    public double balanceWeight = 0.01;
    /** Dense only: train only the top N layers (0 = all). */
    public int trainLayers = 0;
    public long seed = 0;

    /** Throws when a setting makes no sense for this kind of model, saying which one. speedtest: 0 or more. */
    public void check(ModelKind kind, int speedtest) {
        if (trainLayers != 0 && !kind.name().equals("dense")) {
            throw new IllegalArgumentException("train_layers works with the dense kind only: it would freeze the looped "
                                               + "gates, or the MoE routers and experts of the lower layers");
        }
        if (!"steps".equals(schedule) && !"time".equals(schedule)) {
            throw new IllegalArgumentException("unknown schedule '" + schedule + "': use \"steps\" or \"time\"");
        }
        boolean finite = Double.isFinite(minutes) && Double.isFinite(lr) && Double.isFinite(balanceWeight);
        if (!finite || minutes <= 0 || lr <= 0 || warmup < 0 || balanceWeight < 0 || batch < 1
                || (steps != null && steps < 1)) {
            throw new IllegalArgumentException("minutes (a real number) and lr must be above 0, warmup and "
                                               + "balance_weight 0 or more, batch and steps at least 1");
        }
        if (trainLayers < 0) {
            throw new IllegalArgumentException("train_layers must be 0 (every weight) or more");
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
        map.put("balance_weight", balanceWeight);
        map.put("train_layers", trainLayers);
        map.put("seed", seed);
        return map;
    }
}
