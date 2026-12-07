package smalljson.parts.training;

import java.util.LinkedHashMap;
import java.util.Map;

/** Every number that steers a training run (Python: TrainingSettings in training.py), with the same defaults. */
public final class TrainingSettings {
    /** Planned optimizer steps; null means 60 for schedule "steps" and no limit for "time". */
    public Integer steps = null;
    /** Hard limit for the training loop. */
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
