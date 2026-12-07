package smalljson.parts.training;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import smalljson.math.numbers.Rounding;
import smalljson.parts.kinds.ModelKind;
import smalljson.parts.layers.Module;

/**
 * The record of a training run (Python: parts/training/run_log.py): one row per step, printed as it happens, and the
 * run record at the end. It only records; the core page decides when to stop.
 */
public final class RunLog {
    private final long started;
    private final List<Map<String, Object>> rows = new ArrayList<>();
    private String stop;

    /** started: System.nanoTime() when the steps began. stop: why the run ends if nothing stops it early. */
    public RunLog(long started, String stop) {
        this.started = started;
        this.stop = stop;
    }

    /** Why the run ended early. */
    public void stoppedBy(String reason) {
        stop = reason;
    }

    /** One step, kept for run.json and printed. The loss is the answer loss only, so the three kinds compare. */
    public void step(int step, float loss, double seconds, int tokens, double lr) {
        Map<String, Object> row = new LinkedHashMap<>();
        row.put("step", step + 1);
        row.put("loss", Rounding.round(loss, 4));
        row.put("seconds", Rounding.round(seconds, 2));
        row.put("tokens", tokens);
        row.put("lr", lr);
        rows.add(row);
        System.out.printf(Locale.ROOT, "step %4d  loss %.4f  %5.2f s  elapsed %6.1f s%n", step + 1, loss, seconds,
                          (System.nanoTime() - started) / 1e9);
        System.out.flush();
    }

    /** The run record, as run.json keeps it (the train job adds the command line's settings). */
    public Map<String, Object> record(Module model, ModelKind kind, TrainingSettings settings, int planned,
                                      int trainRows) {
        Map<String, Object> run = new LinkedHashMap<>();
        run.put("arch", kind.toMap());
        run.put("weights", String.format(Locale.ROOT, "%,d weights", model.countWeights()));
        run.put("steps_done", rows.size());
        run.put("steps_planned", planned);
        run.put("stop", stop);
        run.put("training_seconds", Rounding.round((System.nanoTime() - started) / 1e9, 1));
        run.put("examples_seen", rows.size() * settings.batch);
        run.put("train_rows", trainRows);
        run.put("training_settings", settings.toMap());
        run.put("log", rows);
        return run;
    }
}
