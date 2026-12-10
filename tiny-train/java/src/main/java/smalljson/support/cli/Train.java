package smalljson.support.cli;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import smalljson.core.Training;
import smalljson.math.Threads;
import smalljson.parts.data.Example;
import smalljson.parts.kinds.ModelKind;
import smalljson.parts.layers.Parameter;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.tokenizer.ByteLevelBpeTokenizer;
import smalljson.parts.training.TrainingSettings;
import smalljson.support.storage.Checkpoint;
import smalljson.support.storage.JsonlFile;
import smalljson.text.Json;
import smalljson.text.PythonFormat;

/**
 * Train a model on train.jsonl, on the CPU, and stop before the time limit (Python: train.py, with the same options
 * for the dense kind). Only the answer (the JSON) is scored, not the prompt. --model is a model folder: a new one
 * from the new-model job, or a trained one, which training then continues.
 */
public final class Train {
    public static final String USAGE = String.join("\n",
        "train --model FOLDER [--data data] [--extra FILE ...] [--out model]",
        "      [--steps N] [--minutes 9.5] [--batch 8] [--lr 2e-4] [--warmup 5]",
        "      [--schedule steps|time] [--threads 8] [--seed 0] [--speedtest 0]",
        "  Examples:",
        "    train --model base_tiny --data data_big --extra gemini/gemini_train.jsonl --out tiny_dense \\",
        "          --lr 0.001 --warmup 100 --batch 32 --steps 3000 --minutes 600      (the tiny model, from scratch)",
        "    train --model base_tiny --data data_big --batch 32 --speedtest 6         (time a few steps, save nothing)");

    private Train() {
    }

    public static void run(String[] args) {
        Arguments options = new Arguments(args);
        Map<String, Object> o = new LinkedHashMap<>();  // the options, in the Python script's order and names
        o.put("data", options.value("--data", "data"));
        o.put("extra", options.list("--extra"));
        o.put("out", options.value("--out", "model"));
        o.put("model", options.value("--model", null));
        o.put("steps", options.optionalInt("--steps"));
        o.put("minutes", options.doubleValue("--minutes", 9.5));
        o.put("batch", options.intValue("--batch", 8));
        o.put("lr", options.doubleValue("--lr", 2e-4));
        o.put("warmup", options.intValue("--warmup", 5));
        o.put("schedule", options.value("--schedule", "steps"));
        o.put("threads", options.intValue("--threads", 8));
        o.put("seed", options.intValue("--seed", 0));
        o.put("speedtest", options.intValue("--speedtest", 0));
        options.positionals(0, 0);
        if (o.get("model") == null) {
            throw new Arguments.UsageError("--model is needed: a model folder (make a new one with the new-model job)");
        }
        if (!List.of("steps", "time").contains(o.get("schedule"))) {
            throw new Arguments.UsageError("--schedule must be steps or time");
        }
        if ((Integer) o.get("threads") < 1) {
            throw new Arguments.UsageError("--threads must be at least 1");
        }
        // TrainingSettings.check checks these too; checking here as well stops a bad command before the model load.
        double minutes = (Double) o.get("minutes");
        double lr = (Double) o.get("lr");
        boolean finite = Double.isFinite(minutes) && Double.isFinite(lr);
        if (!finite || minutes <= 0 || lr <= 0 || (Integer) o.get("batch") < 1 || (Integer) o.get("speedtest") < 0
                || (Integer) o.get("warmup") < 0 || (o.get("steps") != null && (Integer) o.get("steps") < 1)) {
            throw new Arguments.UsageError("--minutes (a real number) and --lr must be above 0, --batch and --steps at "
                                           + "least 1, and --speedtest and --warmup 0 or more");
        }
        if (o.get("steps") == null) {  // TrainingSettings decides: 60 steps for "steps", no limit for "time"
            TrainingSettings defaults = new TrainingSettings();
            defaults.schedule = (String) o.get("schedule");
            o.put("steps", defaults.plannedSteps());
        }
        Threads.use((Integer) o.get("threads"));
        Speed.note();

        long loading = System.nanoTime();
        Checkpoint base = new Checkpoint(Path.of((String) o.get("model")));
        Checkpoint.Loaded loaded = base.load();
        LanguageModel model = loaded.model();
        ModelKind kind = loaded.kind();
        TrainingSettings settings = new TrainingSettings();
        settings.steps = (Integer) o.get("steps");
        settings.minutes = minutes;
        settings.batch = (Integer) o.get("batch");
        settings.lr = lr;
        settings.warmup = (Integer) o.get("warmup");
        settings.schedule = (String) o.get("schedule");
        settings.seed = (Integer) o.get("seed");
        ByteLevelBpeTokenizer tokenizer = base.tokenizer();
        settings.check((Integer) o.get("speedtest"));
        long trainable = 0;
        for (Parameter weight : model.weightsToTrain()) {
            trainable += weight.size();
        }
        System.out.println("model " + o.get("model") + " as " + kind.name() + ": "
            + PythonFormat.thousands(model.countWeights()) + " weights, training "
            + PythonFormat.thousands(trainable) + " (all), " + o.get("threads") + " threads; loaded in "
            + PythonFormat.fixed((System.nanoTime() - loading) / 1e9, 1) + " s");

        List<Example> examples = new ArrayList<>(new JsonlFile(Path.of((String) o.get("data")).resolve("train.jsonl"))
                                                     .examples());
        for (Object extra : (List<?>) o.get("extra")) {
            examples.addAll(new JsonlFile(Path.of((String) extra)).examples());
        }
        int speedtest = (Integer) o.get("speedtest");
        Map<String, Object> run = Training.fineTune(model, kind, tokenizer, examples, settings, speedtest);
        @SuppressWarnings("unchecked")
        List<Map<String, Object>> log = (List<Map<String, Object>>) run.get("log");
        if (speedtest > 0) {
            List<Map<String, Object>> timed = log.size() > 1 ? log.subList(1, log.size()) : log;
            double total = 0;
            for (Map<String, Object> row : timed) {
                total += (Double) row.get("seconds");
            }
            String which = log.size() > 1 ? "mean of " + timed.size() + " steps after the first"
                                          : "the first step only, which also includes one-time setup";
            System.out.println("SPEED " + PythonFormat.fixed(total / timed.size(), 2) + " s per step of "
                               + settings.batch + " examples (" + which + ")");
            return;
        }
        Path out = Path.of((String) o.get("out"));
        new Checkpoint(out).save(model, kind, base.folder().resolve("tokenizer.json"));
        Map<String, Object> record = new LinkedHashMap<>();
        record.put("model", o.get("model"));
        record.putAll(run);
        record.put("settings", o);
        record.put("implementation", "java");  // the Python version's records have no such entry
        try {
            Files.writeString(out.resolve("run.json"), Json.indent(record, 1) + "\n", StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        System.out.println("DONE " + run.get("steps_done") + " steps, " + run.get("examples_seen") + " examples in "
            + PythonFormat.fixed((Double) run.get("training_seconds") / 60, 2) + " min (" + run.get("stop")
            + "); saved to " + out);
    }
}
