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
import smalljson.parts.kinds.ModelKinds;
import smalljson.parts.layers.Parameter;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.tokenizer.ByteLevelBpeTokenizer;
import smalljson.parts.training.TrainingSettings;
import smalljson.support.storage.Checkpoint;
import smalljson.support.storage.JsonlFile;
import smalljson.support.storage.ModelFiles;
import smalljson.text.Json;
import smalljson.text.PythonFormat;

/**
 * Fine-tune the small model on train.jsonl, on the CPU, and stop before the time limit (Python: train.py, with the
 * same options). Only the answer (the JSON) is scored, not the prompt. --model can also be a model folder of a kind
 * (loop or moe): training then continues it, --arch must name the same kind, and the folder's own settings are kept.
 */
public final class Train {
    public static final String USAGE = String.join("\n",
        "train [--data data] [--extra FILE ...] [--out model] [--model " + ModelFiles.BASE_MODEL + "]",
        "      [--arch dense|loop|moe|dynconv] [--loops 2] [--loop-start N] [--experts 4] [--topk 2] [--moe-every 2]",
        "      [--conv-where qkv|all] [--conv-rank 16] [--conv-width 4]",
        "      [--balance 0.01] [--steps N] [--minutes 9.5] [--batch 8] [--lr 2e-4] [--warmup 5]",
        "      [--schedule steps|time] [--train-layers 0] [--threads 8] [--seed 0] [--speedtest 0]",
        "  Examples:",
        "    train --data data --out model --steps 60 --minutes 9.5",
        "    train --arch moe --schedule time --minutes 8.5 --out model_moe   (trains until the time is up)",
        "    train --data data --speedtest 6                                  (time a few steps, save nothing)");

    /** The command-line option that holds each setting of a kind ("start" is --loop-start), for the run record. */
    private static final Map<String, String> OPTION_NAMES = Map.of("loops", "loops", "start", "loop_start",
                                                                   "experts", "experts", "topk", "topk",
                                                                   "every", "moe_every", "where", "conv_where",
                                                                   "rank", "conv_rank", "width", "conv_width");

    private Train() {
    }

    public static void run(String[] args) {
        Arguments options = new Arguments(args);
        Map<String, Object> o = new LinkedHashMap<>();  // the options, in the Python script's order and names
        o.put("data", options.value("--data", "data"));
        o.put("extra", options.list("--extra"));
        o.put("out", options.value("--out", "model"));
        o.put("model", options.value("--model", ModelFiles.BASE_MODEL));
        o.put("arch", options.value("--arch", "dense"));
        o.put("loops", options.intValue("--loops", 2));
        o.put("loop_start", options.optionalInt("--loop-start"));
        o.put("experts", options.intValue("--experts", 4));
        o.put("topk", options.intValue("--topk", 2));
        o.put("moe_every", options.intValue("--moe-every", 2));
        o.put("balance", options.doubleValue("--balance", 0.01));
        o.put("conv_where", options.value("--conv-where", "qkv"));
        o.put("conv_rank", options.intValue("--conv-rank", 16));
        o.put("conv_width", options.intValue("--conv-width", 4));
        o.put("steps", options.optionalInt("--steps"));
        o.put("minutes", options.doubleValue("--minutes", 9.5));
        o.put("batch", options.intValue("--batch", 8));
        o.put("lr", options.doubleValue("--lr", 2e-4));
        o.put("warmup", options.intValue("--warmup", 5));
        o.put("schedule", options.value("--schedule", "steps"));
        o.put("train_layers", options.intValue("--train-layers", 0));
        o.put("threads", options.intValue("--threads", 8));
        o.put("seed", options.intValue("--seed", 0));
        o.put("speedtest", options.intValue("--speedtest", 0));
        options.positionals(0, 0);
        String arch = (String) o.get("arch");
        if (!List.of("dense", "loop", "moe", "dynconv").contains(arch)) {
            throw new Arguments.UsageError("--arch must be dense, loop, moe or dynconv");
        }
        if (!List.of("steps", "time").contains(o.get("schedule"))) {
            throw new Arguments.UsageError("--schedule must be steps or time");
        }
        if ((Integer) o.get("threads") < 1) {
            throw new Arguments.UsageError("--threads must be at least 1");
        }
        // TrainingSettings.check checks these too; checking here as well stops a bad command before the slow
        // model load.
        if ((Integer) o.get("train_layers") != 0 && !arch.equals("dense")) {
            throw new Arguments.UsageError("--train-layers works with --arch dense only");
        }
        if ((Integer) o.get("train_layers") < 0) {
            throw new Arguments.UsageError("--train-layers must be 0 (every weight) or more");
        }
        double minutes = (Double) o.get("minutes");
        double lr = (Double) o.get("lr");
        double balance = (Double) o.get("balance");
        boolean finite = Double.isFinite(minutes) && Double.isFinite(lr) && Double.isFinite(balance);
        if (!finite || minutes <= 0 || lr <= 0 || (Integer) o.get("batch") < 1 || (Integer) o.get("speedtest") < 0
                || (Integer) o.get("warmup") < 0 || balance < 0 || (o.get("steps") != null && (Integer) o.get("steps") < 1)) {
            throw new Arguments.UsageError("--minutes (a real number) and --lr must be above 0, --batch and --steps at "
                                           + "least 1, and --speedtest, --warmup and --balance 0 or more");
        }
        if (o.get("steps") == null) {  // TrainingSettings decides: 60 steps for "steps", no limit for "time"
            TrainingSettings defaults = new TrainingSettings();
            defaults.schedule = (String) o.get("schedule");
            o.put("steps", defaults.plannedSteps());
        }
        Threads.use((Integer) o.get("threads"));
        Speed.note();

        long loading = System.nanoTime();
        Checkpoint base = new Checkpoint(ModelFiles.modelFolder((String) o.get("model")));
        Checkpoint.Loaded loaded = base.load();
        LanguageModel model = loaded.model();
        ModelKind kind = loaded.kind();
        if (kind.name().equals("dense")) {  // start a new kind from the dense model
            Map<String, Object> wanted = new LinkedHashMap<>();
            wanted.put("arch", arch);
            if (arch.equals("loop")) {
                wanted.put("loops", ((Integer) o.get("loops")).longValue());
                wanted.put("start", o.get("loop_start") == null ? null : ((Integer) o.get("loop_start")).longValue());
            } else if (arch.equals("moe")) {
                wanted.put("experts", ((Integer) o.get("experts")).longValue());
                wanted.put("topk", ((Integer) o.get("topk")).longValue());
                wanted.put("every", ((Integer) o.get("moe_every")).longValue());
            } else if (arch.equals("dynconv")) {
                wanted.put("where", o.get("conv_where"));
                wanted.put("rank", ((Integer) o.get("conv_rank")).longValue());
                wanted.put("width", ((Integer) o.get("conv_width")).longValue());
            }
            kind = ModelKinds.fromMap(wanted);
            kind.convert(model, (Integer) o.get("seed"));
        } else if (!kind.name().equals(arch)) {
            throw new Arguments.UsageError(o.get("model") + " is already a " + kind.name() + " model: give --arch "
                                           + kind.name() + " to train it further");
        } else {
            System.out.println("continuing the " + kind.name() + " model with its own settings "
                               + Json.dumps(kind.settings()));
        }
        TrainingSettings settings = new TrainingSettings();
        settings.steps = (Integer) o.get("steps");
        settings.minutes = minutes;
        settings.batch = (Integer) o.get("batch");
        settings.lr = lr;
        settings.warmup = (Integer) o.get("warmup");
        settings.schedule = (String) o.get("schedule");
        settings.balanceWeight = balance;
        settings.trainLayers = (Integer) o.get("train_layers");
        settings.seed = (Integer) o.get("seed");
        ByteLevelBpeTokenizer tokenizer = base.tokenizer();
        settings.check(kind, (Integer) o.get("speedtest"));
        long trainable = 0;
        for (Parameter weight : model.weightsToTrain(settings.trainLayers)) {
            trainable += weight.size();
        }
        String trained = settings.trainLayers != 0
            ? "top " + settings.trainLayers + " layers; the embeddings stay frozen" : "all";
        System.out.println("model " + o.get("model") + " as " + arch + ": "
            + PythonFormat.thousands(model.countWeights()) + " weights, training "
            + PythonFormat.thousands(trainable) + " (" + trained + "), " + o.get("threads") + " threads; loaded in "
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
        new Checkpoint(out).save(model, kind, base.folder().resolve("tokenizer.json"), false);
        // The record: the command line, with the kind's own settings written over it, so a continued loop or moe
        // model shows the settings it really has.
        for (Map.Entry<String, Object> setting : kind.settings().entrySet()) {
            o.put(OPTION_NAMES.get(setting.getKey()), setting.getValue());
        }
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
