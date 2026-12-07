package smalljson.support.cli;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import smalljson.Main;
import smalljson.math.Threads;
import smalljson.parts.data.Example;
import smalljson.parts.evaluation.Evaluator;
import smalljson.parts.evaluation.StrictScorer;
import smalljson.support.storage.Checkpoint;
import smalljson.support.storage.JsonlFile;
import smalljson.support.storage.ModelFiles;
import smalljson.text.Json;
import smalljson.text.PythonFormat;

/**
 * Test a model: does it turn each test message into exactly the right JSON? (Python: evaluate.py, with the same
 * options.) A message counts as right only if the whole JSON matches: every field, exact value, exact type.
 */
public final class Evaluate {
    public static final String USAGE = String.join("\n",
        "evaluate [--model " + ModelFiles.BASE_MODEL + "] [--before] --tests FILE ... [--train data/train.jsonl]",
        "         [--out FOLDER] [--batch 32] [--threads 8] [--limit 0]",
        "evaluate --rescore FOLDER ...       score saved answers again (no model needed)",
        "  --before   the untrained model, with instructions and 2 worked examples from --train",
        "  --out      folder for the answers and the summary (default: the model folder; for the downloaded model,",
        "             results_before with --before and results_base without)",
        "  --limit    test only the first N rows of each file");

    private Evaluate() {
    }

    /**
     * Where the answers and the summary go, unless --out says: a trained model's own folder; for the downloaded model,
     * results_before with --before and results_base without, so that neither run writes over the other. A --before
     * run never writes into a model folder: it would replace the trained model's answers.
     */
    static Path outputFolder(String model, boolean before, String out) {
        if (out != null) {
            return Path.of(out);
        }
        if (Files.isDirectory(Path.of(model)) && !before) {
            return Path.of(model);
        }
        return Path.of(before ? "results_before" : "results_base");
    }

    public static void run(String[] args) {
        Arguments options = new Arguments(args);
        String modelName = options.value("--model", ModelFiles.BASE_MODEL);
        boolean before = options.flag("--before");
        List<String> tests = options.list("--tests");
        List<String> rescore = options.list("--rescore");
        String train = options.value("--train", "data/train.jsonl");
        String outOption = options.value("--out", null);
        int batch = options.intValue("--batch", 32);
        int threads = options.intValue("--threads", 8);
        int limit = options.intValue("--limit", 0);
        options.positionals(0, 0);
        if (threads < 1) {
            throw new Arguments.UsageError("--threads must be at least 1");
        }
        Threads.use(threads);
        if (!rescore.isEmpty()) {
            for (String folder : rescore) {
                for (Map.Entry<String, Object> result : new StrictScorer().rescore(Path.of(folder)).entrySet()) {
                    if (result.getValue() instanceof Map) {
                        Map<?, ?> scores = (Map<?, ?>) result.getValue();
                        System.out.println(folder + " " + result.getKey() + ": exact "
                            + PythonFormat.percent((Double) scores.get("exact"), 1) + " | valid JSON "
                            + PythonFormat.percent((Double) scores.get("valid_json"), 0));
                    }
                }
            }
            return;
        }
        if (tests.isEmpty()) {
            throw new Arguments.UsageError("give --tests (or --rescore)");
        }
        List<String> names = new ArrayList<>();
        for (String test : tests) {
            names.add(outputName(test, limit));
        }
        Set<String> unique = new HashSet<>(names);
        if (batch < 1 || limit < 0 || unique.size() < names.size() || unique.contains("model")
                || unique.contains("before")) {
            throw new Arguments.UsageError("--batch must be at least 1 and --limit 0 or more, and the --tests files need "
                + "different names (their answers are saved by file name), other than model and before (the summary "
                + "uses those)");
        }
        Main.noteSpeed();
        Checkpoint checkpoint = new Checkpoint(ModelFiles.modelFolder(modelName));
        Checkpoint.Loaded loaded = checkpoint.load();
        List<Example> shots = before ? new JsonlFile(Path.of(train)).examples().subList(0, 2) : List.of();
        Evaluator evaluator = new Evaluator(loaded.model(), checkpoint.tokenizer(null), batch, 72, shots);
        Path out = outputFolder(modelName, before, outOption);  // a trial run (--limit) gets its own file names
        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("model", modelName);
        summary.put("before", before);
        try {
            Files.createDirectories(out);
            for (String test : tests) {
                String name = outputName(test, limit);
                Map<String, Object> result = evaluator.testFile(Path.of(test), out, limit);
                summary.put(name, result);
                List<String> fields = new ArrayList<>();
                for (Map.Entry<?, ?> field : ((Map<?, ?>) result.get("fields")).entrySet()) {
                    fields.add(field.getKey() + " " + PythonFormat.percent((Double) field.getValue(), 0));
                }
                System.out.println(name + ": exact " + PythonFormat.percent((Double) result.get("exact"), 1) + " of "
                    + result.get("rows") + " | valid JSON " + PythonFormat.percent((Double) result.get("valid_json"), 0)
                    + " | " + String.join("  ", fields) + " | " + smalljson.text.PythonFloat.repr(
                        (Double) result.get("seconds")) + " s");
            }
            String file = (before ? "summary_before" : "summary") + (limit > 0 ? "_first" + limit : "") + ".json";
            Files.writeString(out.resolve(file), Json.indent(summary, 1) + "\n", StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** The name a test's answers are saved under: the file name without .jsonl, and _firstN for a trial run. */
    static String outputName(String path, int limit) {
        String name = Path.of(path).getFileName().toString();
        String stem = name.contains(".") ? name.substring(0, name.lastIndexOf('.')) : name;
        return stem + (limit > 0 ? "_first" + limit : "");
    }
}
