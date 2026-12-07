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
import java.util.stream.Collectors;
import java.util.stream.Stream;

import smalljson.math.Threads;
import smalljson.parts.data.Example;
import smalljson.core.Training;
import smalljson.math.numbers.Rounding;
import smalljson.parts.data.PromptFormat;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.tokenizer.ByteLevelBpeTokenizer;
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
                for (Map.Entry<String, Object> result : rescore(Path.of(folder)).entrySet()) {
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
        Speed.note();
        Checkpoint checkpoint = new Checkpoint(ModelFiles.modelFolder(modelName));
        Checkpoint.Loaded loaded = checkpoint.load();
        List<Example> shots = before ? firstTwo(new JsonlFile(Path.of(train)).examples()) : List.of();
        ByteLevelBpeTokenizer tokenizer = checkpoint.tokenizer();
        Path out = outputFolder(modelName, before, outOption);  // a trial run (--limit) gets its own file names
        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("model", modelName);
        summary.put("before", before);
        try {
            Files.createDirectories(out);
            for (String test : tests) {
                String name = outputName(test, limit);
                Map<String, Object> result = testFile(loaded.model(), tokenizer, shots, batch, PromptFormat.MAX_ANSWER_TOKENS, Path.of(test), out,
                                                      limit);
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

    /**
     * Answers the messages of a test file, saves predictions_NAME.jsonl in outFolder, and returns the scores. limit 0
     * means every row; a positive limit, the first limit rows.
     */
    public static Map<String, Object> testFile(LanguageModel model, ByteLevelBpeTokenizer tokenizer,
                                               List<Example> shots, int batch, int maxNewTokens, Path path,
                                               Path outFolder, int limit) {
        if (limit < 0) {
            throw new IllegalArgumentException("limit must be 0 (every row) or more");
        }
        List<Example> examples = new JsonlFile(path).examples();
        if (limit > 0) {
            examples = examples.subList(0, Math.min(limit, examples.size()));
        }
        long started = System.nanoTime();
        PromptFormat format = new PromptFormat();
        List<String> prompts = new ArrayList<>();
        for (Example example : examples) {
            prompts.add(format.prompt(example.message(), shots));
        }
        List<Training.WrittenAnswer> written = Training.answers(model, tokenizer, prompts, batch, maxNewTokens);
        List<Map<String, Object>> rows = new ArrayList<>();
        for (int i = 0; i < examples.size(); i++) {
            Map<String, Object> row = new LinkedHashMap<>();
            row.put("message", examples.get(i).message());
            row.put("answer", examples.get(i).answer().toMap());
            row.put("output", written.get(i).text());
            row.put("finished", written.get(i).finished());
            rows.add(row);
        }
        Map<String, Object> result = Training.score(examples, written);
        result.put("seconds", Rounding.round((System.nanoTime() - started) / 1e9, 1));
        new JsonlFile(outFolder.resolve("predictions_" + outputName(path.toString(), limit) + ".jsonl")).writeRows(rows);
        return result;
    }

    /**
     * Scores the saved answers of a folder again (no model needed; StrictScorer, as Training.score uses it) and writes
     * summary_strict.json. Each file gets its own entry, so a short trial run's file is never mixed into the whole
     * test's score.
     */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> rescore(Path folder) {
        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("rescored_from", folder.toString());
        List<Path> files;
        try (Stream<Path> listing = Files.list(folder)) {
            files = listing.filter(p -> p.getFileName().toString().startsWith("predictions_")
                                        && p.getFileName().toString().endsWith(".jsonl"))
                .sorted().collect(Collectors.toList());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        for (Path file : files) {
            List<Map<String, Object>> answers = new ArrayList<>();
            List<String> outputs = new ArrayList<>();
            for (Map<String, Object> row : new JsonlFile(file).rows()) {
                answers.add((Map<String, Object>) row.get("answer"));
                outputs.add((String) row.get("output"));
            }
            String name = file.getFileName().toString();
            summary.put(name.substring("predictions_".length(), name.length() - ".jsonl".length()),
                        new StrictScorer().score(answers, outputs));
        }
        try {
            Files.writeString(folder.resolve("summary_strict.json"), Json.indent(summary, 1) + "\n",
                              StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return summary;
    }

    /** The worked examples for the untrained model's prompt: the first two rows, or fewer (as Python's [:2]). */
    static List<Example> firstTwo(List<Example> rows) {
        return rows.subList(0, Math.min(2, rows.size()));
    }

    /** The name a test's answers are saved under: the file name without .jsonl, and _firstN for a trial run. */
    static String outputName(String path, int limit) {
        String name = Path.of(path).getFileName().toString();
        int dot = name.lastIndexOf('.');  // as Python's Path.stem: names like .test and test. keep their dots
        String stem = dot > 0 && dot < name.length() - 1 ? name.substring(0, dot) : name;
        return stem + (limit > 0 ? "_first" + limit : "");
    }
}
