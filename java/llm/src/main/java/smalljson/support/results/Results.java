package smalljson.support.results;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import smalljson.math.numbers.Rounding;
import smalljson.text.Json;
import smalljson.text.PythonFormat;

/**
 * The README results table and the training charts, built from the files in runs/, so they cannot drift from the
 * evidence (Python: support/results.py). runs/NAME/ holds, for each model: run.json (settings, the loss at every step,
 * the training time; missing for the untrained model), predictions_*.jsonl and summary_strict.json (the scores).
 */
public final class Results {
    private Results() {
    }

    static final List<String> TESTS = List.of("test_same", "test_new", "gemini_test");
    /** Plain descriptions of the runs, in the order the table shows them. Text only: every number comes from runs/. */
    static final Map<String, String> NOTES = new LinkedHashMap<>();

    static {
        NOTES.put("before", "the untrained model, with instructions and 2 worked examples in the prompt");
        NOTES.put("r1", "first training run: code-written data");
        NOTES.put("r2", "run 1 plus 400 messages written by Gemini");
        NOTES.put("r3", "code data v2: made-up place names and more \"quarter to\" times");
        NOTES.put("r4", "both fixes: code data v2 plus the Gemini messages");
        NOTES.put("dense_c1", "comparison 1: dense");
        NOTES.put("loop_v1", "comparison 1: first looped design (it failed)");
        NOTES.put("moe_c1", "comparison 1: mixture of experts");
        NOTES.put("dense_c2", "comparison 2 (fixed code): dense");
        NOTES.put("loop_v2", "comparison 2 (fixed code): gated looped design");
        NOTES.put("moe_c2", "comparison 2 (fixed code): mixture of experts");
        NOTES.put("dense_c3", "comparison 3 (NumPy, no PyTorch): dense");
        NOTES.put("loop_c3", "comparison 3 (NumPy, no PyTorch): gated looped design");
        NOTES.put("moe_c3", "comparison 3 (NumPy, no PyTorch): mixture of experts");
        NOTES.put("dense_java", "comparison 3 in Java (the java/ folder): dense");
        NOTES.put("loop_java", "comparison 3 in Java (the java/ folder): gated looped design");
        NOTES.put("moe_java", "comparison 3 in Java (the java/ folder): mixture of experts");
        NOTES.put("check_same_steps", "check: NumPy with exactly the 139 steps and learning rates of dense_c2");
        NOTES.put("check_same_steps_pytorch", "check: PyTorch with the same 139 steps (version 0.2 before NumPy)");
        NOTES.put("check_nudge_1", "check: NumPy, same steps, start weights changed by 1 part in 10,000");
        NOTES.put("check_nudge_2", "check: as above, with other random changes");
        NOTES.put("check_nudge_pytorch", "check: PyTorch, same steps, start weights changed by 1 part in 10,000");
        NOTES.put("check_exact_math", "check: NumPy, same steps, every number in 64 bits (the exact math)");
    }

    static Object readJson(Path path) {
        try {
            return Json.parse(Files.readString(path, StandardCharsets.UTF_8));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** One folder of runs/: what was trained, how long, and the scores. */
    public static final class RunRecord {
        final String name;
        final Map<String, Object> scores;
        final Map<String, Object> run;

        @SuppressWarnings("unchecked")
        public RunRecord(Path folder) {
            name = folder.getFileName().toString();
            scores = (Map<String, Object>) readJson(folder.resolve("summary_strict.json"));
            Path runFile = folder.resolve("run.json");
            run = Files.exists(runFile) ? (Map<String, Object>) readJson(runFile) : null;
        }

        @SuppressWarnings("unchecked")
        String kind() {
            if (run == null) {
                return "dense";
            }
            Object kind = ((Map<String, Object>) run.get("settings")).getOrDefault("arch", "dense");
            if ("loop".equals(kind)) {  // two designs: v1 kept every second layer; v2 adds gated passes
                Object arch = run.get("arch");
                boolean gated = arch instanceof Map && ((Map<String, Object>) arch).containsKey("start");
                return gated ? "loop v2 (gated)" : "loop v1 (half the layers x 2)";
            }
            return (String) kind;
        }

        @SuppressWarnings("unchecked")
        String trainingData() {
            if (run == null) {
                return "nothing";
            }
            Map<String, Object> settings = (Map<String, Object>) run.get("settings");
            String data = (String) settings.get("data");
            String folder = Path.of(data).getFileName() == null ? data : Path.of(data).getFileName().toString();
            String text = folder.equals("data") ? "3,000 code-written"
                : folder.equals("data_v2") ? "3,000 code-written v2 (made-up places, more \"quarter to\")" : data;
            Object extra = settings.get("extra");
            boolean withGemini = extra instanceof List ? !((List<?>) extra).isEmpty() : extra != null
                && !Boolean.FALSE.equals(extra) && !"".equals(extra);
            return withGemini ? text + " + 400 Gemini-written" : text;
        }

        @SuppressWarnings("unchecked")
        List<String> cells() {
            List<String> cells = new ArrayList<>(List.of(name, NOTES.getOrDefault(name, ""), kind(), trainingData()));
            if (run != null) {
                cells.add(PythonFormat.thousands(((Number) run.get("examples_seen")).longValue()));
                cells.add(PythonFormat.fixed(((Number) run.get("training_seconds")).doubleValue() / 60, 1) + " min");
            } else {
                cells.addAll(List.of("-", "-"));
            }
            for (String test : TESTS) {
                cells.add(scores.containsKey(test)
                    ? PythonFormat.fixed(100 * ((Number) ((Map<String, Object>) scores.get(test)).get("exact"))
                        .doubleValue(), 1) + "%"
                    : "-");
            }
            return cells;
        }

        @SuppressWarnings("unchecked")
        List<Map<String, Object>> log() {
            return (List<Map<String, Object>>) run.get("log");
        }
    }

    /** Text between two markers in a Markdown file, built from runs/ by markdown(). */
    public abstract static class GeneratedBlock {
        final Path runs;
        public final Path document;
        private final String start;
        private final String end;

        GeneratedBlock(Path runs, Path document, String start, String end) {
            this.runs = runs;
            this.document = document;
            this.start = start;
            this.end = end;
        }

        abstract String markdown();

        private String text() {
            try {
                return Files.readString(document, StandardCharsets.UTF_8);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }

        String updated() {
            String text = text();
            int open = text.indexOf(start);
            int close = text.indexOf(end, open + start.length());
            if (open < 0 || close < 0) {
                throw new IllegalArgumentException(document + ": the markers " + start + " and " + end + " are missing");
            }
            return text.substring(0, open) + start + "\n" + markdown() + "\n" + end + text.substring(close + end.length());
        }

        public boolean isCurrent() {
            return updated().equals(text());
        }

        public void write() {
            try {
                Files.writeString(document, updated(), StandardCharsets.UTF_8);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }
    }

    /**
     * The results table of the README and lesson 8. The checks (runs named check_..., which test an explanation rather
     * than train a model to use) are listed only where checks is true: in lesson 8.
     */
    public static final class ResultsTable extends GeneratedBlock {
        static final List<String> HEADER = List.of("Run", "What it is", "Kind", "Trained on", "Examples seen",
                                                   "Training time", "Same patterns", "New patterns and places",
                                                   "Gemini-written");
        private final boolean checks;

        public ResultsTable(Path runs, Path document, boolean checks) {
            super(runs, document, "<!-- results:start -->", "<!-- results:end -->");
            this.checks = checks;
        }

        List<RunRecord> records() {
            List<String> order = new ArrayList<>(NOTES.keySet());
            List<Path> folders;
            try (Stream<Path> listing = Files.list(runs)) {
                folders = listing.filter(Files::isDirectory)  // runs/environment.txt is not a run
                    .filter(p -> checks || !p.getFileName().toString().startsWith("check_"))
                    .collect(Collectors.toList());
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            folders.sort((a, b) -> {
                String x = a.getFileName().toString();
                String y = b.getFileName().toString();
                int byOrder = Integer.compare(order.contains(x) ? order.indexOf(x) : order.size(),
                                              order.contains(y) ? order.indexOf(y) : order.size());
                return byOrder != 0 ? byOrder : x.compareTo(y);
            });
            List<RunRecord> records = new ArrayList<>();
            for (Path folder : folders) {
                records.add(new RunRecord(folder));
            }
            return records;
        }

        @Override
        String markdown() {
            List<String> lines = new ArrayList<>();
            lines.add("| " + String.join(" | ", HEADER) + " |");
            lines.add("|" + "---|".repeat(HEADER.size()));
            for (RunRecord record : records()) {
                lines.add("| " + String.join(" | ", record.cells()) + " |");
            }
            return String.join("\n", lines);
        }
    }

    /**
     * Line charts of comparison 2 (the same 8.5 minutes for each kind): the answer loss at every step, and the learning
     * rate. Mermaid draws them from the numbers in each run.json.
     */
    public static final class TrainingCharts extends GeneratedBlock {
        static final String[][] RUN_LABELS = {{"dense_c2", "dense"}, {"loop_v2", "gated looped"},
                                        {"moe_c2", "mixture of experts"}};
        static final String LINE_COLOUR =
            "%%{init: {\"themeVariables\": {\"xyChart\": {\"plotColorPalette\": \"#1f6feb\"}}}}%%";

        public TrainingCharts(Path runs, Path document) {
            super(runs, document, "<!-- charts:start -->", "<!-- charts:end -->");
        }

        static String chart(String title, String yName, List<Double> values, int top) {
            List<String> numbers = new ArrayList<>();
            for (double value : values) {
                numbers.add(PythonFormat.g(value));
            }
            return String.join("\n", List.of("```mermaid", LINE_COLOUR, "xychart-beta", "    title \"" + title + "\"",
                "    x-axis \"training step\" 1 --> " + values.size(), "    y-axis \"" + yName + "\" 0 --> " + top,
                "    line [" + String.join(", ", numbers) + "]", "```"));
        }

        @Override
        @SuppressWarnings("unchecked")
        String markdown() {
            List<String> parts = new ArrayList<>();
            for (String[] entry : RUN_LABELS) {
                List<Double> losses = new ArrayList<>();
                for (Map<String, Object> row : new RunRecord(runs.resolve(entry[0])).log()) {
                    losses.add(((Number) row.get("loss")).doubleValue());
                }
                parts.add(chart(entry[1] + " (" + entry[0] + "): answer loss at each step", "loss", losses, 2));
            }
            RunRecord dense = new RunRecord(runs.resolve("dense_c2"));
            double peak = ((Number) ((Map<String, Object>) dense.run.get("settings")).get("lr")).doubleValue();
            List<Double> shares = new ArrayList<>();
            for (Map<String, Object> row : dense.log()) {
                shares.add(Rounding.round(((Number) row.get("lr")).doubleValue() / peak, 3));
            }
            parts.add(chart("dense (dense_c2): learning rate as a share of its peak", "share of peak", shares, 1));
            return String.join("\n\n", parts);
        }
    }
}
