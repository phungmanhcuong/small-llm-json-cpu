package smalljson.support.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import smalljson.Main;
import smalljson.Repo;
import smalljson.math.Threads;
import smalljson.parts.data.Example;
import smalljson.parts.kinds.dense.Dense;
import smalljson.parts.layers.Init;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.model.ModelConfig;
import smalljson.support.practicedata.DatasetBuilder;
import smalljson.support.storage.Checkpoint;
import smalljson.support.storage.JsonlFile;
import smalljson.support.storage.ModelFiles;
import smalljson.support.storage.SafetensorsFile;
import smalljson.text.Json;

/**
 * The jobs of the command, end to end, on a tiny random model that uses the real tokenizer (Python:
 * tests/test_cli.py, which runs the scripts).
 */
class CliTest {
    @TempDir
    static Path lab;
    private final int threads = Threads.count();

    /** What a job printed, and its exit code. */
    record Output(int code, String out, String err) {
    }

    @BeforeAll
    static void makeTheLab() {  // a tiny dense model folder and a little data, shared by the tests below
        Init.seed(0);
        ModelConfig config = ModelConfig.builder()
            .hiddenSize(32)
            .intermediateSize(64)
            .numHiddenLayers(2)
            .numAttentionHeads(4)
            .numKeyValueHeads(2)
            .headDim(8)
            .build();
        new Checkpoint(lab.resolve("base")).save(new LanguageModel(config), new Dense(),
                                                 Repo.path("tests/fixtures/smollm2_tokenizer.json"), false);
        for (Map.Entry<String, List<Example>> file : new DatasetBuilder(5).makeFiles(16, 4, 0, 0, false).entrySet()) {
            new JsonlFile(lab.resolve("data").resolve(file.getKey() + ".jsonl")).write(file.getValue());
        }
    }

    @AfterEach
    void sameThreadsAgain() {
        Threads.use(threads);
    }

    static Output run(Object... args) {
        String[] words = new String[args.length];
        for (int i = 0; i < args.length; i++) {
            words[i] = args[i].toString();
        }
        PrintStream out = System.out;
        PrintStream err = System.err;
        ByteArrayOutputStream outBytes = new ByteArrayOutputStream();
        ByteArrayOutputStream errBytes = new ByteArrayOutputStream();
        System.setOut(new PrintStream(outBytes, true, StandardCharsets.UTF_8));
        System.setErr(new PrintStream(errBytes, true, StandardCharsets.UTF_8));
        try {
            int code = Main.run(words);
            return new Output(code, outBytes.toString(StandardCharsets.UTF_8), errBytes.toString(StandardCharsets.UTF_8));
        } finally {
            System.setOut(out);
            System.setErr(err);
        }
    }

    @SuppressWarnings("unchecked")
    static Map<String, Object> json(Path file) throws IOException {
        return (Map<String, Object>) Json.parse(Files.readString(file));
    }

    private static void trainMoe() {
        if (!Files.exists(lab.resolve("moe/run.json"))) {
            Output done = run("train", "--data", lab.resolve("data"), "--model", lab.resolve("base"), "--out",
                              lab.resolve("moe"), "--arch", "moe", "--steps", "2", "--batch", "4", "--threads", "2");
            assertEquals(0, done.code(), done.err());
        }
    }

    @Test
    void aNewModelFromScratchTrains() throws IOException {  // random weights, then train like any model folder
        Output made = run("new-model", "--size", "tiny", "--out", lab.resolve("scratch"), "--seed", "3",
                          "--tokenizer", Repo.path("tests/fixtures/smollm2_tokenizer.json"));
        assertEquals(0, made.code(), made.err());
        Output done = run("train", "--data", lab.resolve("data"), "--model", lab.resolve("scratch"), "--out",
                          lab.resolve("scratch_trained"), "--lr", "1e-3", "--steps", "2", "--batch", "4",
                          "--threads", "2");
        assertEquals(0, done.code(), done.err());
        Map<String, Object> record = json(lab.resolve("scratch_trained/run.json"));
        assertEquals(2L, ((Number) record.get("steps_done")).longValue());
    }

    @Test
    @SuppressWarnings("unchecked")
    void trainADynamicConvolutionModel() throws IOException {  // its settings are recorded with the run
        Output done = run("train", "--data", lab.resolve("data"), "--model", lab.resolve("base"), "--out",
                          lab.resolve("dynconv"), "--arch", "dynconv", "--conv-where", "all", "--conv-rank", "4",
                          "--steps", "2", "--batch", "4", "--threads", "2");
        assertEquals(0, done.code(), done.err());
        Map<String, Object> record = json(lab.resolve("dynconv/run.json"));
        Map<String, Object> arch = (Map<String, Object>) record.get("arch");
        assertEquals("dynconv", arch.get("arch"));
        assertEquals("all", arch.get("where"));
        assertEquals(4L, ((Number) arch.get("rank")).longValue());
        assertEquals(2L, ((Number) record.get("steps_done")).longValue());
    }

    @Test
    @SuppressWarnings("unchecked")
    void trainANewKindThenContinueIt() throws IOException {
        trainMoe();
        Map<String, Object> record = json(lab.resolve("moe/run.json"));
        assertEquals("moe", ((Map<String, Object>) record.get("arch")).get("arch"));
        assertEquals(2L, record.get("steps_done"));
        assertEquals("moe", new Checkpoint(lab.resolve("moe")).kind().name());
        Output again = run("train", "--data", lab.resolve("data"), "--model", lab.resolve("moe"), "--arch", "moe",
                           "--speedtest", "1", "--batch", "4", "--threads", "2");
        assertEquals(0, again.code(), again.err());
        assertTrue(again.out().contains("SPEED"));
    }

    @Test
    void aModelOfAnotherKindIsRefused() {
        trainMoe();
        Output refused = run("train", "--data", lab.resolve("data"), "--model", lab.resolve("moe"), "--out",
                             lab.resolve("wrong"), "--steps", "1");
        assertEquals(2, refused.code());
        assertTrue(refused.err().contains("already a moe model"));
        assertFalse(Files.exists(lab.resolve("wrong")));
    }

    @Test
    @SuppressWarnings("unchecked")
    void theRecordKeepsTheSettingsReallyUsed() throws IOException {
        trainMoe();
        Output done = run("train", "--data", lab.resolve("data"), "--model", lab.resolve("moe"), "--out",
                          lab.resolve("moe_more"), "--arch", "moe", "--experts", "8", "--steps", "1", "--batch", "4",
                          "--threads", "2");
        assertEquals(0, done.code(), done.err());
        Map<String, Object> more = (Map<String, Object>) json(lab.resolve("moe_more/run.json")).get("settings");
        assertEquals(4L, more.get("experts"));  // continuing a 4-expert model trains 4 experts, whatever --experts says
        Map<String, Object> record = json(lab.resolve("moe/run.json"));
        assertEquals(0.01, ((Map<String, Object>) record.get("settings")).get("balance"));
        assertEquals(0.01, ((Map<String, Object>) record.get("training_settings")).get("balance_weight"));
        assertEquals("java", record.get("implementation"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void theClockScheduleIsNotCappedAt60StepsAndBadValuesAreRefused() throws IOException {
        Output done = run("train", "--data", lab.resolve("data"), "--model", lab.resolve("base"), "--out",
                          lab.resolve("clock"), "--schedule", "time", "--minutes", "0.02", "--batch", "4", "--threads",
                          "2");
        assertEquals(0, done.code(), done.err());
        Map<String, Object> record = json(lab.resolve("clock/run.json"));
        assertTrue((Long) ((Map<String, Object>) record.get("settings")).get("steps") > 60);
        assertTrue(((String) record.get("stop")).startsWith("time limit"));
        for (String[] bad : new String[][] {{"--speedtest", "-1"}, {"--steps", "0"}, {"--minutes", "nan"},
                                             {"--lr=-2e-4"}, {"--warmup", "-1"}, {"--balance", "-0.01"}}) {
            List<Object> args = new ArrayList<>(List.of("train", "--data", lab.resolve("data"), "--model",
                                                        lab.resolve("base")));
            args.addAll(List.of((Object[]) bad));
            Output refused = run(args.toArray());
            assertEquals(2, refused.code(), String.join(" ", bad));
            assertTrue(refused.err().contains("--lr must be above 0"), String.join(" ", bad));
        }
        for (String[] bad : new String[][] {{"--steps", "abc"}, {"--arch", "loop", "--loop-start", "2.5"},
                                             {"--train-layers", "-1"}}) {
            List<Object> args = new ArrayList<>(List.of("train", "--data", lab.resolve("data"), "--model",
                                                        lab.resolve("base")));
            args.addAll(List.of((Object[]) bad));
            Output refused = run(args.toArray());  // a usage error, not a crash
            assertEquals(2, refused.code(), String.join(" ", bad));
            assertTrue(refused.err().contains(bad[bad.length - 2]), String.join(" ", bad));
        }
    }

    @Test
    void theUntrainedModelTakesTheWorkedExamplesThereAre() {  // as Python's [:2]: a file with 1 row gives 1
        List<Example> rows = new DatasetBuilder(1).makeFiles(3, 200, 0, 0, true).get("train");
        assertEquals(2, Evaluate.firstTwo(rows).size());
        assertEquals(1, Evaluate.firstTwo(rows.subList(0, 1)).size());
        assertEquals(0, Evaluate.firstTwo(List.of()).size());
    }

    @Test
    void answersAreSavedUnderTheTestFilesName() {  // as Python's Path.stem
        assertEquals("test_new", Evaluate.outputName("data/test_new.jsonl", 0));
        assertEquals("test_new_first10", Evaluate.outputName("data/test_new.jsonl", 10));
        assertEquals(".test", Evaluate.outputName("data/.test", 0));  // a name that starts with a dot keeps it
        assertEquals("test.", Evaluate.outputName("data/test.", 0));  // and one that ends with a dot
    }

    @Test
    @SuppressWarnings("unchecked")
    void evaluateWritesAnswersAndScoresAndATrialKeepsTheFullResults() throws IOException {
        Path test = lab.resolve("data/test_same.jsonl");
        Output done = run("evaluate", "--model", lab.resolve("base"), "--tests", test, "--out", lab.resolve("results"),
                          "--batch", "2", "--threads", "2");
        assertEquals(0, done.code(), done.err());
        assertEquals(4L, ((Map<String, Object>) json(lab.resolve("results/summary.json")).get("test_same")).get("rows"));
        assertEquals(4, new JsonlFile(lab.resolve("results/predictions_test_same.jsonl")).rows().size());
        Path trial = lab.resolve("trial");
        Files.createDirectories(trial);
        try (Stream<Path> files = Files.list(lab.resolve("base"))) {
            for (Path file : files.toArray(Path[]::new)) {
                Files.copy(file, trial.resolve(file.getFileName()));
            }
        }
        assertEquals(0, run("evaluate", "--model", trial, "--tests", test, "--threads", "2").code());
        byte[] summary = Files.readAllBytes(trial.resolve("summary.json"));
        byte[] answers = Files.readAllBytes(trial.resolve("predictions_test_same.jsonl"));
        assertEquals(0, run("evaluate", "--model", trial, "--tests", test, "--limit", "2", "--threads", "2").code());
        assertTrue(java.util.Arrays.equals(summary, Files.readAllBytes(trial.resolve("summary.json"))));
        assertTrue(java.util.Arrays.equals(answers, Files.readAllBytes(trial.resolve("predictions_test_same.jsonl"))));
        assertTrue(Files.exists(trial.resolve("summary_first2.json")));
    }

    @Test
    void evaluateRefusesBadOptions() {
        Path test = lab.resolve("data/test_same.jsonl");
        Object[][] bad = {{"--tests", test, "--batch", "0"}, {"--tests", test, "--limit", "-1"},
                          {"--tests", test, lab.resolve("copy/test_same.jsonl")}, {"--tests", lab.resolve("model.jsonl")},
                          {"--tests", lab.resolve("before.jsonl")}};
        for (Object[] options : bad) {
            List<Object> args = new ArrayList<>(List.of("evaluate", "--model", lab.resolve("base"), "--threads", "2"));
            args.addAll(List.of(options));
            Output refused = run(args.toArray());
            assertEquals(2, refused.code());
            assertTrue(refused.err().contains("--batch must be at least 1"));
            assertTrue(refused.err().contains("other than model and before"));
        }
        assertEquals(2, run("evaluate", "--model", lab.resolve("base")).code());  // no tests
    }

    @Test
    void theOutputFolderKeepsBeforeAndBaseApart() {
        assertEquals(Path.of("results_before"), Evaluate.outputFolder(ModelFiles.BASE_MODEL, true, null));
        assertEquals(Path.of("results_base"), Evaluate.outputFolder(ModelFiles.BASE_MODEL, false, null));
        assertEquals(lab, Evaluate.outputFolder(lab.toString(), false, null));  // a model folder keeps its own answers
        assertEquals(Path.of("results_before"), Evaluate.outputFolder(lab.toString(), true, null));
        assertEquals(Path.of("mine"), Evaluate.outputFolder(lab.toString(), true, "mine"));
    }

    @Test
    void exportPacksAHalfSizeModelAndTryAnswers() throws IOException {
        trainMoe();
        Path release = lab.resolve("release");
        Output done = run("export", lab.resolve("moe"), release);
        assertEquals(0, done.code(), done.err());
        assertTrue(done.out().contains("MB"));
        Map<String, Object> header = new SafetensorsFile(release.resolve("model.safetensors")).header();
        assertEquals("BF16", ((Map<?, ?>) header.get("model.embed_tokens.weight")).get("dtype"));
        assertTrue(Files.exists(release.resolve("training_run.json")));
        assertEquals(2, run("export", lab.resolve("moe"), release).code());  // an existing folder is never changed
        Output tried = run("try", release, "Pick up 3 boxes from Mill Lane tomorrow at 5 pm");
        assertEquals(0, tried.code(), tried.err());
        assertTrue(tried.out().startsWith("> Pick up 3 boxes from Mill Lane tomorrow at 5 pm\n"));
    }

    @Test
    void makeResultsChecksTheTablesAgainstRuns() throws IOException {
        Output current = run("make-results", "--check", "--root", Repo.path("."));
        assertEquals(0, current.code(), current.err());
        Path copy = lab.resolve("repo");  // a copy whose README table lost a row
        Files.createDirectories(copy.resolve("docs/learn"));
        for (String file : List.of("README.md", "docs/learn/08-experiments.md", "docs/learn/05-training.md")) {
            Files.copy(Repo.path(file), copy.resolve(file));
        }
        Files.createSymbolicLink(copy.resolve("runs"), Repo.path("runs").toAbsolutePath());
        String readme = Files.readString(copy.resolve("README.md"));
        int row = readme.indexOf("| r2 |");
        Files.writeString(copy.resolve("README.md"), readme.substring(0, row) + readme.substring(readme.indexOf('\n', row) + 1));
        Output stale = run("make-results", "--check", "--root", copy);
        assertEquals(1, stale.code());
        assertTrue(stale.err().contains("README.md"));
        assertEquals(0, run("make-results", "--root", copy).code());  // rebuilding puts the row back
        assertEquals(Files.readString(Repo.path("README.md")), Files.readString(copy.resolve("README.md")));
    }
}
