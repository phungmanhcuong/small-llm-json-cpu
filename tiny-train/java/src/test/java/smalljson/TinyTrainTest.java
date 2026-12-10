package smalljson;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import smalljson.core.Training;
import smalljson.math.Tensor;
import smalljson.math.Threads;
import smalljson.parts.layers.Init;
import smalljson.parts.layers.Parameter;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.model.ModelConfig;
import smalljson.parts.training.Batch;
import smalljson.support.cli.NewModel;
import smalljson.text.Json;

/**
 * The two jobs end to end, on the real tiny model with the real tokenizer, and a check of the gradients. The
 * tokenizer file is the repo's (tests/fixtures/smollm2_tokenizer.json); the 16 examples are tiny-train/sample.
 */
class TinyTrainTest {
    @TempDir
    static Path lab;
    private final int threads = Threads.count();

    /** What a job printed, and its exit code. */
    record Output(int code, String out, String err) {
    }

    @AfterEach
    void sameThreadsAgain() {
        Threads.use(threads);
    }

    /** A file of the repo, given by its path from the top folder (the folder with tiny-train/ and tests/). */
    static Path repo(String relative) {
        Path folder = Path.of("").toAbsolutePath();
        while (folder != null) {
            if (Files.isDirectory(folder.resolve("tiny-train")) && Files.isDirectory(folder.resolve("tests/fixtures"))) {
                return folder.resolve(relative);
            }
            folder = folder.getParent();
        }
        throw new IllegalStateException("run the tests from inside the repo (the folder with tiny-train/ and tests/)");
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

    private static Output newModel(String folder, int seed) {
        return run("new-model", "--size", "tiny", "--out", lab.resolve(folder), "--seed", seed, "--tokenizer",
                   repo("tests/fixtures/smollm2_tokenizer.json"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void aNewTinyModelTrains() throws IOException {  // random weights, then the loss falls step after step
        Output made = newModel("scratch", 0);
        assertEquals(0, made.code(), made.err());
        assertTrue(made.out().contains("5,124,960 weights"), made.out());
        Output done = run("train", "--data", repo("tiny-train/sample"), "--model", lab.resolve("scratch"), "--out",
                          lab.resolve("trained"), "--lr", "1e-3", "--warmup", "2", "--steps", "6", "--batch", "8",
                          "--threads", "2");
        assertEquals(0, done.code(), done.err());
        Map<String, Object> record = (Map<String, Object>) Json.parse(Files.readString(lab.resolve("trained/run.json")));
        assertEquals(6L, ((Number) record.get("steps_done")).longValue());
        assertEquals("5,124,960 weights", record.get("weights"));
        List<Map<String, Object>> log = (List<Map<String, Object>>) record.get("log");
        double first = ((Number) log.get(0).get("loss")).doubleValue();
        double last = ((Number) log.get(5).get("loss")).doubleValue();
        // A new model gives every token about the same chance: the loss starts near ln(49,152) = 10.80.
        assertEquals(Math.log(49152), first, 0.15);
        assertTrue(last < first - 0.3, "the loss must fall: " + first + " then " + last);
        for (String file : List.of("config.json", "arch.json", "tokenizer.json", "model.safetensors")) {
            assertTrue(Files.exists(lab.resolve("trained").resolve(file)), file);
        }
    }

    @Test
    void theSameSeedGivesTheSameNewModel() throws IOException {
        assertEquals(0, newModel("a", 7).code());
        assertEquals(0, newModel("b", 7).code());
        assertEquals(0, newModel("c", 8).code());
        byte[] a = Files.readAllBytes(lab.resolve("a/model.safetensors"));
        assertArrayEquals(a, Files.readAllBytes(lab.resolve("b/model.safetensors")));
        assertFalse(Arrays.equals(a, Files.readAllBytes(lab.resolve("c/model.safetensors"))));
        LanguageModel model = NewModel.newModel("tiny", 7);  // weight tables: spread 0.02; the norms: 1
        for (Map.Entry<String, Parameter> named : model.namedParameters()) {
            float[] numbers = named.getValue().data();
            double sum = 0;
            double squares = 0;
            for (float number : numbers) {
                sum += number;
                squares += (double) number * number;
            }
            double mean = sum / numbers.length;
            double spread = Math.sqrt(squares / numbers.length - mean * mean);
            boolean table = named.getValue().shape().sizes().length == 2;
            assertEquals(table ? 0.0 : 1.0, mean, 0.002, named.getKey());
            assertEquals(table ? 0.02 : 0.0, spread, 0.002, named.getKey());
        }
    }

    @Test
    void wrongCommandLinesAreRefused() {
        assertEquals(2, run("train", "--data", repo("tiny-train/sample")).code());  // no --model
        assertEquals(2, run("train", "--model", "x", "--arch", "moe").code());  // an option of the full version
        assertEquals(2, run("new-model", "--size", "small", "--out", lab.resolve("no")).code());
        assertEquals(2, run("evaluate").code());  // a job of the full version
        assertEquals(0, run("--help").code());
    }

    /**
     * The gradients that backward() finds, checked against the definition: move one weight a little up and down, and
     * see how much the loss changes. A small model (3,000 weights), so that 32-bit numbers are exact enough.
     */
    @Test
    void backwardGivesTheSlopeOfTheLoss() {
        Init.seed(1);
        LanguageModel model = new LanguageModel(ModelConfig.builder().vocabSize(40).hiddenSize(16)
            .intermediateSize(24).numHiddenLayers(2).numAttentionHeads(4).numKeyValueHeads(2).headDim(4).build());
        Batch batch = Batch.pad(List.of(new int[] {3, 9, 27, 1, 14, 5, 2}, new int[] {8, 30, 11, 6, 2}),
                                List.of(3, 2), 2);
        model.train(true);
        List<Parameter> weights = model.weightsToTrain();
        Training.loss(model, batch).backward();
        int checked = 0;
        for (Map.Entry<String, Parameter> named : model.namedParameters()) {
            Parameter weight = named.getValue();
            int at = 0;  // the weight of this table with the steepest slope
            for (int i = 0; i < weight.size(); i++) {
                if (Math.abs(weight.grad()[i]) > Math.abs(weight.grad()[at])) {
                    at = i;
                }
            }
            float kept = weight.data()[at];
            float nudge = 0.01f;
            double up;
            double down;
            try (var off = Tensor.noGrad()) {
                weight.data()[at] = kept + nudge;
                up = Training.loss(model, batch).item();
                weight.data()[at] = kept - nudge;
                down = Training.loss(model, batch).item();
                weight.data()[at] = kept;
            }
            double slope = (up - down) / (2 * nudge);
            assertEquals(slope, weight.grad()[at], 0.002 + 0.03 * Math.abs(slope), named.getKey());
            checked++;
        }
        assertEquals(weights.size(), checked);
        assertEquals(2 * 9 + 2, checked);  // 9 tables per layer, the token table (tied), the final norm
    }
}
