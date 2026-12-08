package smalljson.parts.training;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Test;

import smalljson.Repo;
import smalljson.core.Model;
import smalljson.core.Training;
import smalljson.math.Tensor;
import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Example;
import smalljson.parts.values.TokenIds;
import smalljson.parts.data.PromptFormat;
import smalljson.parts.kinds.ModelKind;
import smalljson.parts.kinds.dense.Dense;
import smalljson.parts.kinds.looped.Looped;
import smalljson.parts.kinds.moe.MixtureOfExperts;
import smalljson.parts.layers.Init;
import smalljson.parts.layers.Module;
import smalljson.parts.layers.Parameter;
import smalljson.parts.model.Block;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.model.ModelConfig;
import smalljson.parts.tokenizer.ByteLevelBpeTokenizer;
import smalljson.support.practicedata.DatasetBuilder;
import smalljson.support.storage.Checkpoint;
import smalljson.support.storage.SafetensorsFile;
import smalljson.support.storage.StoredTensor;

/**
 * Training (Python: tests/test_training.py), checked on a small random model with the real tokenizer, and against
 * the numbers PyTorch gave for the tiny model (tests/fixtures/torch_reference).
 */
public class TrainingTest {
    static final ByteLevelBpeTokenizer TOKENIZER =
        Checkpoint.readTokenizer(Repo.path("tests/fixtures/smollm2_tokenizer.json"), null);
    static final List<Example> EXAMPLES = new DatasetBuilder(1).makeFiles(24, 200, 0, 0, true).get("train");

    public static LanguageModel smallModel(ModelKind kind) {
        Init.seed(0);
        ModelConfig config = ModelConfig.builder()
            .hiddenSize(32)
            .intermediateSize(64)
            .numHiddenLayers(4)
            .numAttentionHeads(4)
            .numKeyValueHeads(2)
            .headDim(8)
            .build();
        LanguageModel model = new LanguageModel(config);
        if (kind != null) {
            kind.apply(model);
        }
        return model;
    }

    public static Batch aBatch(int size) {
        return Training.encode(EXAMPLES.subList(0, size), TOKENIZER);
    }

    static TrainingSettings settings(Integer steps, int batch, double lr, int warmup) {
        TrainingSettings settings = new TrainingSettings();
        settings.steps = steps;
        settings.batch = batch;
        settings.lr = lr;
        settings.warmup = warmup;
        return settings;
    }

    @Test
    void labelsScoreOnlyTheAnswer() {
        Batch batch = aBatch(3);
        int end = TOKENIZER.tokenId(PromptFormat.END);
        for (int row = 0; row < 3; row++) {
            List<Integer> scored = new ArrayList<>();
            for (int label : batch.labels()[row]) {
                if (label != Batch.NOT_SCORED) {
                    scored.add(label);
                }
            }
            Example example = EXAMPLES.get(row);
            assertEquals(example.answer().toJson() + PromptFormat.END, TOKENIZER.decode(scored));
            int length = 0;
            for (boolean real : batch.real()[row]) {
                length += real ? 1 : 0;
            }
            int prompt = TOKENIZER.encode(new PromptFormat().prompt(example.message())).size();
            for (int t = 0; t < batch.ids().width(); t++) {
                if (t < prompt || t >= length) {
                    assertEquals(Batch.NOT_SCORED, batch.labels()[row][t]);
                }
                if (t >= length) {
                    assertEquals(end, batch.ids().at(row, t));  // padding after the text
                }
            }
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void theBatchesAreThePythonBatches() {  // the same examples, in the same order, as the same token numbers
        Map<String, Object> recorded = (Map<String, Object>) Repo.json("tests/fixtures/java/batches.json");
        var batches = new Batcher(EXAMPLES, 4, new PythonRandom(0)).iterator();
        List<Example> byMessage = EXAMPLES;
        for (Object one : (List<Object>) recorded.get("batches")) {
            Batch batch = Training.encode(batches.next(), TOKENIZER);
            List<Object> messages = (List<Object>) one;
            Batch want = Training.encode(
                messages.stream().map(m -> byMessage.stream().filter(e -> e.message().equals(m)).findFirst()
                    .orElseThrow()).collect(java.util.stream.Collectors.toList()), TOKENIZER);
            assertEquals(want.ids(), batch.ids(), "the batch's examples differ");
        }
        Map<String, Object> first = (Map<String, Object>) recorded.get("first");
        Batch batch = Training.encode(new Batcher(EXAMPLES, 4, new PythonRandom(0)).iterator().next(), TOKENIZER);
        assertEquals(new TokenIds(ints(first.get("ids"))), batch.ids());
        assertTrue(java.util.Arrays.deepEquals(ints(first.get("labels")), batch.labels()));
        assertTrue(java.util.Arrays.deepEquals(flags(first.get("real")), batch.real()));
    }

    @Test
    void paddingAfterTheTextChangesNothing() {  // why training needs no padding mask
        LanguageModel model = smallModel(null);
        Batch batch = aBatch(3);
        try (var off = Tensor.noGrad()) {
            float[] together = Model.hiddenStates(model, batch.ids()).data();
            int width = batch.ids().width();
            for (int row = 0; row < 3; row++) {
                int length = 0;
                for (boolean real : batch.real()[row]) {
                    length += real ? 1 : 0;
                }
                int[][] one = {java.util.Arrays.copyOf(batch.ids().toArray()[row], length)};
                float[] alone = Model.hiddenStates(model, new TokenIds(one)).data();
                for (int i = 0; i < length * 32; i++) {
                    assertEquals(together[row * width * 32 + i], alone[i], 1e-5);
                }
            }
        }
    }

    @Test
    void theAnswerLossIsCrossEntropyOnTheAnswerTokens() {
        LanguageModel model = smallModel(null);
        Batch batch = aBatch(3);
        try (var off = Tensor.noGrad()) {
            float[] logits = Model.scores(model, Model.hiddenStates(model, batch.ids())).data();
            int width = batch.ids().width();
            int vocabulary = model.config().vocabSize();
            double total = 0;
            int count = 0;
            for (int b = 0; b < 3; b++) {
                for (int t = 0; t + 1 < width; t++) {
                    int target = batch.labels()[b][t + 1];
                    if (target == Batch.NOT_SCORED) {
                        continue;
                    }
                    int at = (b * width + t) * vocabulary;
                    double biggest = Double.NEGATIVE_INFINITY;
                    for (int v = 0; v < vocabulary; v++) {
                        biggest = Math.max(biggest, logits[at + v]);
                    }
                    double sum = 0;
                    for (int v = 0; v < vocabulary; v++) {
                        sum += Math.exp(logits[at + v] - biggest);
                    }
                    total -= logits[at + target] - biggest - Math.log(sum);  // minus the log-probability of the answer
                    count++;
                }
            }
            Training.Losses losses = Training.loss(model, new Dense(), batch);
            assertEquals(total / count, losses.answer().item(), 1e-5);
            assertEquals(0f, losses.extra().item());  // the dense kind has no extra loss
        }
    }

    @Test
    void theLearningRateSchedules() {
        Schedule steps = new Schedule.Steps(60, 5);
        for (int step = 0; step < 5; step++) {
            assertEquals((step + 1) / 5.0, steps.scale(step, 0));
        }
        assertTrue(steps.scale(5, 0) < 1.0);  // the peak is not repeated
        assertEquals(0.1, steps.scale(59, 0), 1e-9);  // ends at exactly 10%
        assertEquals(1.0, new Schedule.Steps(10, 0).scale(0, 0));  // no warm-up: no division by zero
        assertEquals(0.1, new Schedule.Steps(10, 5).scale(12, 0));  // never below 10%
        Schedule clock = new Schedule.Time(600, 5);
        assertEquals(0.2, clock.scale(0, 0));
        assertEquals(1.0, clock.scale(5, 0));
        assertEquals(0.55, clock.scale(50, 300), 1e-9);  // halfway through the time: 55%
        assertEquals(0.1, clock.scale(99, 600), 1e-9);
        assertEquals(0.1, clock.scale(99, 1200));
        assertThrows(IllegalArgumentException.class, () -> new Schedule.Time(0, 5));
    }

    @Test
    @SuppressWarnings("unchecked")
    void aShortRunLearns() {
        for (ModelKind kind : List.of(new Dense(), new Looped(), new MixtureOfExperts())) {
            LanguageModel model = smallModel(kind);
            Map<String, Object> run = Training.fineTune(model, kind, TOKENIZER, EXAMPLES, settings(8, 4, 3e-3, 1), 0);
            List<Map<String, Object>> log = (List<Map<String, Object>>) run.get("log");
            assertEquals(8, run.get("steps_done"), kind.name());
            assertEquals(32, run.get("examples_seen"));
            assertEquals(kind.name(), ((Map<String, Object>) run.get("arch")).get("arch"));
            assertTrue((Double) log.get(7).get("loss") < (Double) log.get(0).get("loss"), kind.name());
            assertFalse(model.isTraining());  // back in test mode after training
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void trainingGivesWhatPytorchGave() {
        Map<String, Object> reference = (Map<String, Object>) Repo.json("tests/fixtures/torch_reference/reference.json");
        Map<String, Object> batchJson = (Map<String, Object>) reference.get("batch");
        Batch batch = new Batch(new TokenIds(ints(batchJson.get("ids"))), ints(batchJson.get("labels")),
                                                flags(batchJson.get("real")));
        for (ModelKind kind : List.of(new Dense(), new Looped(), new MixtureOfExperts())) {
            String name = kind.name();
            Map<String, Object> recorded = (Map<String, Object>) ((Map<String, Object>) reference.get("kinds")).get(name);
            LanguageModel model = new Checkpoint(Repo.path("tests/fixtures/tiny_llama")).load().model();
            kind.apply(model);
            if (!name.equals("dense")) {  // the gates (0.5) and the routers' random start weights that PyTorch used
                model.loadStateDict(floats("tests/fixtures/torch_reference/" + name + "_start.safetensors"));
            }
            TrainingSettings settings = settings(null, 8, (Double) reference.get("learning_rate"), 1);
            settings.balanceWeight = (Double) reference.get("balance_weight");
            AdamW optimizer = Training.optimizer(model.weightsToTrain(settings.trainLayers), settings.lr);
            model.train(true);
            Training.Losses losses = Training.loss(model, kind, batch);
            losses.answer().add(losses.extra().mul((float) settings.balanceWeight)).backward();
            double answer = (Double) recorded.get("answer_loss");
            double balance = ((Number) recorded.get("balance_loss")).doubleValue();
            assertEquals(answer, losses.answer().item(), 1e-5 * Math.abs(answer), name + ": the answer loss");
            assertEquals(balance, losses.extra().item(), 1e-5 * Math.abs(balance) + 1e-7, name + ": the balance loss");
            // every gradient within 2e-4 of its table's largest number (both are rounded 32-bit results)
            Map<String, Tensor> expected = floats("tests/fixtures/torch_reference/" + name + "_grads.safetensors");
            List<Map.Entry<String, Parameter>> named = model.namedParameters();
            assertEquals(expected.keySet(), named.stream().map(Map.Entry::getKey).collect(java.util.stream.Collectors.toSet()));
            for (Map.Entry<String, Parameter> weight : named) {
                float[] want = expected.get(weight.getKey()).data();
                float[] got = weight.getValue().grad();
                double largest = 0;
                double gap = 0;
                for (int i = 0; i < want.length; i++) {
                    largest = Math.max(largest, Math.abs(want[i]));
                    gap = Math.max(gap, Math.abs(got[i] - want[i]));
                }
                assertTrue(gap <= 2e-4 * largest + 1e-9, name + ": gradient of " + weight.getKey() + " off by " + gap);
            }
            for (Parameter weight : model.parameters()) {
                weight.clearGrad();
            }
            List<Object> stepLosses = (List<Object>) recorded.get("step_losses");
            for (int step = 0; step < 2; step++) {
                double want = (Double) stepLosses.get(step);
                assertEquals(want, Training.step(model, kind, optimizer, batch, settings.lr, settings.balanceWeight),
                             1e-3 * Math.abs(want), name + ": step loss");
            }
            // the weights after two steps: at least 99% within 1e-4, and none off by more than one step (0.01)
            Map<String, Tensor> after = floats("tests/fixtures/torch_reference/" + name + "_after_2_steps.safetensors");
            Map<String, Parameter> state = model.stateDict();
            long close = 0;
            long all = 0;
            double biggest = 0;
            for (Map.Entry<String, Tensor> weight : after.entrySet()) {
                float[] want = weight.getValue().data();
                float[] got = state.get(weight.getKey()).data();
                for (int i = 0; i < want.length; i++) {
                    double gap = Math.abs(got[i] - want[i]);
                    close += gap <= 1e-4 ? 1 : 0;
                    biggest = Math.max(biggest, gap);
                    all++;
                }
            }
            assertTrue(close >= 0.99 * all, name + ": only " + close + " of " + all + " weights within 1e-4");
            assertTrue(biggest <= 0.01, name + ": a weight is off by " + biggest);
        }
    }

    private static Map<String, Tensor> floats(String file) {
        Map<String, Tensor> tensors = new java.util.LinkedHashMap<>();
        for (Map.Entry<String, StoredTensor> stored : new SafetensorsFile(Repo.path(file)).read().entrySet()) {
            tensors.put(stored.getKey(), new Tensor(stored.getValue().toFloats(), stored.getValue().shape()));
        }
        return tensors;
    }

    private static int[][] ints(Object rows) {
        List<?> list = (List<?>) rows;
        int[][] table = new int[list.size()][];
        for (int r = 0; r < table.length; r++) {
            table[r] = ((List<?>) list.get(r)).stream().mapToInt(v -> ((Number) v).intValue()).toArray();
        }
        return table;
    }

    private static boolean[][] flags(Object rows) {
        List<?> list = (List<?>) rows;
        boolean[][] table = new boolean[list.size()][];
        for (int r = 0; r < table.length; r++) {
            List<?> row = (List<?>) list.get(r);
            table[r] = new boolean[row.size()];
            for (int i = 0; i < row.size(); i++) {
                Object value = row.get(i);
                table[r][i] = value instanceof Boolean ? (Boolean) value : ((Number) value).intValue() != 0;
            }
        }
        return table;
    }

    @Test
    void theTimeLimitStopsTraining() {
        TrainingSettings settings = settings(50, 4, 2e-4, 5);
        settings.minutes = 1e-5;
        Map<String, Object> run = Training.fineTune(smallModel(null), new Dense(), TOKENIZER, EXAMPLES, settings, 0);
        assertEquals(1, run.get("steps_done"));
        assertTrue(((String) run.get("stop")).startsWith("time limit"));
    }

    @Test
    void trainLayersTrainsTheTopLayersAndZeroTrainsEverything() {
        LanguageModel model = smallModel(null);
        TrainingSettings two = new TrainingSettings();
        two.trainLayers = 2;
        Set<Parameter> top = Collections.newSetFromMap(new IdentityHashMap<>());
        List<Module> parts = new ArrayList<>();
        for (int i = 2; i < 4; i++) {
            Block layer = model.backbone().layers().get(i);
            parts.add(layer);
        }
        parts.add(model.backbone().norm());
        for (Module part : parts) {
            top.addAll(part.parameters());
        }
        Set<Parameter> trained = Collections.newSetFromMap(new IdentityHashMap<>());
        trained.addAll(model.weightsToTrain(two.trainLayers));
        assertEquals(top, trained);
        assertFalse(model.backbone().embedTokens().weight().requiresGrad());
        assertEquals(model.parameters().size(), model.weightsToTrain(0).size());  // 0 trains every weight again
        TrainingSettings tooMany = new TrainingSettings();
        tooMany.trainLayers = 99;
        assertThrows(IllegalArgumentException.class, () -> model.weightsToTrain(tooMany.trainLayers));
        IllegalArgumentException wrong = assertThrows(IllegalArgumentException.class,
            () -> two.check(new Looped(), 0));
        assertTrue(wrong.getMessage().contains("dense"));
    }

    @Test
    void impossibleSettingsAreRefused() {
        assertThrows(IllegalArgumentException.class, () -> new Batcher(EXAMPLES.subList(0, 3), 4, new PythonRandom(0)));
        List<TrainingSettings> wrong = new ArrayList<>();
        for (int i = 0; i < 11; i++) {
            wrong.add(new TrainingSettings());
        }
        wrong.get(0).minutes = Double.NaN;
        wrong.get(1).lr = -2e-4;
        wrong.get(2).warmup = -1;
        wrong.get(3).balanceWeight = -0.01;
        wrong.get(4).steps = -5;
        wrong.get(5).batch = 0;
        wrong.get(6).lr = Double.POSITIVE_INFINITY;
        wrong.get(7).balanceWeight = Double.NaN;
        wrong.get(8).schedule = "clock";
        wrong.get(9).schedule = null;  // refused with a reason, not a NullPointerException
        wrong.get(10).trainLayers = -1;
        for (TrainingSettings settings : wrong) {
            assertThrows(IllegalArgumentException.class, () -> settings.check(new Dense(), 0));
        }
        IllegalArgumentException speed = assertThrows(IllegalArgumentException.class,
            () -> Training.fineTune(smallModel(null), new Dense(), TOKENIZER, EXAMPLES, settings(null, 4, 2e-4, 5),
                                    -1));
        assertTrue(speed.getMessage().contains("speedtest"));
        assertThrows(IllegalArgumentException.class, () -> new Looped(1, null));
        assertThrows(IllegalArgumentException.class, () -> new Looped(2, -2));
        assertThrows(IllegalArgumentException.class, () -> new MixtureOfExperts(2, 4, 2));
        assertThrows(IllegalArgumentException.class, () -> new MixtureOfExperts(4, 2, 0));
        assertThrows(IllegalArgumentException.class, () -> new MixtureOfExperts(1, 1, 2));
        assertThrows(IllegalArgumentException.class, () -> new MixtureOfExperts(4, 2, 9).apply(smallModel(null)));
    }

    @Test
    void aSpeedTestIsRecordedAsOne() {
        Map<String, Object> run = Training.fineTune(smallModel(null), new Dense(), TOKENIZER, EXAMPLES,
                                                settings(null, 4, 2e-4, 5), 2);
        assertEquals(2, run.get("steps_planned"));
        assertEquals("speed test done", run.get("stop"));
        TrainingSettings clock = new TrainingSettings();
        clock.schedule = "time";
        assertTrue(clock.plannedSteps() > 60);
        assertEquals(60, new TrainingSettings().plannedSteps());
    }

    @Test
    void oldGradientsDoNotChangeTheFirstStep() {
        float[][] after = new float[2][];
        for (int stale = 0; stale < 2; stale++) {
            LanguageModel model = smallModel(null);
            if (stale == 1) {
                for (Parameter weight : model.parameters()) {
                    weight.setGrad(new float[weight.size()]);
                    java.util.Arrays.fill(weight.grad(), 100f);
                }
            }
            Training.fineTune(model, new Dense(), TOKENIZER, EXAMPLES, settings(1, 4, 2e-4, 5), 0);
            after[stale] = model.backbone().layers().get(0).parameters().get(0).data().clone();
        }
        assertTrue(java.util.Arrays.equals(after[0], after[1]));
    }

    /** One training run of an MoE model: the model runs inside the kind's training pass; returns the extra loss. */
    private static float extraLoss(LanguageModel model, TokenIds ids, boolean[][] real) {
        try (ModelKind.TrainingPass pass = new MixtureOfExperts().trainingPass(model, real)) {
            Model.hiddenStates(model, ids);
            return pass.extraLoss().item();
        }
    }

    @Test
    void theBalanceLossIsMadeOnlyInTrainingAndCountedOnce() {
        LanguageModel model = smallModel(new MixtureOfExperts());
        Batch batch = aBatch(3);
        model.eval();
        assertEquals(0f, extraLoss(model, batch.ids(), batch.real()));
        Training.step(model, new MixtureOfExperts(), Training.optimizer(model.weightsToTrain(0), 2e-4), batch, 2e-4,
                  new TrainingSettings().balanceWeight);
        assertTrue(model.isTraining());  // one training step switches training mode on
        assertTrue(extraLoss(model, batch.ids(), batch.real()) > 0);
    }

    @Test
    void trainingEndsInTestModeEvenAfterAnError() {
        ModelKind failing = new ModelKind() {
            @Override
            public String name() {
                return "dense";
            }

            @Override
            public TrainingPass trainingPass(LanguageModel model, boolean[][] real) {
                throw new ArithmeticException("a step that fails");
            }
        };
        LanguageModel model = smallModel(null);
        assertThrows(ArithmeticException.class,
                     () -> Training.fineTune(model, failing, TOKENIZER, EXAMPLES, settings(3, 4, 2e-4, 5), 0));
        assertFalse(model.isTraining());
    }
}
