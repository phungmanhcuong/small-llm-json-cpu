package smalljson.parts.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import smalljson.Repo;
import smalljson.core.Model;
import smalljson.math.Tensor;
import smalljson.math.numbers.BFloat16;
import smalljson.parts.kinds.ModelKind;
import smalljson.parts.values.CausalMask;
import smalljson.parts.values.Positions;
import smalljson.parts.values.TokenIds;
import smalljson.parts.kinds.ModelKinds;
import smalljson.parts.kinds.dynconv.ConvLinear;
import smalljson.parts.kinds.looped.Looped.GatedPass;
import smalljson.parts.kinds.looped.Looped.LoopedBackbone;
import smalljson.parts.kinds.looped.Looped;
import smalljson.parts.kinds.moe.MixtureOfExperts.ExpertFeedForward;
import smalljson.parts.kinds.moe.MixtureOfExperts;
import smalljson.parts.layers.Module;
import smalljson.parts.layers.Parameter;
import smalljson.support.storage.Checkpoint;
import smalljson.support.storage.SafetensorsFile;
import smalljson.support.storage.StoredTensor;

/**
 * The model, its three kinds, and saving and loading, checked on a tiny random model (Python: tests/test_model.py).
 * Its scores and greedy answer were recorded with Hugging Face's transformers (tests/fixtures/tiny_llama).
 */
class ModelTest {
    private static final Path TINY = Repo.path("tests/fixtures/tiny_llama");
    private static final int[][] PROMPT = {{5, 17, 42, 9, 77, 3, 64, 21, 88, 30, 11, 50},
                                           {60, 2, 33, 33, 8, 91, 14, 72, 5, 46, 39, 27}};
    private static final List<Map<String, Object>> KINDS = List.of(
        Map.of("arch", "dense"), kindMap("arch", "loop", "loops", 2L, "start", null),
        Map.of("arch", "moe", "experts", 4L, "topk", 2L, "every", 2L),
        Map.of("arch", "dynconv", "where", "qkv", "rank", 4L, "width", 4L),
        Map.of("arch", "dynconv", "where", "all", "rank", 4L, "width", 4L));

    @TempDir
    Path tmp;

    private static Map<String, Object> kindMap(Object... pairs) {
        Map<String, Object> map = new LinkedHashMap<>();
        for (int i = 0; i < pairs.length; i += 2) {
            map.put((String) pairs[i], pairs[i + 1]);
        }
        return map;
    }

    static LanguageModel tiny() {
        return new Checkpoint(TINY).load().model();
    }

    static LanguageModel tiny(Map<String, Object> kind) {
        LanguageModel model = tiny();
        ModelKinds.fromMap(kind).convert(model, 0);  // the MoE router starts random
        return model;
    }

    static float[] scores(LanguageModel model, int[][] ids) {
        try (var off = Tensor.noGrad()) {
            return Model.scores(model, Model.hiddenStates(model, new TokenIds(ids))).data();
        }
    }

    /** Every loop gate at 0.5, as training might: at 0 the extra passes change nothing, so a test could not tell. */
    static LanguageModel asIfTrained(LanguageModel model) {
        java.util.Random random = new java.util.Random(2);
        for (Module module : model.modules()) {
            if (module instanceof GatedPass) {
                ((GatedPass) module).gate().data()[0] = 0.5f;
            }
            if (module instanceof ConvLinear conv) {  // at 0 the convolutions change nothing: give them weights
                for (float[] table : new float[][] {conv.convMix().data(), conv.convStill().data()}) {
                    for (int i = 0; i < table.length; i++) {
                        table[i] = (float) (random.nextGaussian() * 0.3);
                    }
                }
            }
        }
        return model;
    }

    static double biggestDifference(float[] a, float[] b) {
        assertEquals(a.length, b.length);
        double biggest = 0;
        for (int i = 0; i < a.length; i++) {
            biggest = Math.max(biggest, Math.abs(a[i] - b[i]));
        }
        return biggest;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> expected() {
        return (Map<String, Object>) Repo.json("tests/fixtures/tiny_llama/expected.json");
    }

    private static int[][] intTable(Object rows) {
        List<?> list = (List<?>) rows;
        int[][] table = new int[list.size()][];
        for (int r = 0; r < table.length; r++) {
            table[r] = ((List<?>) list.get(r)).stream().mapToInt(v -> ((Number) v).intValue()).toArray();
        }
        return table;
    }

    private static float[] flatFloats(Object nested) {
        List<Float> flat = new ArrayList<>();
        collect(nested, flat);
        float[] out = new float[flat.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = flat.get(i);
        }
        return out;
    }

    private static void collect(Object nested, List<Float> flat) {
        if (nested instanceof List) {
            for (Object item : (List<?>) nested) {
                collect(item, flat);
            }
        } else {
            flat.add(((Number) nested).floatValue());
        }
    }

    @Test
    void sameScoresAsHuggingFace() {  // the engines round a little differently: about 1e-5 here
        float[] got = scores(tiny(), intTable(expected().get("input_ids")));
        assertTrue(biggestDifference(got, flatFloats(expected().get("logits"))) < 1e-4);
    }

    @Test
    void sameGreedyAnswerAsHuggingFace() {
        int[] prompt = intTable(expected().get("greedy_prompt"))[0];
        List<Integer> written = Model.write(tiny(), List.of(prompt), -1, 0, 10).get(0);  // -1: never stop early
        List<Integer> all = new ArrayList<>();
        for (int id : prompt) {
            all.add(id);
        }
        all.addAll(written);
        List<Integer> want = new ArrayList<>();
        for (int id : intTable(expected().get("greedy_output"))[0]) {
            want.add(id);
        }
        assertEquals(want, all);
    }

    @Test
    void theScoreCheckCanFail() {  // turning the rotary angles at other speeds must break the match
        LanguageModel model = tiny();
        RotaryEmbedding rotary = model.backbone().rotary();
        rotary.setTheta(rotary.theta() * 2);
        float[] got = scores(model, intTable(expected().get("input_ids")));
        assertTrue(biggestDifference(got, flatFloats(expected().get("logits"))) > 1e-3);
    }

    @Test
    void writingSwitchesTheModelToTestMode() {  // in training mode, MoE layers would keep making balance losses
        LanguageModel model = tiny();
        model.train(true);
        Model.write(model, List.of(new int[] {5, 17}), -1, 0, 2);
        assertFalse(model.isTraining());
    }

    @Test
    void settingsReadFromAMapLeaveItAsItWas() {  // the map may even be one that cannot change
        Map<String, Object> values = Map.of("hidden_size", 64L, "num_attention_heads", 4L);
        ModelConfig config = ModelConfig.fromMap(values, "a test map");
        assertEquals(64, config.hiddenSize());
        assertEquals(2, values.size());
    }

    @Test
    void aBatchWithPaddingWritesWhatEachPromptWritesAlone() {
        List<int[]> prompts = List.of(new int[] {5, 17, 42, 9, 77, 3}, new int[] {60, 2, 33},
                                      new int[] {8, 91, 14, 72, 5, 46, 39, 27, 11});
        for (Map<String, Object> kind : KINDS) {
            LanguageModel model = asIfTrained(tiny(kind));
            List<List<Integer>> alone = new ArrayList<>();
            for (int[] prompt : prompts) {
                alone.add(Model.write(model, List.of(prompt), -1, 0, 8).get(0));
            }
            assertEquals(alone, Model.write(model, prompts, -1, 0, 8), kind.get("arch").toString());
        }
    }

    @Test
    void sameScoresWithAndWithoutTheCache() {
        int[][] first = {PROMPT[0]};
        int length = PROMPT[0].length;
        for (Map<String, Object> kind : KINDS) {
            LanguageModel model = asIfTrained(tiny(kind));
            try (var off = Tensor.noGrad()) {
                float[] full = Model.scores(model, Model.hiddenStates(model, new TokenIds(first))).data();
                float[] fullLast = java.util.Arrays.copyOfRange(full, (length - 1) * 96, length * 96);
                KVCache cache = new KVCache();
                int[][] start = {java.util.Arrays.copyOf(PROMPT[0], length - 1)};
                Model.hiddenStates(model, new TokenIds(start), cache);
                int[][] lastId = {{PROMPT[0][length - 1]}};
                Tensor last = Model.hiddenStates(model, new TokenIds(lastId), new Positions(new int[][] {{length - 1}}),
                                                 new CausalMask(), cache);
                float[] step = model.lmHead().forward(last).data();
                assertTrue(biggestDifference(fullLast, step) < 1e-5, kind.get("arch").toString());
            }
        }
    }

    @Test
    void moeStartsWithTheDenseAnswersAndGivesABalanceLossInTraining() {
        float[] before = scores(tiny(), PROMPT);
        LanguageModel moe = tiny(KINDS.get(2));
        assertTrue(biggestDifference(scores(moe, PROMPT), before) < 1e-5);
        moe.train(true);
        assertTrue(extraLoss(moe, PROMPT, allReal(PROMPT)) > 0);
    }

    @Test
    void theStaticControlOfDynconvIsRefused() {  // it runs in the Python engine only
        assertThrows(IllegalArgumentException.class,
            () -> ModelKinds.fromMap(Map.of("arch", "dynconv", "where", "qkv", "dynamic", false)));
    }

    @Test
    void dynconvStartsWithTheDenseAnswersAndThenChangesThem() {  // the convolutions start at 0, then really run
        float[] before = scores(tiny(), PROMPT);
        for (Map<String, Object> kind : KINDS.subList(3, 5)) {
            LanguageModel conv = tiny(kind);
            assertTrue(biggestDifference(scores(conv, PROMPT), before) < 1e-6, kind.toString());
            assertTrue(biggestDifference(scores(asIfTrained(conv), PROMPT), before) > 1e-3, kind.toString());
        }
    }

    /** One training run of an MoE model: the model runs inside the kind's training pass; returns the extra loss. */
    private static float extraLoss(LanguageModel model, int[][] ids, boolean[][] real) {
        try (ModelKind.TrainingPass pass = new MixtureOfExperts().trainingPass(model, real)) {
            Model.hiddenStates(model, new TokenIds(ids));
            return pass.extraLoss().item();
        }
    }

    private static boolean[][] allReal(int[][] ids) {
        boolean[][] real = new boolean[ids.length][ids[0].length];
        for (boolean[] row : real) {
            java.util.Arrays.fill(row, true);
        }
        return real;
    }

    @Test
    void moeSendsOnlyRealTokensToTheExperts() {
        LanguageModel moe = tiny(KINDS.get(2));
        boolean[][] real = allReal(PROMPT);
        for (boolean[] row : real) {
            java.util.Arrays.fill(row, 8, 12, false);  // the last 4 positions of each row are padding
        }
        try (var off = Tensor.noGrad()) {
            extraLoss(moe, PROMPT, real);
        }
        ExpertFeedForward part = MixtureOfExperts.expertParts(moe).get(0);
        assertEquals(2 * 16, java.util.Arrays.stream(part.rowsPerExpert()).sum());  // each real token to 2 experts
        assertThrows(IllegalArgumentException.class,  // 10 tokens; the prompt has 24
            () -> extraLoss(moe, PROMPT, new boolean[2][5]));
    }

    @Test
    void loopStartsWithTheDenseAnswersAndRunsTheTopHalfAgain() {
        LanguageModel dense = tiny();
        float[] before = scores(dense, PROMPT);
        long weights = dense.countWeights();
        LanguageModel loop = tiny(KINDS.get(1));
        assertTrue(biggestDifference(scores(loop, PROMPT), before) < 1e-6);
        List<String> passes = new ArrayList<>();
        for (GatedPass pass : ((LoopedBackbone) loop.backbone()).extraPasses()) {
            passes.add(pass.layerIndex() + ":" + pass.cacheEntry());
        }
        assertEquals(List.of("2:4", "3:5"), passes);  // 4 layers, then the top 2 again
        assertEquals(weights + 2, loop.countWeights());  // one gate number per extra pass
        assertTrue(biggestDifference(scores(asIfTrained(loop), PROMPT), before) > 1e-3);  // the passes do count
    }

    @Test
    void saveAndLoadKeepTheAnswersAndSixteenBitsLosesOnlyTheRounding() {
        for (Map<String, Object> kind : KINDS) {
            LanguageModel model = asIfTrained(tiny(kind));
            float[] before = scores(model, PROMPT);
            Path folder = tmp.resolve("full-" + kind.get("arch"));
            new Checkpoint(folder).save(model, ModelKinds.fromMap(kind), null, false);
            Checkpoint.Loaded loaded = new Checkpoint(folder).load();
            assertEquals(kind.get("arch"), loaded.kind().name());
            assertTrue(biggestDifference(scores(loaded.model(), PROMPT), before) < 1e-6);
            Path half = tmp.resolve("half-" + kind.get("arch"));
            new Checkpoint(half).save(model, ModelKinds.fromMap(kind), null, true);
            LanguageModel fromHalf = new Checkpoint(half).load().model();
            for (Parameter weight : model.parameters()) {
                for (int i = 0; i < weight.data().length; i++) {
                    weight.data()[i] = BFloat16.toFloat(BFloat16.fromFloat(weight.data()[i]));
                }
            }
            assertTrue(biggestDifference(scores(fromHalf, PROMPT), scores(model, PROMPT)) < 1e-6);
        }
    }

    @Test
    void loadRefusesWeightsOfAnotherKind() throws IOException {
        new Checkpoint(tmp).save(tiny(KINDS.get(2)), new MixtureOfExperts(), null, false);
        Files.writeString(tmp.resolve("arch.json"), "{\"arch\": \"loop\", \"loops\": 2}", StandardCharsets.UTF_8);
        IllegalArgumentException wrong = assertThrows(IllegalArgumentException.class, () -> new Checkpoint(tmp).load());
        assertTrue(wrong.getMessage().contains("do not fit"));
    }

    @Test
    void readsALoopedModelSavedByVersion01() {
        LanguageModel model = asIfTrained(tiny(KINDS.get(1)));
        new Checkpoint(tmp).save(model, new Looped(2, 2), null, false);
        Path file = tmp.resolve("model.safetensors");
        Map<String, StoredTensor> oldNames = new LinkedHashMap<>();
        for (Map.Entry<String, StoredTensor> weight : new SafetensorsFile(file).read().entrySet()) {
            String name = weight.getKey();
            String[] parts = name.split("\\.");
            if (name.startsWith("model.extra_passes.")) {
                oldNames.put("model.layers." + (4 + Integer.parseInt(parts[2])) + ".gate", weight.getValue());
            } else if (name.startsWith("model.layers.")) {
                oldNames.put(parts[0] + "." + parts[1] + "." + parts[2] + ".layer."
                             + name.substring((parts[0] + parts[1] + parts[2]).length() + 3), weight.getValue());
            } else {
                oldNames.put(name, weight.getValue());
            }
        }
        new SafetensorsFile(file).write(oldNames, null, false);
        assertTrue(biggestDifference(scores(new Checkpoint(tmp).load().model(), PROMPT), scores(model, PROMPT)) < 1e-6);
    }

    @Test
    void aTiedTableStoredAsLmHeadLoads() {
        new Checkpoint(tmp).save(tiny(), ModelKinds.fromMap(KINDS.get(0)), null, false);
        Path file = tmp.resolve("model.safetensors");
        Map<String, StoredTensor> weights = new LinkedHashMap<>(new SafetensorsFile(file).read());
        weights.put("lm_head.weight", weights.remove("model.embed_tokens.weight"));
        new SafetensorsFile(file).write(weights, null, false);
        assertTrue(biggestDifference(scores(new Checkpoint(tmp).load().model(), PROMPT), scores(tiny(), PROMPT)) < 1e-6);
    }

    private ModelConfig config(String json) throws IOException {
        Path file = tmp.resolve("config.json");
        Files.writeString(file, json, StandardCharsets.UTF_8);
        return Checkpoint.readConfig(file);
    }

    @Test
    void configFilesGetLlamaDefaults() throws IOException {
        String sizes = "\"vocab_size\": 96, \"hidden_size\": 32, \"intermediate_size\": 64, \"num_hidden_layers\": 1, "
            + "\"num_attention_heads\": 4";
        ModelConfig missing = config("{" + sizes + ", \"num_key_value_heads\": 2, \"head_dim\": null}");
        assertEquals(10000.0, missing.ropeTheta().doubleValue());
        assertEquals(8, missing.headDim());
        assertEquals(4, config("{" + sizes + ", \"rope_theta\": 10000.0}").numKeyValueHeads());
        ModelConfig plain = config("{" + sizes + ", \"rope_scaling\": {\"rope_type\": \"default\"}}");
        assertFalse(plain.tieWordEmbeddings());
        assertEquals(1e-6, plain.rmsNormEps().doubleValue());
        ModelConfig only = config("{\"rope_scaling\": {\"rope_type\": null, \"type\": \"default\"}}");
        assertEquals(List.of(32000, 4096, 32, 128), List.of(only.vocabSize(), only.hiddenSize(), only.numHiddenLayers(),
                                                            only.headDim()));
        IllegalArgumentException wrong = assertThrows(IllegalArgumentException.class, () -> config(
            "{\"model_type\": \"qwen2\", \"hidden_size\": 896, \"num_attention_heads\": 14}"));
        assertTrue(wrong.getMessage().contains("does not support"));
    }

    @Test
    void theDenseBackboneHasNoLoopParts() {
        assertFalse(tiny().backbone() instanceof LoopedBackbone);
        assertTrue(tiny(KINDS.get(1)).backbone() instanceof LoopedBackbone);
    }

    @Test
    void newTokensAfterAFilledCacheSeeAllEarlierOnesAndContinueThePositions() {
        LanguageModel model = tiny();
        try (var off = Tensor.noGrad()) {
            int[][] seven = {java.util.Arrays.copyOf(PROMPT[0], 7)};
            float[] full = Model.hiddenStates(model, new TokenIds(seven)).data();
            KVCache cache = new KVCache();
            Model.hiddenStates(model, new TokenIds(new int[][] {java.util.Arrays.copyOf(PROMPT[0], 4)}), cache);
            int[][] three = {java.util.Arrays.copyOfRange(PROMPT[0], 4, 7)};
            // positions 4, 5, 6 from the cache
            float[] chunk = Model.hiddenStates(model, new TokenIds(three), cache).data();
            assertTrue(biggestDifference(java.util.Arrays.copyOfRange(full, 4 * 32, 7 * 32), chunk) < 1e-5);
        }
    }

    @Test
    void aLeftPaddedBatchIsTheExampleOfItsDescription() {
        var batch = new smalljson.parts.model.LeftPaddedBatch(List.of(new int[] {7, 8, 9}, new int[] {5, 6}), 0);
        assertEquals(new TokenIds(new int[][] {{7, 8, 9}, {0, 5, 6}}), batch.ids());
        assertEquals(new Positions(new int[][] {{0, 1, 2}, {0, 0, 1}}), batch.positions());
        // row 2, "pad, 5, 6": pad sees itself; 5 sees 5; 6 sees 5 and 6
        boolean[][] first = batch.firstMask().rows(2, 3, 3);
        assertEquals(List.of(true, false, false, false, true, false, false, true, true), flags(first[1]));
        boolean[][] next = batch.nextStep().rows(2, 1, 4);
        assertEquals(new Positions(new int[][] {{3}, {2}}), batch.positions());
        assertEquals(List.of(false, true, true, true), flags(next[1]));
    }

    private static List<List<Integer>> table(int[][] rows) {
        List<List<Integer>> table = new ArrayList<>();
        for (int[] row : rows) {
            List<Integer> values = new ArrayList<>();
            for (int value : row) {
                values.add(value);
            }
            table.add(values);
        }
        return table;
    }

    private static List<Boolean> flags(boolean[] row) {
        List<Boolean> values = new ArrayList<>();
        for (boolean value : row) {
            values.add(value);
        }
        return values;
    }

    @Test
    void anEmptyPromptIsRefused() {
        assertThrows(IllegalArgumentException.class,
                     () -> Model.write(tiny(), List.of(new int[] {5, 17}, new int[0]), -1, 0, 2));
    }

    @Test
    void rotaryAnglesAreExactAtLaterPositions() {
        float[] cos = new RotaryEmbedding(64, 100000.0).forward(new Positions(new int[][] {{500}})).cos();
        for (int i = 0; i < 32; i++) {
            double speed = 1.0 / Math.pow(100000.0, 2.0 * i / 64);
            assertEquals(Math.cos(500 * speed), cos[i], 1e-4);
        }
    }

    @Test
    void newPartsTakeTheModeOfTheModel() {
        for (Map<String, Object> kind : KINDS.subList(1, 3)) {
            LanguageModel model = tiny(kind);  // loaded in test mode, then turned into the kind
            assertTrue(model.modules().stream().noneMatch(Module::isTraining), kind.get("arch").toString());
        }
    }

    @Test
    void oneLoopedKindFitsModelsOfAnyDepth() {
        Looped kind = new Looped();
        kind.apply(tiny());  // 4 layers: the top 2 run again
        ModelConfig sizes = ModelConfig.builder()
            .vocabSize(96)
            .hiddenSize(32)
            .intermediateSize(64)
            .numHiddenLayers(6)
            .numAttentionHeads(4)
            .numKeyValueHeads(2)
            .headDim(8)
            .build();
        LanguageModel deeper = new LanguageModel(sizes);
        kind.apply(deeper);
        assertEquals(3, kind.start());
        List<Integer> layers = new ArrayList<>();
        for (GatedPass pass : ((LoopedBackbone) deeper.backbone()).extraPasses()) {
            layers.add(pass.layerIndex());
        }
        assertEquals(List.of(3, 4, 5), layers);
    }

    @Test
    void theLoopedBackboneIsMadeOfTheDenseModelsOwnParts() {
        LanguageModel model = tiny();
        var dense = model.backbone();
        ModelKinds.fromMap(KINDS.get(1)).apply(model);
        assertSame(dense.embedTokens(), model.backbone().embedTokens());
        assertSame(dense.layers(), model.backbone().layers());
        assertSame(dense.norm(), model.backbone().norm());
        assertSame(dense.rotary(), model.backbone().rotary());
    }

    @Test
    void weightNamesAreTheNamesInTheFile() {  // so a Hugging Face file loads straight in
        LanguageModel model = tiny();
        List<String> names = new ArrayList<>(model.stateDict().keySet());
        names.remove("lm_head.weight");  // the tied output layer: not in the file
        List<String> inFile = new ArrayList<>(new SafetensorsFile(TINY.resolve("model.safetensors")).read().keySet());
        names.sort(null);
        inFile.sort(null);
        assertEquals(inFile, names);
        assertSame(model.lmHead().weight(), model.backbone().embedTokens().weight());  // one table, two names
        assertEquals(model.stateDict().size() - 1, model.parameters().size());
        List<String> moeNames = new ArrayList<>(tiny(KINDS.get(2)).stateDict().keySet());
        assertTrue(moeNames.contains("model.layers.1.mlp.experts.3.down_proj.weight"));
        assertTrue(moeNames.contains("model.layers.1.mlp.router.weight"));
        assertTrue(MixtureOfExperts.expertParts(tiny()).isEmpty(), "a dense model has no experts");
    }
}
