package smalljson.parts.layers;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static smalljson.Recorded.assertClose;
import static smalljson.Recorded.floats;
import static smalljson.Recorded.ints;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;

import org.junit.jupiter.api.Test;

import smalljson.Repo;
import smalljson.math.Tensor;

/**
 * The model operations (Python: tests/test_engine.py): linear, embedding, RMS norm, SiLU, softmax, rotary,
 * attention, cross-entropy, top-k, index-add and cat. Each must give the Python engine's output and gradients on the
 * same inputs (recorded by record_java_engine.py); the Python tests check those gradients against finite differences.
 */
class FunctionsTest {
    /** The recorded cases that are tensor operations: the math module's TensorTest checks them. */
    private static final Set<String> TENSOR_CASES = Set.of("add", "sub", "mul", "div", "scalar", "gate",
                                                           "reshape_transpose", "transpose_4d", "rows", "sum_all",
                                                           "sum_axis1", "sum_last_keep", "mean_axis0", "mean_all");

    /** The Java operation for each recorded case of a model operation. */
    @SuppressWarnings("unchecked")
    private static Function<List<Parameter>, Tensor> operation(String name, Map<String, Object> extra) {
        switch (name) {
            case "linear":
                return t -> Functions.linear(t.get(0), t.get(1));
            case "embedding":
                return t -> Functions.embedding(ints(extra.get("ids")), smalljson.math.Shape.of(ints(extra.get("ids_shape"))), t.get(0));
            case "rms_norm":
                return t -> Functions.rmsNorm(t.get(0), t.get(1), 1e-5f);
            case "silu":
                return t -> Functions.silu(t.get(0));
            case "softmax":
                return t -> Functions.softmax(t.get(0));
            case "rotary":
                return t -> Functions.rotary(t.get(0), new smalljson.parts.values.Angles(
                    floats(extra.get("cos")), floats(extra.get("sin")), t.get(0).dim(0), t.get(0).dim(2), t.get(0).dim(3)));
            case "attention":
            case "attention_cache":
                return t -> Functions.attention(t.get(0), t.get(1), t.get(2), new smalljson.parts.values.CausalMask());
            case "attention_mask": {
                List<Object> rows = (List<Object>) extra.get("mask");
                boolean[][] mask = new boolean[rows.size()][];
                for (int r = 0; r < mask.length; r++) {
                    List<Object> row = (List<Object>) rows.get(r);
                    mask[r] = new boolean[row.size()];
                    for (int i = 0; i < row.size(); i++) {
                        mask[r][i] = (Boolean) row.get(i);
                    }
                }
                return t -> Functions.attention(t.get(0), t.get(1), t.get(2),
                    new smalljson.parts.values.PaddedMask(mask, t.get(1).dim(2)));
            }
            case "cross_entropy":
                return t -> Functions.crossEntropy(t.get(0), ints(extra.get("targets")));
            case "topk":
                return t -> Functions.topk(t.get(0), 2).values();
            case "index_add":
                return t -> Functions.indexAdd(t.get(0), ints(extra.get("rows")), t.get(1));
            case "cat":
                return t -> Functions.cat(List.of(t.get(0), t.get(1)), 1);
            case "dyn_conv": {
                List<Object> rows = (List<Object>) extra.get("reach");
                int[] reach = rows.stream().flatMapToInt(row -> java.util.Arrays.stream(ints(row))).toArray();
                return t -> Functions.dynConv(t.get(0), t.get(1), t.get(2), t.get(3), reach, null, 0);
            }
            default:
                throw new IllegalArgumentException("no Java operation for the case " + name);
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void everyOperationGivesThePythonOutputAndGradients() {
        Map<String, Object> recorded = (Map<String, Object>) Repo.json("tests/fixtures/java/engine_cases.json");
        List<Object> cases = (List<Object>) recorded.get("cases");
        assertEquals(28, cases.size());
        int checked = 0;
        for (Object one : cases) {
            Map<String, Object> c = (Map<String, Object>) one;
            String name = (String) c.get("name");
            if (TENSOR_CASES.contains(name)) {
                continue;  // checked by the math module's TensorTest; any other case must be known here
            }
            List<Parameter> inputs = new ArrayList<>();
            for (Object input : (List<Object>) c.get("inputs")) {
                Map<String, Object> in = (Map<String, Object>) input;
                inputs.add(new Parameter(floats(in.get("data")), ints(in.get("shape"))));
            }
            Tensor out = operation(name, (Map<String, Object>) c.get("extra")).apply(inputs);
            Map<String, Object> expected = (Map<String, Object>) c.get("output");
            assertArrayEquals(ints(expected.get("shape")), out.shape().sizes(), name + ": shape");
            assertClose(floats(expected.get("data")), out.data(), name + ": output");
            out.backward(floats(c.get("upstream")));
            List<Object> grads = (List<Object>) c.get("grads");
            for (int i = 0; i < inputs.size(); i++) {
                assertClose(floats(grads.get(i)), inputs.get(i).grad(), name + ": gradient of input " + i);
            }
            checked++;
        }
        assertEquals(28 - TENSOR_CASES.size(), checked);  // 14: with TensorTest's 14, every case is checked
    }

    @Test
    void attentionAndLossRefuseWhatTheyCannotDo() {
        Tensor q = Tensor.zeros(1, 2, 2, 4);
        Tensor k = Tensor.zeros(1, 1, 2, 4);
        var seesNothing = new smalljson.parts.values.PaddedMask(new boolean[][] {{true, false, false, false}}, 2);
        assertThrows(IllegalArgumentException.class, () -> Functions.attention(q, k, k, seesNothing));
        var tooSmall = new smalljson.parts.values.PaddedMask(new boolean[][] {{true}}, 1);
        assertThrows(IllegalArgumentException.class, () -> Functions.attention(q, k, k, tooSmall));
        assertThrows(IllegalArgumentException.class,
                     () -> Functions.crossEntropy(Tensor.zeros(2, 3), new int[] {1, -100}));
    }

    @Test
    void initIsRepeatableAndCanBeSwitchedOff() {
        Init.seed(5);
        float[] first = Init.normal(4, 0, 0.02);
        Init.seed(5);
        assertArrayEquals(first, Init.normal(4, 0, 0.02));
        try (var off = Init.noRandomWeights()) {
            try (var inner = Init.noRandomWeights()) {
                assertArrayEquals(new float[3], Init.uniform(3, -1, 1));
            }
            assertArrayEquals(new float[3], Init.uniform(3, -1, 1));  // the outer one is still on
        }
        assertFalse(Init.uniform(3, -1, 1)[0] == 0f);
    }
}
