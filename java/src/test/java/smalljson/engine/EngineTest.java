package smalljson.engine;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import org.junit.jupiter.api.Test;

import smalljson.Repo;

/**
 * The engine (Python: tests/test_engine.py). Every operation must give the Python engine's output and gradients on
 * the same inputs (recorded by record_java_engine.py); the Python tests check those gradients against finite
 * differences. The optimizer must give exactly the same bits.
 */
class EngineTest {
    private static final double RELATIVE = 2e-5;
    private static final double ABSOLUTE = 2e-6;

    @SuppressWarnings("unchecked")
    private static Map<String, Object> recorded() {
        return (Map<String, Object>) Repo.json("tests/fixtures/java/engine_cases.json");
    }

    static float[] floats(Object values) {
        List<?> list = (List<?>) values;
        float[] floats = new float[list.size()];
        for (int i = 0; i < floats.length; i++) {
            floats[i] = ((Number) list.get(i)).floatValue();
        }
        return floats;
    }

    static int[] ints(Object values) {
        return ((List<?>) values).stream().mapToInt(v -> ((Number) v).intValue()).toArray();
    }

    /** Close enough: the same numbers up to the last few bits (different adding orders). */
    static void assertClose(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what + ": count");
        for (int i = 0; i < expected.length; i++) {
            double allowed = ABSOLUTE + RELATIVE * Math.abs(expected[i]);
            assertTrue(Math.abs(expected[i] - actual[i]) <= allowed,
                       what + "[" + i + "]: Python " + expected[i] + ", Java " + actual[i]);
        }
    }

    /** The Java operation for each recorded case. */
    @SuppressWarnings("unchecked")
    private static Function<List<Parameter>, Tensor> operation(String name, Map<String, Object> extra) {
        switch (name) {
            case "add":
                return t -> t.get(0).add(t.get(1));
            case "sub":
                return t -> t.get(0).sub(t.get(1));
            case "mul":
                return t -> t.get(0).mul(t.get(1));
            case "div":
                return t -> t.get(0).div(t.get(1));
            case "scalar":
                return t -> t.get(0).mul(-1f).mul(3f).add(Tensor.scalar(1f));
            case "gate":
                return t -> t.get(1).add(t.get(0).mul(t.get(1)));
            case "reshape_transpose":
                return t -> t.get(0).reshape(4, 3).transpose(0, 1);
            case "transpose_4d":
                return t -> t.get(0).transpose(1, 2);
            case "rows":
                return t -> t.get(0).rows(ints(extra.get("rows")));
            case "sum_all":
                return t -> t.get(0).sum();
            case "sum_axis1":
                return t -> t.get(0).sum(1, false);
            case "sum_last_keep":
                return t -> t.get(0).sum(-1, true);
            case "mean_axis0":
                return t -> t.get(0).mean(0, false);
            case "mean_all":
                return t -> t.get(0).mean();
            case "linear":
                return t -> Functions.linear(t.get(0), t.get(1));
            case "embedding":
                return t -> Functions.embedding(ints(extra.get("ids")), ints(extra.get("ids_shape")), t.get(0));
            case "rms_norm":
                return t -> Functions.rmsNorm(t.get(0), t.get(1), 1e-5f);
            case "silu":
                return t -> Functions.silu(t.get(0));
            case "softmax":
                return t -> Functions.softmax(t.get(0));
            case "rotary":
                return t -> Functions.rotary(t.get(0), floats(extra.get("cos")), floats(extra.get("sin")));
            case "attention":
            case "attention_cache":
                return t -> Functions.attention(t.get(0), t.get(1), t.get(2), null);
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
                return t -> Functions.attention(t.get(0), t.get(1), t.get(2), mask);
            }
            case "cross_entropy":
                return t -> Functions.crossEntropy(t.get(0), ints(extra.get("targets")));
            case "topk":
                return t -> Functions.topk(t.get(0), 2).values;
            case "index_add":
                return t -> Functions.indexAdd(t.get(0), ints(extra.get("rows")), t.get(1));
            case "cat":
                return t -> Functions.cat(List.of(t.get(0), t.get(1)), 1);
            default:
                throw new IllegalArgumentException("no Java operation for the case " + name);
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void everyOperationGivesThePythonOutputAndGradients() {
        List<Object> cases = (List<Object>) recorded().get("cases");
        assertEquals(27, cases.size());
        for (Object one : cases) {
            Map<String, Object> c = (Map<String, Object>) one;
            String name = (String) c.get("name");
            List<Parameter> inputs = new ArrayList<>();
            for (Object input : (List<Object>) c.get("inputs")) {
                Map<String, Object> in = (Map<String, Object>) input;
                inputs.add(new Parameter(floats(in.get("data")), ints(in.get("shape"))));
            }
            Tensor out = operation(name, (Map<String, Object>) c.get("extra")).apply(inputs);
            Map<String, Object> expected = (Map<String, Object>) c.get("output");
            assertArrayEquals(ints(expected.get("shape")), out.shape(), name + ": shape");
            assertClose(floats(expected.get("data")), out.data, name + ": output");
            out.backward(floats(c.get("upstream")));
            List<Object> grads = (List<Object>) c.get("grads");
            for (int i = 0; i < inputs.size(); i++) {
                assertClose(floats(grads.get(i)), inputs.get(i).grad, name + ": gradient of input " + i);
            }
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void adamwGivesExactlyThePythonBits() {
        Map<String, Object> adamw = (Map<String, Object>) recorded().get("adamw");
        List<Object> start = (List<Object>) adamw.get("start");
        List<Parameter> weights = List.of(new Parameter(floats(start.get(0)), 40, 50),
                                          new Parameter(floats(start.get(1)), 300));
        List<Object> betas = (List<Object>) adamw.get("betas");
        AdamW optimizer = new AdamW(weights, 0.01, (Double) betas.get(0), (Double) betas.get(1), 1e-8, 0.1);
        for (Object step : (List<Object>) adamw.get("grads")) {
            for (int w = 0; w < weights.size(); w++) {
                weights.get(w).grad = floats(((List<Object>) step).get(w));
            }
            optimizer.step();
        }
        List<Object> after = (List<Object>) adamw.get("after");
        for (int w = 0; w < weights.size(); w++) {
            assertArrayEquals(floats(after.get(w)), weights.get(w).data, "weight " + w);  // exact
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void clippingShrinksAllGradientsByOneFactorAsPythonDoes() {
        Map<String, Object> clip = (Map<String, Object>) recorded().get("clip");
        List<Object> grads = (List<Object>) clip.get("grads");
        List<Parameter> weights = List.of(new Parameter(new float[4], 4), new Parameter(new float[6], 2, 3));
        for (int w = 0; w < 2; w++) {
            weights.get(w).grad = floats(grads.get(w));
        }
        double length = AdamW.clipGradNorm(weights, 1.0);
        assertEquals((Double) clip.get("length"), length, 1e-9 * length);
        List<Object> after = (List<Object>) clip.get("after");
        for (int w = 0; w < 2; w++) {
            assertArrayEquals(floats(after.get(w)), weights.get(w).grad, "gradient " + w);  // exact
        }
    }

    @Test
    void aTensorUsedTwiceGetsBothGradientsAndDetachStopsThem() {
        Parameter x = new Parameter(new float[] {1, 2, 3}, 3);
        x.mul(x).sum().backward();
        assertArrayEquals(new float[] {2, 4, 6}, x.grad);
        Parameter y = new Parameter(new float[] {1, 2}, 2);
        y.add(y.detach()).sum().backward();
        assertArrayEquals(new float[] {1, 1}, y.grad);
    }

    @Test
    void noGradKeepsNothingAndBackwardNeedsWeights() {
        Parameter x = new Parameter(new float[] {1, 2}, 2);
        try (var off = Tensor.noGrad()) {
            Tensor y = x.mul(2f);
            assertFalse(y.requiresGrad());
            assertThrows(IllegalStateException.class, y::backward);
        }
        assertTrue(x.mul(2f).requiresGrad());
        assertThrows(IllegalStateException.class, () -> Tensor.scalar(1f).mul(2f).backward());
        assertThrows(IllegalArgumentException.class, () -> x.mul(2f).backward());  // two numbers need a gradient
        assertThrows(IllegalArgumentException.class, () -> x.mul(2f).backward(new float[3]));
        x.mul(2f).backward(new float[] {1, 1});
        assertArrayEquals(new float[] {2, 2}, x.grad);
    }

    @Test
    void everyWeightGetsAGradientArrayOfItsOwn() {
        Parameter a = new Parameter(new float[] {1, 2}, 2);
        Parameter b = new Parameter(new float[] {3, 4}, 2);
        a.add(b).backward(new float[] {1, 1});  // add hands the same gradient array to both inputs
        assertNotSame(a.grad, b.grad);
        AdamW.clipGradNorm(List.of(a, b), 1.0);  // so clipping shrinks each once
        assertEquals(b.grad[0], a.grad[0]);
        assertEquals(0.5, a.grad[0], 1e-6);
    }

    @Test
    void attentionAndLossRefuseWhatTheyCannotDo() {
        Tensor q = Tensor.zeros(1, 2, 2, 4);
        Tensor k = Tensor.zeros(1, 1, 2, 4);
        boolean[][] seesNothing = {{true, false, false, false}};
        assertThrows(IllegalArgumentException.class, () -> Functions.attention(q, k, k, seesNothing));
        assertThrows(IllegalArgumentException.class, () -> Functions.attention(q, k, k, new boolean[][] {{true}}));
        assertThrows(IllegalArgumentException.class,
                     () -> Functions.crossEntropy(Tensor.zeros(2, 3), new int[] {1, -100}));
    }

    @Test
    void eachWeightCountsItsOwnAdamwSteps() {
        Parameter used = new Parameter(new float[] {1}, 1);
        Parameter idle = new Parameter(new float[] {1}, 1);
        AdamW optimizer = new AdamW(List.of(used, idle), 0.1, 0.9, 0.95, 1e-8, 0);
        used.grad = new float[] {1};
        optimizer.step();
        assertEquals(1, optimizer.steps(0));
        assertEquals(0, optimizer.steps(1));  // no gradient: no step
        assertEquals(1f, idle.data[0]);
        optimizer.zeroGrad();
        assertNull(used.grad);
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
