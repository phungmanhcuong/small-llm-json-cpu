package smalljson.math;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static smalljson.Recorded.assertClose;
import static smalljson.Recorded.floats;
import static smalljson.Recorded.ints;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import org.junit.jupiter.api.Test;

import smalljson.Repo;

/**
 * The tensor and its backward pass (Python: tests/test_engine.py). Every tensor operation must give the Python
 * engine's output and gradients on the same inputs (recorded by record_java_engine.py); the Python tests check those
 * gradients against finite differences.
 */
class TensorTest {
    /** The recorded cases that are tensor operations. The other 13 are model operations: llm's FunctionsTest. */
    static final List<String> CASES = List.of("add", "sub", "mul", "div", "scalar", "gate", "reshape_transpose",
                                              "transpose_4d", "rows", "sum_all", "sum_axis1", "sum_last_keep",
                                              "mean_axis0", "mean_all");

    /** A tensor whose gradient is wanted, like a weight (the llm module's Parameter). */
    static Tensor weight(float[] data, int... shape) {
        Tensor tensor = new Tensor(data, shape);
        tensor.requiresGrad = true;
        return tensor;
    }

    /** The Java operation for each recorded tensor case. */
    private static Function<List<Tensor>, Tensor> operation(String name, Map<String, Object> extra) {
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
            default:
                throw new IllegalArgumentException("no tensor operation for the case " + name);
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void everyTensorOperationGivesThePythonOutputAndGradients() {
        Map<String, Object> recorded = (Map<String, Object>) Repo.json("tests/fixtures/java/engine_cases.json");
        int checked = 0;
        for (Object one : (List<Object>) recorded.get("cases")) {
            Map<String, Object> c = (Map<String, Object>) one;
            String name = (String) c.get("name");
            if (!CASES.contains(name)) {
                continue;  // a model operation
            }
            List<Tensor> inputs = new ArrayList<>();
            for (Object input : (List<Object>) c.get("inputs")) {
                Map<String, Object> in = (Map<String, Object>) input;
                inputs.add(weight(floats(in.get("data")), ints(in.get("shape"))));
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
        assertEquals(CASES.size(), checked, "every tensor case is in the recorded file");
    }

    @Test
    void aTensorUsedTwiceGetsBothGradientsAndDetachStopsThem() {
        Tensor x = weight(new float[] {1, 2, 3}, 3);
        x.mul(x).sum().backward();
        assertArrayEquals(new float[] {2, 4, 6}, x.grad());
        Tensor y = weight(new float[] {1, 2}, 2);
        y.add(y.detach()).sum().backward();
        assertArrayEquals(new float[] {1, 1}, y.grad());
    }

    @Test
    void noGradKeepsNothingAndBackwardNeedsWeights() {
        Tensor x = weight(new float[] {1, 2}, 2);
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
        assertArrayEquals(new float[] {2, 2}, x.grad());
    }

    @Test
    void argmaxTakesTheFirstOfATieAndANanWinsAsInNumpy() {
        float nan = Float.NaN;
        float inf = Float.POSITIVE_INFINITY;
        Tensor scores = new Tensor(new float[] {1, 3, 3, 2, nan, 5, nan, 0, 1, nan, 9, 9, -inf, -inf, -inf, -inf,
                                                0, -1, 7, 7}, 5, 4);
        assertArrayEquals(new int[] {1, 0, 1, 0, 2}, scores.argmax());  // what NumPy's argmax(axis=-1) gave
    }
}
