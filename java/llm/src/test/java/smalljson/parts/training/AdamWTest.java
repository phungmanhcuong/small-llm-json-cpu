package smalljson.parts.training;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static smalljson.Recorded.floats;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

import smalljson.Repo;
import smalljson.parts.layers.Parameter;

/**
 * The optimizer and gradient clipping (Python: tests/test_engine.py). AdamW must give exactly the same bits as the
 * Python version (recorded by record_java_engine.py).
 */
class AdamWTest {
    @SuppressWarnings("unchecked")
    private static Map<String, Object> recorded() {
        return (Map<String, Object>) Repo.json("tests/fixtures/java/engine_cases.json");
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
                weights.get(w).setGrad(floats(((List<Object>) step).get(w)));
            }
            optimizer.step();
        }
        List<Object> after = (List<Object>) adamw.get("after");
        for (int w = 0; w < weights.size(); w++) {
            assertArrayEquals(floats(after.get(w)), weights.get(w).data(), "weight " + w);  // exact
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void clippingShrinksAllGradientsByOneFactorAsPythonDoes() {
        Map<String, Object> clip = (Map<String, Object>) recorded().get("clip");
        List<Object> grads = (List<Object>) clip.get("grads");
        List<Parameter> weights = List.of(new Parameter(new float[4], 4), new Parameter(new float[6], 2, 3));
        for (int w = 0; w < 2; w++) {
            weights.get(w).setGrad(floats(grads.get(w)));
        }
        double length = AdamW.clipGradNorm(weights, 1.0);
        assertEquals((Double) clip.get("length"), length, 1e-9 * length);
        List<Object> after = (List<Object>) clip.get("after");
        for (int w = 0; w < 2; w++) {
            assertArrayEquals(floats(after.get(w)), weights.get(w).grad(), "gradient " + w);  // exact
        }
    }

    @Test
    void everyWeightGetsAGradientArrayOfItsOwn() {
        Parameter a = new Parameter(new float[] {1, 2}, 2);
        Parameter b = new Parameter(new float[] {3, 4}, 2);
        a.add(b).backward(new float[] {1, 1});  // add hands the same gradient array to both inputs
        assertNotSame(a.grad(), b.grad());
        AdamW.clipGradNorm(List.of(a, b), 1.0);  // so clipping shrinks each once
        assertEquals(b.grad()[0], a.grad()[0]);
        assertEquals(0.5, a.grad()[0], 1e-6);
    }

    @Test
    void eachWeightCountsItsOwnAdamwSteps() {
        Parameter used = new Parameter(new float[] {1}, 1);
        Parameter idle = new Parameter(new float[] {1}, 1);
        AdamW optimizer = new AdamW(List.of(used, idle), 0.1, 0.9, 0.95, 1e-8, 0);
        used.setGrad(new float[] {1});
        optimizer.step();
        assertEquals(1, optimizer.steps(0));
        assertEquals(0, optimizer.steps(1));  // no gradient: no step
        assertEquals(1f, idle.data()[0]);
        optimizer.zeroGrad();
        assertNull(used.grad());
    }
}
