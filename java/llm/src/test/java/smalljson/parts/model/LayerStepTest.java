package smalljson.parts.model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;

import org.junit.jupiter.api.Test;

import smalljson.math.Tensor;
import smalljson.parts.layers.Parameter;

/** The two kinds of step: a plain one passes the layer's result on; a gated one keeps a share of the change. */
class LayerStepTest {
    private static final Tensor BEFORE = new Tensor(new float[] {1f, 2f, 3f}, 3);
    private static final Tensor AFTER = new Tensor(new float[] {2f, 4f, 9f}, 3);

    @Test
    void aPlainStepPassesTheLayersResultOn() {
        LayerStep step = new LayerStep.Plain(4, 4);
        assertSame(AFTER, step.result(BEFORE, AFTER));
        assertEquals(4, step.layer());
        assertEquals(4, step.cacheEntry());
    }

    @Test
    void aGatedStepKeepsTheGatesShareOfTheChange() {
        LayerStep closed = new LayerStep.Gated(15, 30, new Parameter(new float[] {0f}));
        assertArrayEquals(BEFORE.data(), closed.result(BEFORE, AFTER).data(), 0f, "a gate at 0 changed the numbers");
        LayerStep open = new LayerStep.Gated(15, 30, new Parameter(new float[] {1f}));
        assertArrayEquals(AFTER.data(), open.result(BEFORE, AFTER).data(), 0f);
        LayerStep half = new LayerStep.Gated(15, 30, new Parameter(new float[] {0.5f}));
        assertArrayEquals(new float[] {1.5f, 3f, 6f}, half.result(BEFORE, AFTER).data(), 0f);
    }

    @Test
    void aGateAtZeroCanStillLearn() {
        Parameter gate = new Parameter(new float[] {0f});
        new LayerStep.Gated(15, 30, gate).result(BEFORE, AFTER).sum().backward();
        assertNotNull(gate.grad());
        assertEquals(1f + 2f + 6f, gate.grad()[0], "the gate's gradient is the change, added up");
    }
}
