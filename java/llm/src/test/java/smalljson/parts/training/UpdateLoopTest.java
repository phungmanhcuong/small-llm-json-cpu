package smalljson.parts.training;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

import java.util.Random;

import org.junit.jupiter.api.Test;

import smalljson.math.Matrix;

/** The two AdamW loops do the same arithmetic in the same order: the same bits, with or without weight decay. */
class UpdateLoopTest {
    private static float[] numbers(int count, long seed) {
        Random random = new Random(seed);
        float[] values = new float[count];
        for (int i = 0; i < count; i++) {
            values[i] = (float) random.nextGaussian();
        }
        return values;
    }

    @Test
    void thePlainLoopAndTheVectorLoopGiveTheSameBits() {
        if (!Matrix.VECTORS) {
            return;  // this run has no vector module: there is only the plain loop to run
        }
        for (boolean decay : new boolean[] {false, true}) {
            float[][] results = new float[2][];
            UpdateLoop[] loops = {new PlainAdamW(), new VectorAdamW()};
            for (int which = 0; which < 2; which++) {
                float[] data = numbers(1003, 1);  // not a multiple of a vector's width: the last numbers too
                float[] m = numbers(1003, 2);
                float[] v = numbers(1003, 3);
                for (int i = 0; i < v.length; i++) {
                    v[i] = Math.abs(v[i]);
                }
                loops[which].update(data, numbers(1003, 4), m, v, 5, 1000, decay, 0.999f, 0.1f, 0.05f, 0.95f, 0.7f,
                                    1e-8f, 2e-4f);
                results[which] = data;
            }
            assertArrayEquals(results[0], results[1], 0f, "decay " + decay);
        }
    }
}
