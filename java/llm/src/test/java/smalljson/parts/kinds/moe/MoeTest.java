package smalljson.parts.kinds.moe;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;

import smalljson.core.Model;
import smalljson.math.Tensor;
import smalljson.parts.kinds.moe.MixtureOfExperts.ExpertFeedForward;
import smalljson.parts.layers.Init;
import smalljson.parts.model.FeedForward;
import smalljson.parts.model.LanguageModel;

/** The mixture-of-experts parts (Python: the MoE tests of tests/test_training.py). */
class MoeTest {
    private static Tensor numbers(long seed, int... shape) {
        Random random = new Random(seed);
        float[] values = new float[smalljson.math.Shape.of(shape).count()];
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) random.nextGaussian();
        }
        return new Tensor(values, shape);
    }

    @Test
    void paddingGoesToNoExpertAndTheBalanceLossCountsRealTokensOnly() {
        Init.seed(0);
        ExpertFeedForward part = new ExpertFeedForward(new FeedForward(32, 64), 4, 2);
        boolean[] real = new boolean[20];
        java.util.Arrays.fill(real, true);
        java.util.Arrays.fill(real, 16, 20, false);  // the second row is shorter: 4 padding positions
        Tensor x = numbers(0, 2, 10, 32);
        float[] full = part.forward(x).data();
        part.startTrainingPass(real);
        float[] masked = part.forward(x).data();
        int[] routed = part.rowsPerExpert();
        for (int t = 0; t < 16; t++) {  // real tokens get the same answer
            for (int c = 0; c < 32; c++) {
                assertEquals(full[t * 32 + c], masked[t * 32 + c], 1e-6);
            }
        }
        assertEquals(2 * 16, java.util.Arrays.stream(routed).sum());  // the experts ran on real tokens only
        float withMask = part.balanceLoss().item();
        part.startTrainingPass(null);
        part.forward(new Tensor(java.util.Arrays.copyOf(x.data(), 16 * 32), 1, 16, 32));
        assertEquals(withMask, part.balanceLoss().item(), 1e-6);  // the balance loss counts the real tokens alone
        part.startTrainingPass(new boolean[5]);
        assertThrows(IllegalArgumentException.class, () -> part.forward(x));  // a mask that does not fit
    }

    @Test
    void aTopOneRouterLearnsFromTheAnswers() {  // top / top.detach() is 1, but its gradient is not 0
        Init.seed(0);
        ExpertFeedForward part = new ExpertFeedForward(new FeedForward(16, 32), 4, 1);
        Tensor out = part.forward(numbers(1, 20, 16));
        out.mul(out).sum().backward();
        double length = 0;
        float[] routerGrad = part.namedWeights().stream().filter(w -> w.getKey().equals("router.weight")).findFirst()
            .orElseThrow().getValue().grad();
        for (float g : routerGrad) {
            length += (double) g * g;
        }
        assertTrue(Math.sqrt(length) > 1e-3);
    }

    @Test
    void anOldBalanceLossIsClearedByTheNextPass() {
        Init.seed(0);
        LanguageModel model = smalljson.parts.training.TrainingTest.smallModel(new MixtureOfExperts());
        smalljson.parts.values.TokenIds ids = smalljson.parts.training.TrainingTest.aBatch(3).ids();
        model.train(true);
        Model.scores(model, Model.hiddenStates(model, ids));
        for (ExpertFeedForward part : MixtureOfExperts.expertParts(model)) {
            assertNotNull(part.balanceLoss());
        }
        model.eval();
        Model.scores(model, Model.hiddenStates(model, ids));
        for (ExpertFeedForward part : MixtureOfExperts.expertParts(model)) {
            assertNull(part.balanceLoss());
        }
    }
}
