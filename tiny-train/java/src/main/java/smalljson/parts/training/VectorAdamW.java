package smalljson.parts.training;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * AdamW's update loop with the JDK's vector API (an "incubator" module of Java 17: start Java with
 * {@code --add-modules jdk.incubator.vector}). {@link AdamW} uses it when that module is there, and
 * {@link PlainAdamW} otherwise. Each step works on 4 numbers at once (on an ARM or Apple CPU).
 */
final class VectorAdamW implements UpdateLoop {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    private static final int LANES = SPECIES.length();

    private final UpdateLoop rest = new PlainAdamW();  // for the last few numbers, fewer than one vector

    /**
     * One piece of an AdamW step (numbers start to end), in exactly the order of {@link PlainAdamW}'s loop, operation
     * by operation and with no fma, so both give the same bits as the Python version.
     */
    @Override
    public void update(float[] data, float[] grad, float[] m, float[] v, int start, int end, boolean decay,
                       float keep, float oneMinusBeta1, float oneMinusBeta2, float beta2, float rootCorrection, float eps,
                       float stepSize) {
        int i = start;
        for (; i + LANES <= end; i += LANES) {
            FloatVector g = FloatVector.fromArray(SPECIES, grad, i);
            FloatVector d = FloatVector.fromArray(SPECIES, data, i);
            if (decay) {
                d = d.mul(keep);
            }
            FloatVector first = FloatVector.fromArray(SPECIES, m, i);
            first = first.add(g.sub(first).mul(oneMinusBeta1));  // m + (1 - beta1) * (grad - m)
            FloatVector second = FloatVector.fromArray(SPECIES, v, i).mul(beta2).add(g.mul(oneMinusBeta2).mul(g));
            FloatVector bottom = second.lanewise(VectorOperators.SQRT).div(rootCorrection).add(eps);
            first.intoArray(m, i);
            second.intoArray(v, i);
            d.sub(first.mul(stepSize).div(bottom)).intoArray(data, i);
        }
        rest.update(data, grad, m, v, i, end, decay, keep, oneMinusBeta1, oneMinusBeta2, beta2, rootCorrection, eps, stepSize);
    }
}
