package smalljson.parts.training;

/** AdamW's update loop in plain Java: what {@link AdamW} uses when Java runs without its vector module. */
final class PlainAdamW implements UpdateLoop {
    /**
     * Numbers start to end of one weight, worked out in the same order as PyTorch and the Python version:
     * m = m + (1 - beta1) * (grad - m); v = beta2 * v + (1 - beta2) * grad * grad;
     * data -= step_size * m / (sqrt(v) / root_correction + eps).
     * This is the update of the class comment, rearranged: m + (1 - beta1) * (grad - m) equals
     * beta1 * m + (1 - beta1) * grad, and step_size and root_correction hold the two bias corrections.
     */
    @Override
    public void update(float[] data, float[] grad, float[] m, float[] v, int start, int end, boolean decay,
                       float keep, float oneMinusBeta1, float oneMinusBeta2, float beta2, float rootCorrection, float eps,
                       float stepSize) {
        for (int i = start; i < end; i++) {
            if (decay) {
                data[i] *= keep;
            }
            m[i] += (grad[i] - m[i]) * oneMinusBeta1;  // the first average: beta1 * m + (1 - beta1) * grad
            v[i] = v[i] * beta2 + grad[i] * oneMinusBeta2 * grad[i];  // the second average, of the squared gradient
            float bottom = (float) Math.sqrt(v[i]) / rootCorrection + eps;
            data[i] -= m[i] * stepSize / bottom;
        }
    }
}
