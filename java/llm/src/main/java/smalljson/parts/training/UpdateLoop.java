package smalljson.parts.training;

/**
 * The inner loop of an AdamW step: it moves some numbers of one weight. There are two, {@link PlainAdamW} and
 * {@link VectorAdamW}; both do the same arithmetic in the same order, so they give the same bits. {@link AdamW}
 * picks one when the program starts.
 */
interface UpdateLoop {
    /**
     * Moves numbers start to end of one weight (data) by its gradient, and updates the two running averages m and v.
     * The other numbers are worked out once per weight by {@link AdamW#step}.
     */
    void update(float[] data, float[] grad, float[] m, float[] v, int start, int end, boolean decay, float keep,
                float oneMinusBeta1, float oneMinusBeta2, float beta2, float rootCorrection, float eps, float stepSize);
}
