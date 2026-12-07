package smalljson.parts.training;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import smalljson.math.MatMul;
import smalljson.math.Threads;
import smalljson.parts.layers.Parameter;

/**
 * Moving the weights after a backward pass: the AdamW optimizer and gradient clipping, as PyTorch does them (Python:
 * parts/training/adamw.py).
 *
 * <p>AdamW keeps two running averages for each weight: of its gradient (momentum: steadier steps) and of its squared
 * gradient (its typical size: a weight with jumpy gradients takes smaller steps). Each step:
 *
 * <pre>
 *   m = beta1 * m + (1 - beta1) * grad
 *   v = beta2 * v + (1 - beta2) * grad * grad
 *   weight -= lr * (m / (1 - beta1^step)) / (sqrt(v / (1 - beta2^step)) + eps)
 * </pre>
 *
 * The divisions by (1 - beta^step) correct the averages for starting at 0. weight_decay pulls every weight a little
 * toward 0 before the step (0 in this project). The arithmetic is done in exactly the Python version's order, number
 * by number, in 32-bit floats, so both give the same bits.
 */
public final class AdamW {
    private static final int PIECE = 1 << 16;  // numbers per piece of work

    private final List<Parameter> weights;
    private final float[][] m;
    private final float[][] v;
    private final int[] steps;  // each weight's own count of steps, as in PyTorch
    private final double beta1;
    private final double beta2;
    private final double eps;
    private final double weightDecay;
    private double lr;

    public AdamW(List<Parameter> weights, double lr, double beta1, double beta2, double eps, double weightDecay) {
        this.weights = new ArrayList<>(weights);
        this.lr = lr;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.eps = eps;
        this.weightDecay = weightDecay;
        m = new float[this.weights.size()][];
        v = new float[this.weights.size()][];
        for (int i = 0; i < m.length; i++) {
            m[i] = new float[this.weights.get(i).data.length];
            v[i] = new float[this.weights.get(i).data.length];
        }
        steps = new int[this.weights.size()];
    }

    public void setLr(double lr) {
        this.lr = lr;
    }

    /** The weights it moves. Training clips their gradients together before each step (Training.step). */
    public List<Parameter> weights() {
        return Collections.unmodifiableList(weights);
    }

    public int steps(int weight) {
        return steps[weight];
    }

    /** Forget the gradients of the last step (they would otherwise add up). */
    public void zeroGrad() {
        for (Parameter weight : weights) {
            weight.grad = null;
        }
    }

    /**
     * Moves every weight that has a gradient, piece by piece, on all cores. A weight without a gradient (an expert
     * that got no tokens this time) skips the step, and so does its count of steps: as in PyTorch, its first real
     * step then gets the corrections of a first step.
     */
    public void step() {
        boolean decay = weightDecay != 0;
        float keep = (float) (1 - lr * weightDecay);
        float oneMinusBeta1 = (float) (1 - beta1);
        float oneMinusBeta2 = (float) (1 - beta2);
        float beta2f = (float) beta2;
        float epsf = (float) eps;
        for (int w = 0; w < weights.size(); w++) {
            Parameter weight = weights.get(w);
            if (weight.grad == null) {
                continue;
            }
            steps[w]++;
            float stepSize = (float) (lr / (1 - Math.pow(beta1, steps[w])));
            float rootCorrection = (float) Math.sqrt(1 - Math.pow(beta2, steps[w]));  // sqrt(v / c) = sqrt(v) / sqrt(c)
            float[] data = weight.data;
            float[] grad = weight.grad;
            float[] mw = m[w];
            float[] vw = v[w];
            Threads.parallelFor(data.length, PIECE, (start, end) -> {
                if (MatMul.VECTORS) {
                    VectorAdamW.update(data, grad, mw, vw, start, end, decay, keep, oneMinusBeta1, oneMinusBeta2, beta2f,
                                       rootCorrection, epsf, stepSize);
                } else {
                    plainUpdate(data, grad, mw, vw, start, end, decay, keep, oneMinusBeta1, oneMinusBeta2, beta2f, rootCorrection,
                                epsf, stepSize);
                }
            });
        }
    }

    /**
     * Numbers start to end of one weight, worked out in the same order as PyTorch and the Python version:
     * m = m + (1 - beta1) * (grad - m); v = beta2 * v + (1 - beta2) * grad * grad;
     * data -= step_size * m / (sqrt(v) / root_correction + eps).
     * This is the update of the class comment, rearranged: m + (1 - beta1) * (grad - m) equals
     * beta1 * m + (1 - beta1) * grad, and step_size and root_correction hold the two bias corrections.
     */
    static void plainUpdate(float[] data, float[] grad, float[] m, float[] v, int start, int end, boolean decay,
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

    /**
     * Treats all the gradients together as one long list of numbers. If the list is longer than maxLength (its
     * length is the square root of the sum of all the squares), every gradient is shrunk by the same factor, so the
     * length becomes maxLength and the direction stays. Returns the length before shrinking. The squares are added up
     * as 64-bit numbers, piece by piece and the pieces in order, so the result does not depend on the thread count.
     */
    public static double clipGradNorm(List<Parameter> weights, double maxLength) {
        double squares = 0;
        for (Parameter weight : weights) {
            if (weight.grad == null) {
                continue;
            }
            float[] grad = weight.grad;
            double[] pieces = new double[(grad.length + PIECE - 1) / PIECE];
            Threads.parallelFor(pieces.length, 1, (first, last) -> {
                for (int p = first; p < last; p++) {
                    double sum = 0;
                    for (int i = p * PIECE; i < Math.min(grad.length, (p + 1) * PIECE); i++) {
                        sum += (double) grad[i] * grad[i];
                    }
                    pieces[p] = sum;
                }
            });
            for (double piece : pieces) {
                squares += piece;
            }
        }
        double length = Math.sqrt(squares);
        double factor = maxLength / (length + 1e-6);  // the 1e-6 avoids dividing by 0, as in PyTorch
        if (factor < 1.0) {
            float shrink = (float) factor;
            for (Parameter weight : weights) {
                if (weight.grad != null) {
                    float[] grad = weight.grad;
                    Threads.parallelFor(grad.length, PIECE, (start, end) -> {
                        for (int i = start; i < end; i++) {
                            grad[i] *= shrink;
                        }
                    });
                }
            }
        }
        return length;
    }
}
