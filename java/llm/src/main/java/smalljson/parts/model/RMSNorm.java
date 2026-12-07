package smalljson.parts.model;

import smalljson.math.Tensor;
import smalljson.parts.layers.Functions;
import smalljson.parts.layers.Module;
import smalljson.parts.layers.Parameter;

/** Divides each token's numbers by their root mean square, then multiplies them by learned weights. */
public final class RMSNorm extends Module {
    private final Parameter weight;
    private final float eps;

    public RMSNorm(int size, double eps) {
        float[] ones = new float[size];
        java.util.Arrays.fill(ones, 1f);
        weight = weight("weight", new Parameter(ones, size));
        this.eps = (float) eps;
    }

    public Tensor forward(Tensor x) {
        return Functions.rmsNorm(x, weight, eps);
    }
}
