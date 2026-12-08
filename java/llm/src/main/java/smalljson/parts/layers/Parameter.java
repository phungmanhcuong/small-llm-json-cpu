package smalljson.parts.layers;

import smalljson.math.Shape;
import smalljson.math.Tensor;

/** A learned weight table: a Tensor whose gradient is wanted. Always 32-bit numbers. */
public final class Parameter extends Tensor {
    public Parameter(float[] data, int... shape) {
        this(data, Shape.of(shape));
    }

    public Parameter(float[] data, Shape shape) {
        super(data, shape);
        requiresGrad = true;
    }

    /** Whether training moves this weight (LanguageModel.weightsToTrain freezes the lower layers with train_layers). */
    public void setRequiresGrad(boolean wanted) {
        requiresGrad = wanted;
    }
}
