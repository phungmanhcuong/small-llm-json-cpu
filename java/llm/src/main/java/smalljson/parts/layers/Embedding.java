package smalljson.parts.layers;

import smalljson.math.Shape;
import smalljson.math.Tensor;
import smalljson.parts.values.TokenIds;

/** A table with one row of {@code width} numbers for each of {@code count} tokens. It starts random (normal, spread 1). */
public final class Embedding extends Module {
    private final Parameter weight;

    public Embedding(int count, int width) {
        weight = weight("weight", new Parameter(Init.normal(count * width, 0.0, 1.0), count, width));
    }

    public Parameter weight() {
        return weight;
    }

    /** The rows for a batch of token numbers: (rows, length) whole numbers give (rows, length, width) numbers. */
    public Tensor forward(TokenIds ids) {
        return forward(ids.flat(), Shape.of(ids.rows(), ids.width()));
    }

    /** The rows for the token numbers {@code ids}, a table of shape {@code idsShape}. */
    public Tensor forward(int[] ids, Shape idsShape) {
        return Functions.embedding(ids, idsShape, weight);
    }
}
