package smalljson.parts.layers;

import smalljson.math.Shape;
import smalljson.math.Tensor;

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
    public Tensor forward(int[][] ids) {
        int length = ids[0].length;
        int[] flat = new int[ids.length * length];
        for (int row = 0; row < ids.length; row++) {
            System.arraycopy(ids[row], 0, flat, row * length, length);
        }
        return forward(flat, Shape.of(ids.length, length));
    }

    /** The rows for the token numbers {@code ids}, a table of shape {@code idsShape}. */
    public Tensor forward(int[] ids, Shape idsShape) {
        return Functions.embedding(ids, idsShape, weight);
    }
}
