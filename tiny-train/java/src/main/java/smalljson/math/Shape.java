package smalljson.math;

import java.util.Arrays;

/**
 * The sizes of a tensor along each of its axes: (8, 12, 576) is 8 rows of 12 tokens with 576 numbers each. A shape
 * never changes; {@link #with} and {@link #without} return a new one. The shape () holds one number.
 */
public final class Shape {
    private final int[] sizes;
    private final int count;

    private Shape(int[] sizes) {
        long total = 1;
        for (int size : sizes) {
            if (size < 0) {
                throw new IllegalArgumentException("a negative size in " + Arrays.toString(sizes));
            }
            total = Math.multiplyExact(total, (long) size);  // refuses a count too big even for a 64-bit number
        }
        this.sizes = sizes;
        this.count = Math.toIntExact(total);
    }

    /** The shape with these sizes: {@code Shape.of(8, 576)}; {@code Shape.of()} is the shape of one number. */
    public static Shape of(int... sizes) {
        return new Shape(sizes.clone());
    }

    /** How many axes there are. */
    public int rank() {
        return sizes.length;
    }

    /** The size along one axis; -1 is the last axis, -2 the one before it. */
    public int dim(int axis) {
        return sizes[index(axis)];
    }

    /** An axis as a number from 0: -1 is the last axis. An axis the shape does not have is refused. */
    public int axis(int axis) {
        return index(axis);
    }

    /** The size along the last axis: how many numbers one row has. A shape () gives 1. */
    public int last() {
        return sizes.length == 0 ? 1 : sizes[sizes.length - 1];
    }

    /** How many numbers a tensor of this shape holds; a shape () holds one. */
    public int count() {
        return count;
    }

    /** The sizes without a copy, for this package's own loops, which read the array and never change it. */
    int[] sizesForReading() {
        return sizes;
    }

    /** The sizes as a new array. */
    public int[] sizes() {
        return sizes.clone();
    }

    /** This shape with another size along one axis: (8, 576).with(-1, 49152) is (8, 49152). */
    public Shape with(int axis, int size) {
        int[] changed = sizes.clone();
        changed[index(axis)] = size;
        return new Shape(changed);
    }

    /** This shape with one axis left out: (8, 12, 576).without(1) is (8, 576). */
    public Shape without(int axis) {
        int gone = index(axis);
        int[] kept = new int[sizes.length - 1];
        for (int i = 0, j = 0; i < sizes.length; i++) {
            if (i != gone) {
                kept[j++] = sizes[i];
            }
        }
        return new Shape(kept);
    }

    /** This shape with one more axis at the end: (8, 12).then(576) is (8, 12, 576). */
    public Shape then(int size) {
        int[] longer = Arrays.copyOf(sizes, sizes.length + 1);
        longer[sizes.length] = size;
        return new Shape(longer);
    }

    /**
     * The shape of x + y when x has this shape and y the other ("broadcasting", as in NumPy): the shapes are lined up
     * from the right, and an axis of size 1, or a missing axis on the left, is repeated to fit the other side.
     * (8, 576) and (576) give (8, 576). Shapes that do not fit are refused.
     */
    public Shape broadcast(Shape other) {
        return new Shape(Broadcast.shape(sizes, other.sizes));
    }

    private int index(int axis) {
        int at = axis < 0 ? sizes.length + axis : axis;
        if (at < 0 || at >= sizes.length) {
            throw new IndexOutOfBoundsException("no axis " + axis + " in the shape " + this);
        }
        return at;
    }

    @Override
    public boolean equals(Object o) {
        return o instanceof Shape other && Arrays.equals(sizes, other.sizes);
    }

    @Override
    public int hashCode() {
        return Arrays.hashCode(sizes);
    }

    /** For example "(8, 12, 576)". */
    @Override
    public String toString() {
        String inside = Arrays.toString(sizes);
        return "(" + inside.substring(1, inside.length() - 1) + ")";
    }
}
