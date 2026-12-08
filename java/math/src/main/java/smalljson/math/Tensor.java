package smalljson.math;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * An array of 32-bit numbers that remembers how it was made, so that a loss can send gradients back to it (Python:
 * math/tensor.py).
 *
 * <p>Training needs, for every weight, its gradient: how much the loss would change if that weight changed a little.
 * This class finds gradients the way PyTorch does ("automatic differentiation"), in a small way:
 *
 * <ol>
 *   <li>Every operation on tensors makes a new Tensor that keeps its inputs (its "parents") and a small function,
 *       {@link PassBack}. Given the new tensor's gradient, it returns a gradient for each parent: the chain rule,
 *       written out once for each operation.</li>
 *   <li>{@code loss.backward()} visits every tensor that led to the loss, from the loss back to the weights, and adds
 *       up the gradients that reach each one. A weight's gradient ends up in {@code weight.grad()}.</li>
 * </ol>
 *
 * The numbers sit in one flat array, row after row (the last index changes fastest), as in NumPy.
 */
public class Tensor {
    /** Given a tensor's gradient, one gradient (or null) per parent. It must not change the gradient it is given. */
    public interface PassBack {
        float[][] apply(float[] grad);
    }

    private static final Tensor[] NO_PARENTS = new Tensor[0];
    private static boolean gradientsOn = true;

    /** The numbers, row after row. Weights are changed in place by the optimizer; other tensors never change. */
    private final float[] data;
    private final Shape shape;
    /** The gradient after a backward pass (weights and inputs only), or null. */
    private float[] grad;
    /** Whether a gradient is wanted. Weights set it (Parameter, a subclass); operations pass it on. */
    protected boolean requiresGrad;
    private Tensor[] parents = NO_PARENTS;
    private PassBack passBack;

    public Tensor(float[] data, int... shape) {
        this(data, Shape.of(shape));
    }

    public Tensor(float[] data, Shape shape) {
        if (data.length != shape.count()) {
            throw new IllegalArgumentException("the shape " + shape + " does not hold " + data.length + " numbers");
        }
        this.data = data;
        this.shape = shape;
    }

    /** One number, shape (). */
    public static Tensor scalar(float value) {
        return new Tensor(new float[] {value});
    }

    public static Tensor zeros(int... shape) {
        return zeros(Shape.of(shape));
    }

    public static Tensor zeros(Shape shape) {
        return new Tensor(new float[shape.count()], shape);
    }

    // ----- gradients on and off

    /** Inside {@code try (var off = Tensor.noGrad()) {...}} operations keep no parents: faster, less memory. */
    public static final class NoGrad implements AutoCloseable {
        private final boolean before = gradientsOn;

        private NoGrad() {
            gradientsOn = false;
        }

        @Override
        public void close() {
            gradientsOn = before;
        }
    }

    public static NoGrad noGrad() {
        return new NoGrad();
    }

    /**
     * The tensor an operation returns. It remembers its parents and its pass-back function only when a gradient is
     * wanted: gradients are on, and at least one parent needs one. It is public so that new operations can be
     * written outside this package, as the model's operations (softmax, attention, ...) are.
     */
    public static Tensor result(float[] data, Shape shape, Tensor[] parents, PassBack passBack) {
        Tensor out = new Tensor(data, shape);
        if (gradientsOn) {
            for (Tensor parent : parents) {
                if (parent.requiresGrad) {
                    out.requiresGrad = true;
                    out.parents = parents;
                    out.passBack = passBack;
                    break;
                }
            }
        }
        return out;
    }

    // ----- looking at a tensor

    public Shape shape() {
        return shape;
    }

    /** The size along one axis; -1 is the last axis. */
    public int dim(int axis) {
        return shape.dim(axis);
    }

    public int ndim() {
        return shape.rank();
    }

    /**
     * The same numbers as a table of rows and columns, for matrix arithmetic. Nothing is copied: the matrix reads
     * this tensor's own array.
     */
    public Matrix asMatrix(int rows, int columns) {
        return new Matrix(data, rows, columns);
    }

    public int size() {
        return data.length;
    }

    /**
     * The numbers, row after row. This is the tensor's own array, not a copy: the operations read it, and the
     * optimizer changes a weight's numbers in it. Copying it for every reader would cost more than the model's math.
     * So the rule is: read it; only an optimizer writes to it.
     */
    public float[] data() {
        return data;
    }

    /** The gradient after a backward pass (weights and inputs only), or null when there is none. */
    public float[] grad() {
        return grad;
    }

    /** Forgets the gradient, so that the next backward pass starts from nothing. */
    public void clearGrad() {
        grad = null;
    }

    /** Sets the gradient by hand, as tests and tools do. It must have one number for each number of the tensor. */
    public void setGrad(float[] gradient) {
        if (gradient.length != data.length) {
            throw new IllegalArgumentException("the gradient has " + gradient.length + " numbers, but this tensor has "
                                               + data.length);
        }
        grad = gradient;
    }

    public boolean requiresGrad() {
        return requiresGrad;
    }

    /** The one number of a one-number tensor. */
    public float item() {
        if (data.length != 1) {
            throw new IllegalStateException("item() needs a tensor of one number");
        }
        return data[0];
    }

    /** The same numbers, as a tensor that remembers nothing: no gradient flows through it. */
    public Tensor detach() {
        return new Tensor(data, shape);
    }

    // ----- the backward pass

    /** backward() of a one-number tensor (a loss): its gradient is 1. */
    public void backward() {
        backward(null);
    }

    /**
     * Sends gradients from this tensor back to every tensor it came from. Each tensor that requires a gradient and
     * was not made by an operation (a weight) collects its gradient in .grad, added to any gradient already there.
     * The tensors in between pass their gradient on and keep none, as in PyTorch.
     *
     * <p>Why the order matters: if a weight is used twice, it must wait until both uses have passed their gradients
     * back; {@code waiting} adds them up. Going through {@link #inOrder()} backwards makes sure of that.
     */
    public void backward(float[] gradient) {
        if (!requiresGrad) {
            throw new IllegalStateException("backward() needs a tensor that leads back to weights; this one was made "
                                            + "without gradients (inside noGrad(), by detach(), or from plain numbers)");
        }
        float[] start;
        if (gradient == null) {
            if (data.length != 1) {
                throw new IllegalArgumentException("backward() needs a gradient unless the tensor is one number");
            }
            start = new float[] {1f};
        } else {
            if (gradient.length != data.length) {
                throw new IllegalArgumentException("the gradient has " + gradient.length + " numbers, but this tensor "
                                                   + "has " + data.length);
            }
            start = gradient.clone();
        }
        Map<Tensor, float[]> waiting = new IdentityHashMap<>();  // gradients that reached a tensor, not passed on yet
        waiting.put(this, start);
        List<Tensor> order = inOrder();
        for (int i = order.size() - 1; i >= 0; i--) {  // from the loss back toward the weights
            Tensor node = order.get(i);
            float[] nodeGrad = waiting.remove(node);
            if (nodeGrad == null) {
                continue;
            }
            if (node.passBack == null) {  // a weight or an input: keep its gradient, always in an array of its own
                node.grad = node.grad == null ? nodeGrad.clone() : plus(node.grad, nodeGrad);
                continue;
            }
            float[][] parentGrads = node.passBack.apply(nodeGrad);
            for (int p = 0; p < node.parents.length; p++) {
                Tensor parent = node.parents[p];
                if (parentGrads[p] != null && parent.requiresGrad) {
                    float[] before = waiting.get(parent);
                    waiting.put(parent, before == null ? parentGrads[p] : plus(before, parentGrads[p]));
                }
            }
        }
    }

    /** A new array: a + b, number by number. (Never in place: one gradient array can be handed to two parents.) */
    static float[] plus(float[] a, float[] b) {
        float[] sum = new float[a.length];
        Threads.parallelFor(sum.length, Threads.PIECE, (start, end) -> {
            for (int i = start; i < end; i++) {
                sum[i] = a[i] + b[i];
            }
        });
        return sum;
    }

    /**
     * Every tensor that led here and needs a gradient, each one after all the tensors it was made from (a
     * "topological order"). A loop, not recursion: a 30-layer model makes thousands of tensors.
     */
    List<Tensor> inOrder() {
        List<Tensor> order = new ArrayList<>();
        Set<Tensor> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        Deque<Object[]> stack = new ArrayDeque<>();  // (tensor, finished?)
        stack.push(new Object[] {this, Boolean.FALSE});
        while (!stack.isEmpty()) {
            Object[] top = stack.pop();
            Tensor node = (Tensor) top[0];
            if ((Boolean) top[1]) {  // its parents are in `order`: add it now
                order.add(node);
                continue;
            }
            if (!seen.add(node)) {
                continue;
            }
            stack.push(new Object[] {node, Boolean.TRUE});
            for (Tensor parent : node.parents) {
                if (parent.requiresGrad && !seen.contains(parent)) {
                    stack.push(new Object[] {parent, Boolean.FALSE});
                }
            }
        }
        return order;
    }

    // ----- arithmetic with broadcasting: a smaller array is used again along the axes it lacks (as in NumPy)

    public Tensor add(Tensor other) {
        Shape out = shape.broadcast(other.shape);
        float[] a = Broadcast.expand(data, shape, out);
        float[] b = Broadcast.expand(other.data, other.shape, out);
        float[] sum = new float[a.length];
        Threads.parallelFor(sum.length, Threads.PIECE, (start, end) -> {
            for (int i = start; i < end; i++) {
                sum[i] = a[i] + b[i];
            }
        });
        return result(sum, out, new Tensor[] {this, other},
            g -> new float[][] {Broadcast.reduce(g, out, shape), Broadcast.reduce(g, out, other.shape)});
    }

    public Tensor sub(Tensor other) {
        Shape out = shape.broadcast(other.shape);
        float[] a = Broadcast.expand(data, shape, out);
        float[] b = Broadcast.expand(other.data, other.shape, out);
        float[] difference = new float[a.length];
        Threads.parallelFor(difference.length, Threads.PIECE, (start, end) -> {
            for (int i = start; i < end; i++) {
                difference[i] = a[i] - b[i];
            }
        });
        return result(difference, out, new Tensor[] {this, other}, g -> {
            float[] negative = new float[g.length];
            Threads.parallelFor(g.length, Threads.PIECE, (start, end) -> {
                for (int i = start; i < end; i++) {
                    negative[i] = -g[i];
                }
            });
            return new float[][] {Broadcast.reduce(g, out, shape), Broadcast.reduce(negative, out, other.shape)};
        });
    }

    public Tensor mul(Tensor other) {
        Shape out = shape.broadcast(other.shape);
        float[] a = Broadcast.expand(data, shape, out);
        float[] b = Broadcast.expand(other.data, other.shape, out);
        float[] product = new float[a.length];
        Threads.parallelFor(product.length, Threads.PIECE, (start, end) -> {
            for (int i = start; i < end; i++) {
                product[i] = a[i] * b[i];
            }
        });
        return result(product, out, new Tensor[] {this, other}, g -> {
            float[] ga = new float[g.length];
            float[] gb = new float[g.length];
            Threads.parallelFor(g.length, Threads.PIECE, (start, end) -> {
                for (int i = start; i < end; i++) {
                    ga[i] = g[i] * b[i];
                    gb[i] = g[i] * a[i];
                }
            });
            return new float[][] {Broadcast.reduce(ga, out, shape), Broadcast.reduce(gb, out, other.shape)};
        });
    }

    public Tensor div(Tensor other) {
        Shape out = shape.broadcast(other.shape);
        float[] a = Broadcast.expand(data, shape, out);
        float[] b = Broadcast.expand(other.data, other.shape, out);
        float[] quotient = new float[a.length];
        for (int i = 0; i < quotient.length; i++) {
            quotient[i] = a[i] / b[i];
        }
        return result(quotient, out, new Tensor[] {this, other}, g -> {
            float[] ga = new float[g.length];
            float[] gb = new float[g.length];
            for (int i = 0; i < g.length; i++) {
                ga[i] = g[i] / b[i];
                gb[i] = -g[i] * a[i] / (b[i] * b[i]);  // NumPy order: ((-g) * a) / (b ** 2)
            }
            return new float[][] {Broadcast.reduce(ga, out, shape), Broadcast.reduce(gb, out, other.shape)};
        });
    }

    /** Times a plain number (Python: tensor * 0.01, which multiplies by a 32-bit number). */
    public Tensor mul(float number) {
        float[] product = new float[data.length];
        Threads.parallelFor(product.length, Threads.PIECE, (start, end) -> {
            for (int i = start; i < end; i++) {
                product[i] = data[i] * number;
            }
        });
        return result(product, shape, new Tensor[] {this}, g -> {
            float[] back = new float[g.length];
            Threads.parallelFor(g.length, Threads.PIECE, (start, end) -> {
                for (int i = start; i < end; i++) {
                    back[i] = g[i] * number;
                }
            });
            return new float[][] {back};
        });
    }

    /** Divided by a plain number (Python: tensor / float(count)). */
    public Tensor div(float number) {
        float[] quotient = new float[data.length];
        for (int i = 0; i < quotient.length; i++) {
            quotient[i] = data[i] / number;
        }
        return result(quotient, shape, new Tensor[] {this}, g -> {
            float[] back = new float[g.length];
            for (int i = 0; i < g.length; i++) {
                back[i] = g[i] / number;
            }
            return new float[][] {back};
        });
    }

    // ----- shape

    /** The same numbers in another shape that holds as many. */
    public Tensor reshape(Shape newShape) {
        return reshape(newShape.sizesForReading());
    }

    /** The same numbers in another shape; one size may be -1 ("whatever is left"). */
    public Tensor reshape(int... newShape) {
        int[] sizes = newShape.clone();
        int unknown = -1;
        long known = 1;
        for (int i = 0; i < sizes.length; i++) {
            if (sizes[i] == -1) {
                unknown = i;
            } else {
                known *= sizes[i];
            }
        }
        if (unknown >= 0) {
            sizes[unknown] = known == 0 ? 0 : (int) (data.length / known);
        }
        Shape reshaped = Shape.of(sizes);
        if (reshaped.count() != data.length) {
            throw new IllegalArgumentException("cannot reshape " + shape + " into " + Arrays.toString(newShape));
        }
        return result(data, reshaped, new Tensor[] {this}, g -> new float[][] {g});
    }

    /** Swaps two axes, for example (batch, length, heads, 64) to (batch, heads, length, 64). */
    public Tensor transpose(int first, int second) {
        int rank = shape.rank();
        int a = first < 0 ? rank + first : first;  // -1 is the last axis, as in Shape
        int b = second < 0 ? rank + second : second;
        if (a < 0 || a >= rank || b < 0 || b >= rank) {
            throw new IndexOutOfBoundsException("no axes " + first + " and " + second + " in the shape " + shape);
        }
        int[] order = new int[rank];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        order[a] = b;
        order[b] = a;
        Shape out = shape.with(a, shape.dim(b)).with(b, shape.dim(a));
        return result(Broadcast.permute(data, shape, order), out, new Tensor[] {this},
            g -> new float[][] {Broadcast.permute(g, out, order)});
    }

    /**
     * The rows given by number (along the first axis): x[rows] in NumPy. A row picked twice gets both gradients.
     */
    public Tensor rows(int[] index) {
        int width = shape.rank() == 0 ? 1 : data.length / Math.max(1, shape.dim(0));
        Shape out = shape.with(0, index.length);
        float[] picked = new float[index.length * width];
        for (int r = 0; r < index.length; r++) {
            System.arraycopy(data, index[r] * width, picked, r * width, width);
        }
        return result(picked, out, new Tensor[] {this}, g -> {
            float[] full = new float[data.length];
            for (int r = 0; r < index.length; r++) {
                int base = index[r] * width;
                for (int c = 0; c < width; c++) {
                    full[base + c] += g[r * width + c];
                }
            }
            return new float[][] {full};
        });
    }

    // ----- adding up

    /** The sum of every number, as one number. */
    public Tensor sum() {
        double total = 0;
        for (float value : data) {
            total += value;
        }
        return result(new float[] {(float) total}, Shape.of(), new Tensor[] {this}, g -> {
            float[] back = new float[data.length];
            Arrays.fill(back, g[0]);
            return new float[][] {back};
        });
    }

    /** The sums along one axis (-1 is the last); keepDims keeps that axis with size 1. */
    public Tensor sum(int axis, boolean keepDims) {
        int a = axis < 0 ? shape.rank() + axis : axis;
        int outer = 1;
        int inner = 1;
        for (int i = 0; i < a; i++) {
            outer *= shape.dim(i);
        }
        for (int i = a + 1; i < shape.rank(); i++) {
            inner *= shape.dim(i);
        }
        int along = shape.dim(a);
        float[] sums = new float[outer * inner];
        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                double total = 0;
                for (int k = 0; k < along; k++) {
                    total += data[(o * along + k) * inner + i];
                }
                sums[o * inner + i] = (float) total;
            }
        }
        Shape out = keepDims ? shape.with(a, 1) : shape.without(a);
        final int outerCount = outer;
        final int innerCount = inner;
        return result(sums, out, new Tensor[] {this}, g -> {
            float[] back = new float[data.length];
            for (int o = 0; o < outerCount; o++) {
                for (int k = 0; k < along; k++) {
                    System.arraycopy(g, o * innerCount, back, (o * along + k) * innerCount, innerCount);
                }
            }
            return new float[][] {back};
        });
    }

    /** The mean of every number (Python: sum() / float(size)). */
    public Tensor mean() {
        return sum().div((float) data.length);
    }

    /** The means along one axis (Python: sum(axis) / float(size of that axis)). */
    public Tensor mean(int axis, boolean keepDims) {
        return sum(axis, keepDims).div((float) dim(axis));
    }

    // ----- the biggest number

    /**
     * For each row (along the last axis), the place of the biggest number: the first one on a tie; a NaN wins, as in
     * NumPy's argmax.
     */
    public int[] argmax() {
        int width = dim(-1);
        int rows = size() / width;
        int[] best = new int[rows];
        for (int r = 0; r < rows; r++) {
            int at = 0;
            for (int c = 1; c < width && !Float.isNaN(data[r * width + at]); c++) {
                float value = data[r * width + c];
                if (value > data[r * width + at] || Float.isNaN(value)) {
                    at = c;
                }
            }
            best[r] = at;
        }
        return best;
    }

    @Override
    public String toString() {
        return "Tensor" + shape;
    }
}
