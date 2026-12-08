package smalljson.math;

import java.util.Arrays;

/**
 * NumPy's "broadcasting", and moving axes around.
 *
 * <p>In x + b with x of shape (8, 576) and b of shape (576,), b is used for all 8 rows: shapes are lined up from the
 * right, and an axis of size 1 (or a missing axis on the left) is repeated to fit the other side. The gradient goes
 * the other way: b's gradient is the sum of the gradients of those 8 rows ({@link #reduce}).
 */
final class Broadcast {
    private Broadcast() {
    }

    /** The shape of a result of two broadcast shapes. */
    static int[] shape(int[] a, int[] b) {
        int[] out = new int[Math.max(a.length, b.length)];
        for (int i = 1; i <= out.length; i++) {
            int x = i <= a.length ? a[a.length - i] : 1;
            int y = i <= b.length ? b[b.length - i] : 1;
            if (x != y && x != 1 && y != 1) {
                throw new IllegalArgumentException("the shapes " + Arrays.toString(a) + " and " + Arrays.toString(b)
                                                   + " do not fit together");
            }
            out[out.length - i] = x == 1 ? y : x;
        }
        return out;
    }

    /** The steps (in numbers) to move one place along each axis of `out`, for an array of `shape` broadcast to it. */
    private static int[] steps(int[] shape, int[] out) {
        int[] steps = new int[out.length];
        int step = 1;
        for (int i = 1; i <= shape.length; i++) {
            int axis = out.length - i;
            steps[axis] = shape[shape.length - i] == 1 ? 0 : step;  // a repeated axis does not move
            step *= shape[shape.length - i];
        }
        return steps;
    }

    /** The numbers of an array of `shape`, repeated to fill `out`. The array itself when nothing is repeated. */
    static float[] expand(float[] data, Shape from, Shape to) {
        if (from.equals(to)) {
            return data;
        }
        int[] shape = from.sizesForReading();
        int[] out = to.sizesForReading();
        float[] full = new float[to.count()];
        if (data.length == 1) {
            Arrays.fill(full, data[0]);
            return full;
        }
        int[] steps = steps(shape, out);
        int[] place = new int[out.length];
        int at = 0;
        for (int i = 0; i < full.length; i++) {
            full[i] = data[at];
            for (int axis = out.length - 1; axis >= 0; axis--) {  // the next place, like an odometer
                place[axis]++;
                at += steps[axis];
                if (place[axis] < out[axis]) {
                    break;
                }
                at -= steps[axis] * place[axis];
                place[axis] = 0;
            }
        }
        return full;
    }

    /** The gradient of a broadcast array: the gradient of the result, added up over every repeat of each number. */
    static float[] reduce(float[] grad, Shape result, Shape wanted) {
        if (wanted.equals(result)) {
            return grad;
        }
        int[] out = result.sizesForReading();
        int[] shape = wanted.sizesForReading();
        double[] sums = new double[wanted.count()];
        if (sums.length == 1) {
            for (float value : grad) {
                sums[0] += value;
            }
        } else {
            int[] steps = steps(shape, out);
            int[] place = new int[out.length];
            int to = 0;
            for (float value : grad) {
                sums[to] += value;
                for (int axis = out.length - 1; axis >= 0; axis--) {
                    place[axis]++;
                    to += steps[axis];
                    if (place[axis] < out[axis]) {
                        break;
                    }
                    to -= steps[axis] * place[axis];
                    place[axis] = 0;
                }
            }
        }
        float[] reduced = new float[sums.length];
        for (int i = 0; i < sums.length; i++) {
            reduced[i] = (float) sums[i];
        }
        return reduced;
    }

    /** The numbers with their axes reordered: axis i of the result is axis order[i] of the input. */
    static float[] permute(float[] data, Shape of, int[] order) {
        int[] shape = of.sizesForReading();
        int[] inSteps = new int[shape.length];
        for (int i = shape.length - 1, step = 1; i >= 0; i--) {
            inSteps[i] = step;
            step *= shape[i];
        }
        int[] out = new int[shape.length];
        int[] steps = new int[shape.length];
        for (int i = 0; i < shape.length; i++) {
            out[i] = shape[order[i]];
            steps[i] = inSteps[order[i]];
        }
        float[] moved = new float[data.length];
        if (moved.length == 0) {
            return moved;
        }
        int last = out.length - 1;
        int run = last >= 0 ? out[last] : 1;  // the last axis in one loop
        int step = last >= 0 ? steps[last] : 0;
        // Each thread takes whole runs of the last axis; it first works out where its first run starts.
        Threads.parallelFor(moved.length / run, Math.max(1, Threads.PIECE / run), (first, end) -> {
            int[] place = new int[out.length];
            int from = 0;
            for (int axis = last - 1, rest = first; axis >= 0; axis--) {
                place[axis] = rest % out[axis];
                rest /= out[axis];
                from += place[axis] * steps[axis];
            }
            for (int runNumber = first; runNumber < end; runNumber++) {
                int i = runNumber * run;
                for (int r = 0; r < run; r++) {
                    moved[i + r] = data[from + r * step];
                }
                for (int axis = last - 1; axis >= 0; axis--) {
                    place[axis]++;
                    from += steps[axis];
                    if (place[axis] < out[axis]) {
                        break;
                    }
                    from -= steps[axis] * place[axis];
                    place[axis] = 0;
                }
            }
        });
        return moved;
    }
}
