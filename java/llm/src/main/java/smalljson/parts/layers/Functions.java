package smalljson.parts.layers;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import smalljson.math.Matrix;
import smalljson.math.Shape;
import smalljson.math.Tensor;
import smalljson.math.Threads;
import smalljson.parts.values.Angles;
import smalljson.parts.values.AttentionMask;

/**
 * The operations a language model needs, each with its forward step and its backward step (Python:
 * parts/layers/functions.py). Each takes tensors, works out its result, and returns a Tensor with a pass-back function:
 * given the gradient of the result, it returns the gradients of the inputs. The formulas come from the chain rule.
 *
 * <pre>
 *   linear, embedding          the weight tables
 *   rmsNorm, silu, softmax     the small functions between them
 *   rotary, attention          positions and attention
 *   crossEntropy               the loss
 *   topk, indexAdd, cat        picking and joining, for the mixture of experts and the key/value cache
 * </pre>
 */
public final class Functions {
    private Functions() {
    }

    /** The numbers of one row of a table: how many numbers there are per row (the last axis). */
    private static int last(Tensor x) {
        return x.shape().last();
    }

    /** The fewest rows a thread gets, so that each gets at least Threads.PIECE numbers. */
    private static int rowsPerPiece(int width) {
        return Math.max(1, Threads.PIECE / Math.max(1, width));
    }

    /**
     * y = x . weight^T: each output is a weighted sum of the inputs. weight has one row per output (outputs,
     * inputs), as in PyTorch and in the weight files. Gradients: x gets grad . weight; weight gets grad^T . x, added
     * up over every token. The tokens of every row are first stacked into one table (all tokens, inputs), so there is
     * one big multiplication instead of one per row.
     */
    public static Tensor linear(Tensor x, Tensor weight) {
        int inputs = last(x);
        int tokens = x.data().length / inputs;
        int outputs = weight.dim(0);
        Matrix w = weight.asMatrix(outputs, inputs);
        Matrix all = x.asMatrix(tokens, inputs);  // every token of every row, one under the other
        // y^T = weight . x^T, then turned back: the big weight table is read as it is, never copied
        Matrix y = w.times(all.transpose()).transpose();
        return Tensor.result(y.data(), x.shape().with(-1, outputs), new Tensor[] {x, weight}, g -> {
            Matrix grad = new Matrix(g, tokens, outputs);
            return new float[][] {
                x.requiresGrad() ? grad.times(w).data() : null,
                weight.requiresGrad() ? grad.transpose().times(all).data() : null};
        });
    }

    /**
     * The rows of {@code table} for the token numbers {@code ids} (shape {@code idsShape}). Gradient: each picked row
     * gets the gradient of its place; a token that appears twice gets both.
     */
    public static Tensor embedding(int[] ids, Shape idsShape, Tensor table) {
        float[] rows0 = table.data();
        int width = table.dim(1);
        float[] rows = new float[ids.length * width];
        for (int t = 0; t < ids.length; t++) {
            System.arraycopy(rows0, ids[t] * width, rows, t * width, width);
        }
        return Tensor.result(rows, idsShape.then(width), new Tensor[] {table}, g -> {
            float[] grad = new float[rows0.length];
            // Each thread takes some columns, for every token in order: a token that appears twice adds up the same way
            Threads.parallelFor(width, 8, (first, last) -> {
                for (int t = 0; t < ids.length; t++) {
                    int base = ids[t] * width;
                    for (int c = first; c < last; c++) {
                        grad[base + c] += g[t * width + c];
                    }
                }
            });
            return new float[][] {grad};
        });
    }

    /**
     * Each token's numbers divided by their root mean square, then multiplied by learned weights:
     * y = weight * x / rms, with rms = sqrt(mean(x * x) + eps). Gradients, with xn = x / rms and gw = grad * weight:
     * x gets (gw - xn * mean(gw * xn)) / rms; weight gets grad * xn, added up over every token.
     */
    public static Tensor rmsNorm(Tensor x, Tensor weight, float eps) {
        float[] xs = x.data();
        float[] ws = weight.data();
        int width = last(x);
        int tokens = xs.length / width;
        float[] inverse = new float[tokens];
        float[] normed = new float[xs.length];
        float[] out = new float[xs.length];
        Threads.parallelFor(tokens, rowsPerPiece(width), (first, last) -> {  // each token on its own
            for (int t = first; t < last; t++) {
                double squares = 0;
                for (int c = 0; c < width; c++) {
                    float value = xs[t * width + c];
                    squares += value * value;
                }
                inverse[t] = 1.0f / (float) Math.sqrt((float) (squares / width) + eps);
                for (int c = 0; c < width; c++) {
                    normed[t * width + c] = xs[t * width + c] * inverse[t];
                    out[t * width + c] = ws[c] * normed[t * width + c];
                }
            }
        });
        return Tensor.result(out, x.shape(), new Tensor[] {x, weight}, g -> {
            float[] gx = new float[g.length];
            Threads.parallelFor(tokens, rowsPerPiece(width), (first, last) -> {
                for (int t = first; t < last; t++) {
                    double dot = 0;
                    for (int c = 0; c < width; c++) {
                        dot += g[t * width + c] * ws[c] * normed[t * width + c];
                    }
                    float mean = (float) (dot / width);
                    for (int c = 0; c < width; c++) {
                        float gw = g[t * width + c] * ws[c];
                        gx[t * width + c] = inverse[t] * (gw - normed[t * width + c] * mean);
                    }
                }
            });
            float[] gw = new float[width];
            Threads.parallelFor(width, 8, (first, last) -> {  // each column added up over the tokens in order
                for (int c = first; c < last; c++) {
                    double sum = 0;
                    for (int t = 0; t < tokens; t++) {
                        sum += g[t * width + c] * normed[t * width + c];
                    }
                    gw[c] = (float) sum;
                }
            });
            return new float[][] {gx, gw};
        });
    }

    /**
     * SiLU: x * sigmoid(x). It keeps big positive numbers about the same and pulls negative ones toward 0.
     * Gradient: sigmoid(x) * (1 + x * (1 - sigmoid(x))).
     */
    public static Tensor silu(Tensor x) {
        float[] xs = x.data();
        float[] sig = new float[xs.length];
        float[] out = new float[xs.length];
        Threads.parallelFor(sig.length, Threads.PIECE, (first, last) -> {
            for (int i = first; i < last; i++) {  // equals 1 / (1 + e^-x), and never overflows for a big x
                sig[i] = 0.5f * (1.0f + (float) Math.tanh(0.5f * xs[i]));
                out[i] = xs[i] * sig[i];
            }
        });
        return Tensor.result(out, x.shape(), new Tensor[] {x}, g -> {
            float[] back = new float[g.length];
            Threads.parallelFor(g.length, Threads.PIECE, (first, last) -> {
                for (int i = first; i < last; i++) {
                    back[i] = g[i] * sig[i] * (1.0f + xs[i] * (1.0f - sig[i]));
                }
            });
            return new float[][] {back};
        });
    }

    /**
     * Turns scores into shares that are positive and add up to 1, along the last axis. With p the shares, the
     * gradient of the scores is p * (grad - sum(grad * p)).
     */
    public static Tensor softmax(Tensor x) {
        float[] xs = x.data();
        int width = last(x);
        int rows = xs.length / width;
        float[] p = new float[xs.length];
        Threads.parallelFor(rows, rowsPerPiece(width), (first, last) -> {
            for (int r = first; r < last; r++) {
                softmaxRow(xs, r * width, width, p);
            }
        });
        return Tensor.result(p, x.shape(), new Tensor[] {x}, g -> {
            float[] back = new float[g.length];
            Threads.parallelFor(rows, rowsPerPiece(width), (first, last) -> {
                for (int r = first; r < last; r++) {
                    double dot = 0;
                    for (int c = r * width; c < (r + 1) * width; c++) {
                        dot += g[c] * p[c];
                    }
                    for (int c = r * width; c < (r + 1) * width; c++) {
                        back[c] = p[c] * (g[c] - (float) dot);
                    }
                }
            });
            return new float[][] {back};
        });
    }

    /** The shares of one row (subtracting the biggest score first avoids overflow). */
    private static void softmaxRow(float[] scores, int start, int width, float[] p) {
        float biggest = Float.NEGATIVE_INFINITY;
        for (int c = start; c < start + width; c++) {
            biggest = Math.max(biggest, scores[c]);
        }
        double total = 0;
        for (int c = start; c < start + width; c++) {
            p[c] = (float) Math.exp(scores[c] - biggest);
            total += p[c];
        }
        float sum = (float) total;
        for (int c = start; c < start + width; c++) {
            p[c] /= sum;
        }
    }

    /**
     * Turns each pair of numbers by its angle. As in Llama, number i is paired with number i + half (not with its
     * neighbour): x * cos + swapped(x) * sin, where swapped turns (first half, second half) into (-second half, first
     * half). A turn is a linear map, so the gradient is the turn backwards: grad * cos + unswapped(grad * sin), with
     * unswapped (a, b) giving (b, -a).
     *
     * <p>x: (batch, heads, length, numbers per head); the angles: (batch, length, numbers per head), the same for
     * every head.
     */
    public static Tensor rotary(Tensor x, Angles angles) {
        float[] xs = x.data();
        int batch = x.dim(0);
        int heads = x.dim(1);
        int length = x.dim(2);
        int d = x.dim(3);
        int half = d / 2;
        if (angles.rows() != batch || angles.length() != length || angles.headDim() != d) {
            throw new IllegalArgumentException(angles + " do not fit a tensor of shape " + x.shape());
        }
        float[] cos = angles.cos();
        float[] sin = angles.sin();
        float[] out = new float[xs.length];
        Threads.parallelFor(batch * heads, 1, (first, last) -> {  // each (row, head) pair on its own
            for (int pair = first; pair < last; pair++) {
                int b = pair / heads;
                for (int t = 0; t < length; t++) {
                    int at = (pair * length + t) * d;
                    int angle = (b * length + t) * d;
                    for (int j = 0; j < d; j++) {
                        float swapped = j < half ? -xs[at + j + half] : xs[at + j - half];
                        out[at + j] = xs[at + j] * cos[angle + j] + swapped * sin[angle + j];
                    }
                }
            }
        });
        return Tensor.result(out, x.shape(), new Tensor[] {x}, g -> {
            float[] back = new float[g.length];
            Threads.parallelFor(batch * heads, 1, (first, last) -> {
                for (int pair = first; pair < last; pair++) {
                    int b = pair / heads;
                    for (int t = 0; t < length; t++) {
                        int at = (pair * length + t) * d;
                        int angle = (b * length + t) * d;
                        for (int j = 0; j < d; j++) {
                            float unswapped = j < half ? g[at + j + half] * sin[angle + j + half]
                                                       : -(g[at + j - half] * sin[angle + j - half]);
                            back[at + j] = g[at + j] * cos[angle + j] + unswapped;
                        }
                    }
                }
            });
            return new float[][] {back};
        });
    }

    /**
     * Attention, with key/value heads shared by several query heads.
     *
     * <p>q: (batch, heads, new tokens, d); k and v: (batch, key/value heads, all tokens, d). Each key/value head serves
     * {@code group} query heads in a row. So the queries are put in groups, one per key/value head, and each group meets
     * its keys in one multiplication: the keys and values are never copied for every query head. {@code new} is smaller
     * than {@code total} when writing an answer with the key/value cache.
     *
     * <p>mask: where a token may look: {@code CausalMask} (itself and every token before it) or {@code PaddedMask}
     * (its own flags for each row of the batch).
     *
     * <pre>
     *   scores = q . k^T / sqrt(d)    how well each query matches each key
     *   p      = softmax(scores)      masked places get 0
     *   out    = p . v                a mix of the values
     * </pre>
     * The gradients go back up those three lines (g is the gradient of out): v gets p^T . g; p gets g . v^T; the scores
     * get p * (grad of p - sum(grad of p * p)); q gets grad of scores . k / sqrt(d); k gets (grad of scores)^T . q /
     * sqrt(d).
     */
    public static Tensor attention(Tensor q, Tensor k, Tensor v, AttentionMask mask) {
        float[] qs = q.data();
        float[] ks = k.data();
        float[] vs = v.data();
        int batch = q.dim(0);
        int heads = q.dim(1);
        int fresh = q.dim(2);
        int d = q.dim(3);
        int kvHeads = k.dim(1);
        int total = k.dim(2);
        if (kvHeads <= 0 || heads % kvHeads != 0 || !k.shape().equals(v.shape()) || k.dim(0) != batch || k.dim(3) != d) {
            throw new IllegalArgumentException("attention needs keys and values of one shape, for the same batch and "
                + "head size as the queries, and query heads that are a multiple of the key/value heads: q "
                + q.shape() + ", k " + k.shape() + ", v " + v.shape());
        }
        int group = heads / kvHeads;
        int rows = group * fresh;  // the queries of one group: the first head's tokens, then the second's, ...
        boolean[][] allowed = mask.rows(batch, fresh, total);  // checked; one for all rows, or one per row
        float scale = (float) (1.0 / Math.sqrt(d));
        float[] out = new float[qs.length];
        float[][] shares = new float[batch * kvHeads][];
        Threads.parallelFor(batch * kvHeads, 1, (start, end) -> {
            for (int pair = start; pair < end; pair++) {
                int b = pair / kvHeads;
                Matrix queries = Matrix.copyOf(qs, pair * rows * d, rows, d);
                Matrix keys = Matrix.copyOf(ks, pair * total * d, total, d);
                Matrix values = Matrix.copyOf(vs, pair * total * d, total, d);
                float[] p = queries.timesHere(keys.transpose()).data();  // the scores, then (below) the shares
                boolean[] rowMask = allowed[allowed.length == 1 ? 0 : b];
                for (int r = 0; r < rows; r++) {
                    int t = r % fresh;
                    for (int s = 0; s < total; s++) {
                        p[r * total + s] = rowMask[t * total + s] ? p[r * total + s] * scale : Float.NEGATIVE_INFINITY;
                    }
                    softmaxRow(p, r * total, total, p);
                }
                shares[pair] = p;
                new Matrix(p, rows, total).timesHere(values).copyInto(out, pair * rows * d);
            }
        });
        return Tensor.result(out, q.shape(), new Tensor[] {q, k, v}, g -> {
            float[] gq = new float[qs.length];
            float[] gk = new float[ks.length];
            float[] gv = new float[vs.length];
            Threads.parallelFor(batch * kvHeads, 1, (start, end) -> {
                for (int pair = start; pair < end; pair++) {
                    float[] p = shares[pair];
                    Matrix gOut = Matrix.copyOf(g, pair * rows * d, rows, d);
                    Matrix queries = Matrix.copyOf(qs, pair * rows * d, rows, d);
                    Matrix keys = Matrix.copyOf(ks, pair * total * d, total, d);
                    Matrix values = Matrix.copyOf(vs, pair * total * d, total, d);
                    float[] gp = gOut.timesHere(values.transpose()).data();
                    float[] gScores = new float[gp.length];
                    for (int r = 0; r < rows; r++) {
                        double dot = 0;
                        for (int s = r * total; s < (r + 1) * total; s++) {
                            dot += gp[s] * p[s];
                        }
                        for (int s = r * total; s < (r + 1) * total; s++) {
                            gScores[s] = p[s] * (gp[s] - (float) dot);
                        }
                    }
                    Matrix scoreGrad = new Matrix(gScores, rows, total);
                    float[] gQueries = scoreGrad.timesHere(keys).data();
                    float[] gKeys = scoreGrad.transpose().timesHere(queries).data();
                    float[] gValues = new Matrix(p, rows, total).transpose().timesHere(gOut).data();
                    for (int i = 0; i < gQueries.length; i++) {
                        gq[pair * rows * d + i] = gQueries[i] * scale;
                    }
                    for (int i = 0; i < gKeys.length; i++) {
                        gk[pair * total * d + i] = gKeys[i] * scale;
                        gv[pair * total * d + i] = gValues[i];
                    }
                }
            });
            return new float[][] {gq, gk, gv};
        });
    }

    /**
     * The mean, over the rows, of minus the log of the probability given to the right token. logits: (rows,
     * vocabulary); targets: one token number per row. Gradient of the logits: (softmax of the row, minus 1 at the right
     * token) / rows. A target below 0 is refused: leave out the rows that are not scored first.
     */
    public static Tensor crossEntropy(Tensor logits, int[] targets) {
        float[] scores = logits.data();
        int width = logits.dim(1);
        int rows = targets.length;
        for (int target : targets) {
            if (target < 0) {
                throw new IllegalArgumentException("a target below 0 is not a token number: leave out the rows that "
                                                   + "are not scored first");
            }
        }
        float[] logP = new float[scores.length];
        Threads.parallelFor(rows, 1, (first, last) -> {  // each row on its own
            for (int r = first; r < last; r++) {
                float biggest = Float.NEGATIVE_INFINITY;
                for (int c = r * width; c < (r + 1) * width; c++) {
                    biggest = Math.max(biggest, scores[c]);
                }
                double sum = 0;
                for (int c = r * width; c < (r + 1) * width; c++) {
                    sum += (float) Math.exp(scores[c] - biggest);
                }
                float logSum = (float) Math.log((float) sum);
                for (int c = r * width; c < (r + 1) * width; c++) {
                    logP[c] = (scores[c] - biggest) - logSum;
                }
            }
        });
        double total = 0;  // the rows' log probabilities, added in order
        for (int r = 0; r < rows; r++) {
            total += logP[r * width + targets[r]];
        }
        float loss = (float) (-total / rows);
        return Tensor.result(new float[] {loss}, Shape.of(), new Tensor[] {logits}, g -> {
            float share = g[0] / rows;
            float[] grad = new float[logP.length];
            Threads.parallelFor(rows, 1, (first, last) -> {
                for (int r = first; r < last; r++) {
                    for (int c = r * width; c < (r + 1) * width; c++) {
                        grad[c] = (float) Math.exp(logP[c]);
                    }
                    grad[r * width + targets[r]] -= 1.0f;
                    for (int c = r * width; c < (r + 1) * width; c++) {
                        grad[c] *= share;
                    }
                }
            });
            return new float[][] {grad};
        });
    }

    /** The k biggest numbers of each row and where they were (a TopK holds both). */
    public static final class TopK {
        private final Tensor values;
        private final int[][] where;

        TopK(Tensor values, int[][] where) {
            this.values = values;
            this.where = where;
        }

        /** The k biggest numbers of each row, biggest first; they carry the gradient. */
        public Tensor values() {
            return values;
        }

        /** The place, in its row, of the row's j-th biggest number (j from 0). */
        public int where(int row, int j) {
            return where[row][j];
        }

        public int rows() {
            return where.length;
        }
    }

    /**
     * The k biggest numbers along the last axis, biggest first (on a tie, the earlier place first, as NumPy's stable
     * sort gives), and where they were. Only the numbers carry a gradient; it goes back to the places they came from.
     */
    public static TopK topk(Tensor x, int k) {
        float[] xs = x.data();
        int width = last(x);
        int rows = xs.length / width;
        int[][] where = new int[rows][];
        float[] values = new float[rows * k];
        for (int r = 0; r < rows; r++) {
            final int row = r;
            Integer[] order = new Integer[width];
            for (int c = 0; c < width; c++) {
                order[c] = c;
            }
            Arrays.sort(order, (a, b) -> {  // bigger first; < and > see -0.0 and 0.0 as equal, as NumPy does
                float va = xs[row * width + a];
                float vb = xs[row * width + b];
                return va > vb ? -1 : va < vb ? 1 : Integer.compare(a, b);
            });
            where[r] = new int[k];
            for (int j = 0; j < k; j++) {
                where[r][j] = order[j];
                values[r * k + j] = xs[r * width + order[j]];
            }
        }
        Tensor top = Tensor.result(values, x.shape().with(-1, k), new Tensor[] {x}, g -> {
            float[] full = new float[xs.length];
            for (int r = 0; r < rows; r++) {
                for (int j = 0; j < k; j++) {
                    full[r * width + where[r][j]] = g[r * k + j];
                }
            }
            return new float[][] {full};
        });
        return new TopK(top, where);
    }

    /**
     * A copy of {@code base} with {@code values} added to the given rows (a row given twice gets both). Gradients:
     * base gets the gradient as it is; values get the gradient of their rows.
     */
    public static Tensor indexAdd(Tensor base, int[] rows, Tensor values) {
        float[] bases = base.data();
        int width = bases.length / Math.max(1, base.dim(0));
        float[] out = bases.clone();
        for (int r = 0; r < rows.length; r++) {
            for (int c = 0; c < width; c++) {
                out[rows[r] * width + c] += values.data()[r * width + c];
            }
        }
        return Tensor.result(out, base.shape(), new Tensor[] {base, values}, g -> {
            float[] picked = new float[rows.length * width];
            for (int r = 0; r < rows.length; r++) {
                System.arraycopy(g, rows[r] * width, picked, r * width, width);
            }
            return new float[][] {g, picked};
        });
    }

    /** Joins tensors along an axis. The gradient is cut back into the same pieces. */
    public static Tensor cat(List<Tensor> tensors, int axis) {
        Shape shape = tensors.get(0).shape();
        int a = shape.axis(axis);
        int outer = 1;
        int inner = 1;
        for (int i = 0; i < a; i++) {
            outer *= shape.dim(i);
        }
        for (int i = a + 1; i < shape.rank(); i++) {
            inner *= shape.dim(i);
        }
        int along = 0;
        List<Integer> sizes = new ArrayList<>();
        for (Tensor t : tensors) {
            sizes.add(t.dim(a));
            along += t.dim(a);
        }
        float[] out = new float[outer * along * inner];
        for (int o = 0; o < outer; o++) {
            int at = 0;
            for (Tensor t : tensors) {
                int size = t.dim(a);
                System.arraycopy(t.data(), o * size * inner, out, (o * along + at) * inner, size * inner);
                at += size;
            }
        }
        final int outerCount = outer;
        final int innerCount = inner;
        final int alongCount = along;
        return Tensor.result(out, shape.with(a, along), tensors.toArray(new Tensor[0]), g -> {
            float[][] pieces = new float[tensors.size()][];
            int at = 0;
            for (int p = 0; p < pieces.length; p++) {
                int size = sizes.get(p);
                pieces[p] = new float[outerCount * size * innerCount];
                for (int o = 0; o < outerCount; o++) {
                    System.arraycopy(g, (o * alongCount + at) * innerCount, pieces[p], o * size * innerCount,
                                     size * innerCount);
                }
                at += size;
            }
            return pieces;
        });
    }

    /**
     * A dynamic short convolution ("Dynamic Short Convolutions Improve Transformers", Sieberling, Runwal, Panda,
     * Kim, NeurIPS 2026), as functions.py's dyn_conv. Each number of a token is mixed with the same number of the
     * taps - 1 tokens before it, with weights the token makes for itself:
     *
     * <pre>
     * y[t] = x[t] + sum over k = 0 .. taps-1 of (made[t, k] + still[k]) * x[t - k]      (one weight per number)
     * made[t] = z[t] . mix, read as taps rows of width weights
     * </pre>
     *
     * x: (rows, length, width). z: (rows, length, rank). mix: (rank, taps * width). still: (taps, width). reach:
     * rows * length whole numbers, how many earlier tokens each token may reach back to (its position).
     * earlier: rows * held * width numbers kept from earlier writing steps (no gradient), or null with held 0.
     */
    public static Tensor dynConv(Tensor x, Tensor z, Tensor mix, Tensor still, int[] reach, float[] earlier,
                                 int held) {
        int rows = x.dim(0);
        int length = x.dim(1);
        int width = x.dim(2);
        int rank = z.dim(2);
        int taps = still.dim(0);
        int tokens = rows * length;
        if (reach.length != tokens || (earlier == null ? held != 0 : earlier.length != rows * held * width)) {
            throw new IllegalArgumentException("dynConv: reach or the kept tokens do not fit x");
        }
        float[] xs = x.data();
        float[] zs = z.data();
        float[] ms = mix.data();
        float[] ss = still.data();
        float[] made = new float[tokens * taps * width];  // each token's own mixing weights, still ones added
        float[] out = new float[tokens * width];
        Threads.parallelFor(tokens, 1, (first, last) -> {
            for (int token = first; token < last; token++) {
                int row = token / length;
                int t = token % length;
                int base = token * taps * width;
                for (int k = 0; k < taps * width; k++) {
                    made[base + k] = ss[k];
                }
                for (int j = 0; j < rank; j++) {
                    float zj = zs[token * rank + j];
                    int from = j * taps * width;
                    for (int k = 0; k < taps * width; k++) {
                        made[base + k] += zj * ms[from + k];
                    }
                }
                for (int d = 0; d < width; d++) {
                    out[token * width + d] = xs[token * width + d];
                }
                for (int k = 0; k < taps && k <= reach[token]; k++) {
                    int source = sourceAt(row, t - k, length, width, held);
                    float[] values = t - k >= 0 ? xs : earlier;
                    if (source < 0) {
                        continue;
                    }
                    for (int d = 0; d < width; d++) {
                        out[token * width + d] += made[base + k * width + d] * values[source + d];
                    }
                }
            }
        });
        return Tensor.result(out, x.shape(), new Tensor[] {x, z, mix, still}, g -> {
            // the gradient of each token's mixing weights: grad * the number it mixed in (0 where it may not reach)
            float[] dMade = new float[made.length];
            float[] dz = new float[zs.length];
            float[] dx = new float[xs.length];
            Threads.parallelFor(tokens, 1, (first, last) -> {
                for (int token = first; token < last; token++) {
                    int row = token / length;
                    int t = token % length;
                    int base = token * taps * width;
                    for (int k = 0; k < taps && k <= reach[token]; k++) {
                        int source = sourceAt(row, t - k, length, width, held);
                        float[] values = t - k >= 0 ? xs : earlier;
                        if (source < 0) {
                            continue;
                        }
                        for (int d = 0; d < width; d++) {
                            dMade[base + k * width + d] = g[token * width + d] * values[source + d];
                        }
                    }
                    for (int j = 0; j < rank; j++) {
                        float sum = 0f;
                        int from = j * taps * width;
                        for (int k = 0; k < taps * width; k++) {
                            sum += dMade[base + k] * ms[from + k];
                        }
                        dz[token * rank + j] = sum;
                    }
                    // x[t] was mixed into the tokens t, t+1, .., t+taps-1 that reach back to it
                    for (int d = 0; d < width; d++) {
                        dx[token * width + d] = g[token * width + d];
                    }
                    for (int k = 0; k < taps && t + k < length; k++) {
                        int later = token + k;
                        if (k > reach[later]) {
                            continue;
                        }
                        int laterBase = later * taps * width;
                        for (int d = 0; d < width; d++) {
                            dx[token * width + d] += g[later * width + d] * made[laterBase + k * width + d];
                        }
                    }
                }
            });
            float[] dMix = new float[ms.length];
            float[] dStill = new float[ss.length];
            Threads.parallelFor(taps * width, 64, (first, last) -> {  // each column on its own: no two pieces add
                for (int token = 0; token < tokens; token++) {          // into the same number
                    int base = token * taps * width;
                    for (int c = first; c < last; c++) {
                        float dm = dMade[base + c];
                        dStill[c] += dm;
                        for (int j = 0; j < rank; j++) {
                            dMix[j * taps * width + c] += zs[token * rank + j] * dm;
                        }
                    }
                }
            });
            return new float[][] {dx, dz, dMix, dStill};
        });
    }

    /** Where the input of row's token at place p starts: in x for p >= 0, in the kept tokens below, -1 before them. */
    private static int sourceAt(int row, int p, int length, int width, int held) {
        if (p >= 0) {
            return (row * length + p) * width;
        }
        int kept = held + p;
        return kept >= 0 ? (row * held + kept) * width : -1;
    }
}
