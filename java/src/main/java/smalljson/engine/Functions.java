package smalljson.engine;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import smalljson.util.Threads;

/**
 * The operations a language model needs, each with its forward step and its backward step (Python:
 * engine/functions.py). Each takes tensors, works out its result, and returns a Tensor with a pass-back function:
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
        return x.shape.length == 0 ? 1 : x.shape[x.shape.length - 1];
    }

    /** The fewest rows a thread gets, so that each gets at least Tensor.PIECE numbers. */
    private static int rowsPerPiece(int width) {
        return Math.max(1, Tensor.PIECE / Math.max(1, width));
    }

    /**
     * y = x . weight^T: each output is a weighted sum of the inputs. weight has one row per output (outputs,
     * inputs), as in PyTorch and in the weight files. Gradients: x gets grad . weight; weight gets grad^T . x, added
     * up over every token. The tokens of every row are first stacked into one table (all tokens, inputs), so there is
     * one big multiplication instead of one per row.
     */
    public static Tensor linear(Tensor x, Tensor weight) {
        int inputs = last(x);
        int tokens = x.data.length / inputs;
        int outputs = weight.shape[0];
        // y^T = weight . x^T, then turned back: the big weight table is read as it is, never copied
        float[] yT = MatMul.multiply(weight.data, MatMul.transpose(x.data, tokens, inputs), outputs, inputs, tokens);
        int[] shape = x.shape.clone();
        shape[shape.length - 1] = outputs;
        return Tensor.result(MatMul.transpose(yT, outputs, tokens), shape, new Tensor[] {x, weight}, g -> new float[][] {
            x.requiresGrad ? MatMul.multiply(g, weight.data, tokens, outputs, inputs) : null,
            weight.requiresGrad ? MatMul.multiply(MatMul.transpose(g, tokens, outputs), x.data, outputs, tokens, inputs)
                                : null});
    }

    /**
     * The rows of {@code table} for the token numbers {@code ids} (shape {@code idsShape}). Gradient: each picked row
     * gets the gradient of its place; a token that appears twice gets both.
     */
    public static Tensor embedding(int[] ids, int[] idsShape, Tensor table) {
        int width = table.shape[1];
        float[] rows = new float[ids.length * width];
        for (int t = 0; t < ids.length; t++) {
            System.arraycopy(table.data, ids[t] * width, rows, t * width, width);
        }
        int[] shape = Arrays.copyOf(idsShape, idsShape.length + 1);
        shape[idsShape.length] = width;
        return Tensor.result(rows, shape, new Tensor[] {table}, g -> {
            float[] grad = new float[table.data.length];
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
        int width = last(x);
        int tokens = x.data.length / width;
        float[] inverse = new float[tokens];
        float[] normed = new float[x.data.length];
        float[] out = new float[x.data.length];
        Threads.parallelFor(tokens, rowsPerPiece(width), (first, last) -> {  // each token on its own
            for (int t = first; t < last; t++) {
                double squares = 0;
                for (int c = 0; c < width; c++) {
                    float value = x.data[t * width + c];
                    squares += value * value;
                }
                inverse[t] = 1.0f / (float) Math.sqrt((float) (squares / width) + eps);
                for (int c = 0; c < width; c++) {
                    normed[t * width + c] = x.data[t * width + c] * inverse[t];
                    out[t * width + c] = weight.data[c] * normed[t * width + c];
                }
            }
        });
        return Tensor.result(out, x.shape, new Tensor[] {x, weight}, g -> {
            float[] gx = new float[g.length];
            Threads.parallelFor(tokens, rowsPerPiece(width), (first, last) -> {
                for (int t = first; t < last; t++) {
                    double dot = 0;
                    for (int c = 0; c < width; c++) {
                        dot += g[t * width + c] * weight.data[c] * normed[t * width + c];
                    }
                    float mean = (float) (dot / width);
                    for (int c = 0; c < width; c++) {
                        float gw = g[t * width + c] * weight.data[c];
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
        float[] sig = new float[x.data.length];
        float[] out = new float[x.data.length];
        Threads.parallelFor(sig.length, Tensor.PIECE, (first, last) -> {
            for (int i = first; i < last; i++) {  // equals 1 / (1 + e^-x), and never overflows for a big x
                sig[i] = 0.5f * (1.0f + (float) Math.tanh(0.5f * x.data[i]));
                out[i] = x.data[i] * sig[i];
            }
        });
        return Tensor.result(out, x.shape, new Tensor[] {x}, g -> {
            float[] back = new float[g.length];
            Threads.parallelFor(g.length, Tensor.PIECE, (first, last) -> {
                for (int i = first; i < last; i++) {
                    back[i] = g[i] * sig[i] * (1.0f + x.data[i] * (1.0f - sig[i]));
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
        int width = last(x);
        int rows = x.data.length / width;
        float[] p = new float[x.data.length];
        Threads.parallelFor(rows, rowsPerPiece(width), (first, last) -> {
            for (int r = first; r < last; r++) {
                softmaxRow(x.data, r * width, width, p);
            }
        });
        return Tensor.result(p, x.shape, new Tensor[] {x}, g -> {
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
     * <p>x: (batch, heads, length, numbers per head); cos and sin: (batch, length, numbers per head), the same for every
     * head.
     */
    public static Tensor rotary(Tensor x, float[] cos, float[] sin) {
        int batch = x.shape[0];
        int heads = x.shape[1];
        int length = x.shape[2];
        int d = x.shape[3];
        int half = d / 2;
        float[] out = new float[x.data.length];
        Threads.parallelFor(batch * heads, 1, (first, last) -> {  // each (row, head) pair on its own
            for (int pair = first; pair < last; pair++) {
                int b = pair / heads;
                for (int t = 0; t < length; t++) {
                    int at = (pair * length + t) * d;
                    int angle = (b * length + t) * d;
                    for (int j = 0; j < d; j++) {
                        float swapped = j < half ? -x.data[at + j + half] : x.data[at + j - half];
                        out[at + j] = x.data[at + j] * cos[angle + j] + swapped * sin[angle + j];
                    }
                }
            }
        });
        return Tensor.result(out, x.shape, new Tensor[] {x}, g -> {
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
     * <p>mask: true where a token may look, (new tokens x all tokens) row after row: either one mask for every row of
     * the batch ({@code mask.length == 1}) or one per row. null means "causal": each token sees itself and every token
     * before it.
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
    public static Tensor attention(Tensor q, Tensor k, Tensor v, boolean[][] mask) {
        int batch = q.shape[0];
        int heads = q.shape[1];
        int fresh = q.shape[2];
        int d = q.shape[3];
        int kvHeads = k.shape[1];
        int total = k.shape[2];
        int group = heads / kvHeads;
        int rows = group * fresh;  // the queries of one group: the first head's tokens, then the second's, ...
        boolean[][] allowed = mask != null ? mask : new boolean[][] {causal(fresh, total)};
        if (allowed.length != 1 && allowed.length != batch) {
            throw new IllegalArgumentException("the mask must be one for every row, or one per row of the batch");
        }
        for (boolean[] one : allowed) {
            if (one.length != fresh * total) {
                throw new IllegalArgumentException("the mask must be (new tokens x all tokens)");
            }
            for (int t = 0; t < fresh; t++) {  // softmax over nothing is 0 / 0, and that NaN would reach every gradient
                boolean any = false;
                for (int s = 0; s < total; s++) {
                    any |= one[t * total + s];
                }
                if (!any) {
                    throw new IllegalArgumentException("every token must be allowed to look at one token at least, "
                                                       + "itself for example");
                }
            }
        }
        float scale = (float) (1.0 / Math.sqrt(d));
        float[] out = new float[q.data.length];
        float[][] shares = new float[batch * kvHeads][];
        Threads.parallelFor(batch * kvHeads, 1, (start, end) -> {
            for (int pair = start; pair < end; pair++) {
                int b = pair / kvHeads;
                float[] queries = Arrays.copyOfRange(q.data, pair * rows * d, (pair + 1) * rows * d);
                float[] keys = Arrays.copyOfRange(k.data, pair * total * d, (pair + 1) * total * d);
                float[] values = Arrays.copyOfRange(v.data, pair * total * d, (pair + 1) * total * d);
                float[] p = MatMul.multiplyHere(queries, MatMul.transpose(keys, total, d), rows, d, total);
                boolean[] rowMask = allowed[allowed.length == 1 ? 0 : b];
                for (int r = 0; r < rows; r++) {
                    int t = r % fresh;
                    for (int s = 0; s < total; s++) {
                        p[r * total + s] = rowMask[t * total + s] ? p[r * total + s] * scale : Float.NEGATIVE_INFINITY;
                    }
                    softmaxRow(p, r * total, total, p);
                }
                shares[pair] = p;
                System.arraycopy(MatMul.multiplyHere(p, values, rows, total, d), 0, out, pair * rows * d, rows * d);
            }
        });
        return Tensor.result(out, q.shape, new Tensor[] {q, k, v}, g -> {
            float[] gq = new float[q.data.length];
            float[] gk = new float[k.data.length];
            float[] gv = new float[v.data.length];
            Threads.parallelFor(batch * kvHeads, 1, (start, end) -> {
                for (int pair = start; pair < end; pair++) {
                    float[] p = shares[pair];
                    float[] gOut = Arrays.copyOfRange(g, pair * rows * d, (pair + 1) * rows * d);
                    float[] queries = Arrays.copyOfRange(q.data, pair * rows * d, (pair + 1) * rows * d);
                    float[] keys = Arrays.copyOfRange(k.data, pair * total * d, (pair + 1) * total * d);
                    float[] values = Arrays.copyOfRange(v.data, pair * total * d, (pair + 1) * total * d);
                    float[] gp = MatMul.multiplyHere(gOut, MatMul.transpose(values, total, d), rows, d, total);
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
                    float[] gQueries = MatMul.multiplyHere(gScores, keys, rows, total, d);
                    float[] gKeys = MatMul.multiplyHere(MatMul.transpose(gScores, rows, total), queries, total, rows, d);
                    float[] gValues = MatMul.multiplyHere(MatMul.transpose(p, rows, total), gOut, total, rows, d);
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

    /** Each new token sees every earlier token, and itself (the new tokens are the last of all the tokens). */
    static boolean[] causal(int fresh, int total) {
        boolean[] mask = new boolean[fresh * total];
        for (int t = 0; t < fresh; t++) {
            for (int s = 0; s <= t + total - fresh && s < total; s++) {
                mask[t * total + s] = true;
            }
        }
        return mask;
    }

    /**
     * The mean, over the rows, of minus the log of the probability given to the right token. logits: (rows,
     * vocabulary); targets: one token number per row. Gradient of the logits: (softmax of the row, minus 1 at the right
     * token) / rows. A target below 0 is refused: leave out the rows that are not scored first.
     */
    public static Tensor crossEntropy(Tensor logits, int[] targets) {
        int width = logits.shape[1];
        int rows = targets.length;
        for (int target : targets) {
            if (target < 0) {
                throw new IllegalArgumentException("a target below 0 is not a token number: leave out the rows that "
                                                   + "are not scored first");
            }
        }
        float[] logP = new float[logits.data.length];
        Threads.parallelFor(rows, 1, (first, last) -> {  // each row on its own
            for (int r = first; r < last; r++) {
                float biggest = Float.NEGATIVE_INFINITY;
                for (int c = r * width; c < (r + 1) * width; c++) {
                    biggest = Math.max(biggest, logits.data[c]);
                }
                double sum = 0;
                for (int c = r * width; c < (r + 1) * width; c++) {
                    sum += (float) Math.exp(logits.data[c] - biggest);
                }
                float logSum = (float) Math.log((float) sum);
                for (int c = r * width; c < (r + 1) * width; c++) {
                    logP[c] = (logits.data[c] - biggest) - logSum;
                }
            }
        });
        double total = 0;  // the rows' log probabilities, added in order
        for (int r = 0; r < rows; r++) {
            total += logP[r * width + targets[r]];
        }
        float loss = (float) (-total / rows);
        return Tensor.result(new float[] {loss}, new int[0], new Tensor[] {logits}, g -> {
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
        public final Tensor values;
        /** For each row, the places of its k biggest numbers, biggest first. */
        public final int[][] where;

        TopK(Tensor values, int[][] where) {
            this.values = values;
            this.where = where;
        }
    }

    /**
     * The k biggest numbers along the last axis, biggest first (on a tie, the earlier place first, as NumPy's stable
     * sort gives), and where they were. Only the numbers carry a gradient; it goes back to the places they came from.
     */
    public static TopK topk(Tensor x, int k) {
        int width = last(x);
        int rows = x.data.length / width;
        int[][] where = new int[rows][];
        float[] values = new float[rows * k];
        for (int r = 0; r < rows; r++) {
            final int row = r;
            Integer[] order = new Integer[width];
            for (int c = 0; c < width; c++) {
                order[c] = c;
            }
            Arrays.sort(order, (a, b) -> {  // bigger first; < and > see -0.0 and 0.0 as equal, as NumPy does
                float va = x.data[row * width + a];
                float vb = x.data[row * width + b];
                return va > vb ? -1 : va < vb ? 1 : Integer.compare(a, b);
            });
            where[r] = new int[k];
            for (int j = 0; j < k; j++) {
                where[r][j] = order[j];
                values[r * k + j] = x.data[r * width + order[j]];
            }
        }
        int[] shape = x.shape.clone();
        shape[shape.length - 1] = k;
        Tensor top = Tensor.result(values, shape, new Tensor[] {x}, g -> {
            float[] full = new float[x.data.length];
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
        int width = base.data.length / Math.max(1, base.shape[0]);
        float[] out = base.data.clone();
        for (int r = 0; r < rows.length; r++) {
            for (int c = 0; c < width; c++) {
                out[rows[r] * width + c] += values.data[r * width + c];
            }
        }
        return Tensor.result(out, base.shape, new Tensor[] {base, values}, g -> {
            float[] picked = new float[rows.length * width];
            for (int r = 0; r < rows.length; r++) {
                System.arraycopy(g, rows[r] * width, picked, r * width, width);
            }
            return new float[][] {g, picked};
        });
    }

    /** Joins tensors along an axis. The gradient is cut back into the same pieces. */
    public static Tensor cat(List<Tensor> tensors, int axis) {
        int[] shape = tensors.get(0).shape.clone();
        int a = axis < 0 ? shape.length + axis : axis;
        int outer = 1;
        int inner = 1;
        for (int i = 0; i < a; i++) {
            outer *= shape[i];
        }
        for (int i = a + 1; i < shape.length; i++) {
            inner *= shape[i];
        }
        int along = 0;
        List<Integer> sizes = new ArrayList<>();
        for (Tensor t : tensors) {
            sizes.add(t.shape[a]);
            along += t.shape[a];
        }
        shape[a] = along;
        float[] out = new float[outer * along * inner];
        for (int o = 0; o < outer; o++) {
            int at = 0;
            for (Tensor t : tensors) {
                int size = t.shape[a];
                System.arraycopy(t.data, o * size * inner, out, (o * along + at) * inner, size * inner);
                at += size;
            }
        }
        final int outerCount = outer;
        final int innerCount = inner;
        final int alongCount = along;
        return Tensor.result(out, shape, tensors.toArray(new Tensor[0]), g -> {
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
}
