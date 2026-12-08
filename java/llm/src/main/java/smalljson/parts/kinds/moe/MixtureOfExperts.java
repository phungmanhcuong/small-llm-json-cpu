package smalljson.parts.kinds.moe;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import smalljson.math.Tensor;
import smalljson.parts.kinds.ModelKind;
import smalljson.parts.layers.Functions;
import smalljson.parts.layers.Init;
import smalljson.parts.layers.Linear;
import smalljson.parts.layers.Module;
import smalljson.parts.layers.ModuleList;
import smalljson.parts.layers.Parameter;
import smalljson.parts.model.Block;
import smalljson.parts.model.FeedForward;
import smalljson.parts.model.TokenPart;
import smalljson.parts.model.LanguageModel;

/**
 * The mixture-of-experts (MoE) kind: in every second layer, the feed-forward part becomes 4 copies ("experts"), and a
 * small router sends each token to 2 of them (Python: parts/kinds/moe/model.py). The two choices get weights that
 * add up to 1, and the copies start equal, so the MoE model starts with exactly the dense model's answers ("sparse
 * upcycling").
 */
public final class MixtureOfExperts extends ModelKind {
    /**
     * {@code experts} copies of a feed-forward part, and a router that sends each token to {@code topk} of them.
     * trainingPass (below) tells it which tokens are real, not padding, before a pass (startTrainingPass), clears that after,
     * and reads {@code balanceLoss}. These fields carry MoE-only data past the shared Backbone and Block, whose
     * methods stay the same for every kind.
     */
    public static final class ExpertFeedForward extends TokenPart {
        private final ModuleList<FeedForward> experts;
        private final Linear router;
        private final int topk;
        private boolean[] real;  // set by training: which positions are real tokens (not padding)
        private Tensor balanceLoss;  // the load-balancing loss of the last forward pass
        /** How many token rows each expert got in the last pass (to check that padding goes to no expert). */
        private int[] rowsPerExpert = new int[0];  // nothing yet, before the first forward pass

        /** How many tokens each expert got in the last forward pass (a copy). */
        public int[] rowsPerExpert() {
            return rowsPerExpert.clone();
        }

        /** Before a training pass: which positions are real tokens, one flag per token of the batch, row after row. */
        void startTrainingPass(boolean[] realTokens) {
            real = realTokens;
        }

        /** The load-balancing loss of the last forward pass in training mode, or null. */
        Tensor balanceLoss() {
            return balanceLoss;
        }

        /** After a training pass: forget the real-token flags and the balance loss, so that neither is used again. */
        void endTrainingPass() {
            real = null;
            balanceLoss = null;
        }

        public ExpertFeedForward(FeedForward feedForward, int count, int topk) {
            int width = feedForward.gateProj().weight().dim(1);
            List<FeedForward> copies = new ArrayList<>();
            for (int i = 0; i < count; i++) {
                copies.add(feedForward.copy());
            }
            experts = part("experts", new ModuleList<>(copies));
            router = part("router", new Linear(width, count));
            // Small random weights (spread 0.02, the usual start for a router), not Linear's default: the router's
            // first scores are then close together, so the first picks are spread out over the experts.
            router.setWeight(new Parameter(Init.normal(count * width, 0.0, 0.02), count, width));
            this.topk = topk;
            train(feedForward.isTraining());  // the same mode (training or testing) as the part it replaces
        }

        public ModuleList<FeedForward> experts() {
            return experts;
        }

        /**
         * x: (batch, length, hidden size). In training, the kind's trainingPass sets {@code real} first, so no padding
         * goes to an expert. Called any other way, every position goes to the experts, padding too.
         */
        @Override
        public Tensor forward(Tensor x) {
            Tensor flat = x.reshape(-1, x.dim(-1));
            balanceLoss = null;  // set again below, by a forward pass in training mode
            if (real != null) {
                if (real.length != flat.dim(0)) {
                    throw new IllegalArgumentException("the real-token mask does not fit this batch (was it cleared "
                                                       + "after training?)");
                }
                int[] rows = whereTrue(real);  // padding goes to no expert, and stays 0: nothing reads it
                Tensor out = Functions.indexAdd(Tensor.zeros(flat.shape()), rows, route(flat.rows(rows)));
                return out.reshape(x.shape());
            }
            return route(flat).reshape(x.shape());
        }

        private static int[] whereTrue(boolean[] flags) {
            int count = 0;
            for (boolean flag : flags) {
                count += flag ? 1 : 0;
            }
            int[] places = new int[count];
            for (int i = 0, j = 0; i < flags.length; i++) {
                if (flags[i]) {
                    places[j++] = i;
                }
            }
            return places;
        }

        /**
         * flat: (tokens, hidden size), one row per token. Each token goes to its {@code topk} best experts, and their
         * outputs are mixed with weights that add up to 1.
         */
        Tensor route(Tensor flat) {
            int tokens = flat.dim(0);
            rowsPerExpert = new int[experts.size()];
            if (tokens == 0) {  // nothing to route (a batch of padding only)
                return flat;
            }
            Tensor probs = Functions.softmax(router.forward(flat));  // (tokens, experts): each row adds up to 1
            Functions.TopK top = Functions.topk(probs, topk);  // the biggest shares, and which experts
            Tensor weights = mixWeights(top.values());  // (tokens, topk)
            Tensor out = Tensor.zeros(flat.shape());
            for (int index = 0; index < experts.size(); index++) {
                float[] picked = new float[tokens * topk];  // 1 where this expert was chosen
                List<Integer> chosenRows = new ArrayList<>();  // the tokens sent to this expert
                for (int t = 0; t < tokens; t++) {
                    boolean any = false;
                    for (int j = 0; j < topk; j++) {
                        boolean here = top.where(t, j) == index;
                        picked[t * topk + j] = here ? 1f : 0f;
                        any |= here;
                    }
                    if (any) {
                        chosenRows.add(t);
                    }
                }
                if (!chosenRows.isEmpty()) {  // each expert runs only on the tokens sent to it
                    int[] rows = chosenRows.stream().mapToInt(Integer::intValue).toArray();
                    rowsPerExpert[index] = rows.length;
                    // (rows, 1): this expert's weight for each of its tokens
                    Tensor weight = weights.mul(new Tensor(picked, tokens, topk)).sum(-1, false).rows(rows)
                        .reshape(-1, 1);
                    out = Functions.indexAdd(out, rows, experts.get(index).forward(flat.rows(rows)).mul(weight));
                }
            }
            if (training) {  // load-balancing loss (Switch Transformer): 1.0 when the experts share the tokens equally
                float[] share = new float[experts.size()];
                for (int t = 0; t < tokens; t++) {
                    for (int j = 0; j < topk; j++) {
                        share[top.where(t, j)] += 1f;  // choices per expert
                    }
                }
                float all = (float) (tokens * topk);
                for (int e = 0; e < share.length; e++) {
                    share[e] /= all;  // adds up to 1
                }
                balanceLoss = probs.mean(0, false).mul(new Tensor(share, share.length)).sum()
                    .mul((float) experts.size());
            }
            return out;
        }

        /**
         * The weights for the chosen experts' outputs, from their router shares (tokens, topk). They add up to 1, so
         * while the experts are identical copies, the mix is exactly the dense output. With topk 1, top / top.detach()
         * is exactly 1 too, but its gradient is 1 / top, not 0, so the router still learns.
         */
        Tensor mixWeights(Tensor top) {
            if (topk == 1) {
                return top.div(top.detach());
            }
            return top.div(top.sum(-1, true));
        }
    }

    private final int experts;
    private final int topk;
    private final int every;

    public MixtureOfExperts(int experts, int topk, int every) {
        if (experts < 2 || topk < 1 || topk > experts || every < 1) {
            throw new IllegalArgumentException("a mixture of experts needs experts >= 2, topk from 1 to experts, and "
                                               + "every >= 1");
        }
        this.experts = experts;  // copies of the feed-forward part
        this.topk = topk;  // experts per token
        this.every = every;  // 2 = every second layer
    }

    public MixtureOfExperts() {
        this(4, 2, 2);
    }

    @Override
    public String name() {
        return "moe";
    }

    @Override
    public Map<String, Object> settings() {
        Map<String, Object> settings = new LinkedHashMap<>();
        settings.put("experts", experts);
        settings.put("topk", topk);
        settings.put("every", every);
        return settings;
    }

    @Override
    public void apply(LanguageModel model) {
        int count = model.backbone().layers().size();
        if (every > count) {
            throw new IllegalArgumentException("every=" + every + " would give none of the " + count
                                               + " layers experts");
        }
        for (int index = 0; index < count; index++) {
            if ((index + 1) % every == 0) {
                Block layer = model.backbone().layers().get(index);
                if (!(layer.mlp() instanceof FeedForward dense)) {
                    throw new IllegalStateException("layer " + index + " has no dense feed-forward part to turn into "
                                                    + "experts (was this model changed already?)");
                }
                layer.setMlp(new ExpertFeedForward(dense, experts, topk));
            }
        }
    }

    public static List<ExpertFeedForward> expertParts(Module model) {
        List<ExpertFeedForward> parts = new ArrayList<>();
        for (Module module : model.modules()) {
            if (module instanceof ExpertFeedForward) {
                parts.add((ExpertFeedForward) module);
            }
        }
        return parts;
    }

    @Override
    public TrainingPass trainingPass(LanguageModel model, boolean[][] real) {
        return new ExpertTrainingPass(expertParts(model), real);
    }

    /**
     * One training run of an MoE model. At the start, each expert part gets the real-token mask, so no padding goes to
     * an expert. The mask goes to the parts directly, not through the model's run: that way the run is the same for all
     * three kinds. After the run, extraLoss() is the mean load-balancing loss of the parts. At the end (also after an
     * error) the mask and the losses are cleared, so an old mask can never reach a later run.
     */
    public static final class ExpertTrainingPass extends TrainingPass {
        private final List<ExpertFeedForward> parts;

        ExpertTrainingPass(List<ExpertFeedForward> parts, boolean[][] real) {
            this.parts = parts;
            boolean[] flat = new boolean[real.length * (real.length == 0 ? 0 : real[0].length)];
            for (int b = 0; b < real.length; b++) {
                System.arraycopy(real[b], 0, flat, b * real[b].length, real[b].length);
            }
            for (ExpertFeedForward part : parts) {
                part.startTrainingPass(flat);
            }
        }

        @Override
        public Tensor extraLoss() {
            List<Tensor> losses = new ArrayList<>();
            for (ExpertFeedForward part : parts) {
                if (part.balanceLoss() != null) {
                    losses.add(part.balanceLoss());
                }
            }
            if (losses.isEmpty()) {
                return super.extraLoss();
            }
            Tensor total = losses.get(0);
            for (Tensor loss : losses.subList(1, losses.size())) {
                total = total.add(loss);
            }
            return total.div((float) losses.size());
        }

        @Override
        public void close() {
            for (ExpertFeedForward part : parts) {
                part.endTrainingPass();
            }
        }
    }
}
