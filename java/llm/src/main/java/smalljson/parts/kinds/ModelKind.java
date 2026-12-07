package smalljson.parts.kinds;

import java.util.LinkedHashMap;
import java.util.Map;

import smalljson.math.Tensor;
import smalljson.parts.layers.Init;
import smalljson.parts.model.LanguageModel;

/**
 * What every kind of model (dense, looped, mixture of experts) has in common (Python:
 * architectures/common/kind.py). A kind turns the dense model into itself; each kind overrides only what it needs.
 *
 * <p>In each training step, training wraps the model's run in {@link #trainingPass}: the MoE kind uses it to learn
 * which tokens are real and to hand over its extra loss; the other kinds have nothing to do. A kind is saved as
 * arch.json,
 * for example {"arch": "loop", "loops": 2, "start": 15}; {@link ModelKinds} makes a kind from it.
 */
public abstract class ModelKind {
    /** The kind's name in arch.json: "dense", "loop" or "moe". */
    public abstract String name();

    /** The kind's settings, saved in arch.json after its name. */
    public Map<String, Object> settings() {
        return Map.of();
    }

    /** Change the dense model in place. The dense kind keeps it as it is. */
    public void apply(LanguageModel model) {
    }

    /** apply(), after resetting the random numbers: the MoE router starts random, and the seed makes it repeatable. */
    public void convert(LanguageModel model, long seed) {
        Init.seed(seed);
        apply(model);
    }

    /**
     * One training run of the model, as a kind sees it. This one has nothing to prepare and no extra loss; the MoE kind
     * has its own. Training uses it like this:
     *
     * <pre>
     * try (ModelKind.TrainingPass pass = kind.trainingPass(model, batch.real())) {
     *     hidden = Model.hiddenStates(model, batch.ids());
     *     extra = pass.extraLoss();
     * }
     * </pre>
     */
    public static class TrainingPass implements AutoCloseable {
        /** The kind's own loss for this run, which training adds to the answer loss: 0 for all kinds but MoE. */
        public Tensor extraLoss() {
            return Tensor.scalar(0f);
        }

        @Override
        public void close() {
        }
    }

    /**
     * What the kind does around one run of the model in training. {@code real} is true where a token is real, not
     * padding. Only the MoE kind needs it. Training batches are padded on the right, so the padding comes after the
     * text and no real token ever looks at it.
     */
    public TrainingPass trainingPass(LanguageModel model, boolean[][] real) {
        return new TrainingPass();
    }

    public Map<String, Object> toMap() {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("arch", name());
        map.putAll(settings());
        return map;
    }
}
