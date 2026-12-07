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
 * <p>In each training step the core makes one call, {@link #trainingPass}: the kind runs the model on the batch and
 * returns the last layer's numbers and its own extra loss (0 for all kinds but MoE). A kind is saved as arch.json,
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

    /** The last layer's numbers and the kind's extra loss for one training pass. */
    public record Pass(Tensor hidden, Tensor extraLoss) {
    }

    /**
     * The last layer's numbers for a training batch, and the kind's extra loss, which training adds to the answer
     * loss. {@code real} is true where a token is real, not padding. Only the MoE kind needs it. Training batches are
     * padded on the right, so the padding comes after the text and no real token ever looks at it.
     */
    public Pass trainingPass(LanguageModel model, int[][] ids, boolean[][] real) {
        return new Pass(model.hiddenStates(ids), Tensor.scalar(0f));
    }

    public Map<String, Object> toMap() {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("arch", name());
        map.putAll(settings());
        return map;
    }
}
