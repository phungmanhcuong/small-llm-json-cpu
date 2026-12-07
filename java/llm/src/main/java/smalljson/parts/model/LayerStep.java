package smalljson.parts.model;

import smalljson.math.Tensor;
import smalljson.parts.layers.Parameter;

/**
 * One step of the model's run: which layer runs, and where it keeps its keys and values (Python: LayerStep in
 * parts/model/backbone.py). The dense and MoE kinds run every layer once. The looped kind adds steps that run a
 * layer again, each with a gate: a learned number that starts at 0.
 */
public record LayerStep(int layer, int cacheEntry, Parameter gate) {
    /** A plain step: the layer runs, with no gate. */
    public LayerStep(int layer, int cacheEntry) {
        this(layer, cacheEntry, null);
    }

    /**
     * The numbers after this step. Without a gate: the layer's result. Looped only: before + gate * (after - before).
     * With the gate at 0 the numbers stay exactly as they were, and the gate can still learn: the result's gradient
     * with respect to the gate is the change, which is not 0.
     */
    public Tensor gated(Tensor before, Tensor after) {
        if (gate == null) {
            return after;
        }
        Tensor change = after.sub(before);  // what this step would add
        return before.add(gate.mul(change));
    }
}
