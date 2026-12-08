package smalljson.parts.model;

import smalljson.math.Tensor;
import smalljson.parts.layers.Parameter;

/**
 * One step of the model's run: which layer runs, where it keeps its keys and values, and what becomes of its
 * result (Python: LayerStep in parts/model/backbone.py). There are two kinds of step. The model page asks each
 * step for its {@link #result} and does not need to know which kind it has:
 *
 * <ul>
 *   <li>{@link Plain}: the layer's result goes on as it is. The dense and MoE kinds have only these.</li>
 *   <li>{@link Gated}: the looped kind's extra steps, which run a layer again and let a gate decide how much of
 *       the change to keep.</li>
 * </ul>
 */
public interface LayerStep {
    /** Which layer runs (its number in the backbone). */
    int layer();

    /** Which entry of the key/value cache this step uses. A layer that runs twice has two entries. */
    int cacheEntry();

    /** The numbers that go on to the next step, given the numbers before this step and after its layer. */
    Tensor result(Tensor before, Tensor after);

    /** A plain step: the layer's result goes on as it is. */
    record Plain(int layer, int cacheEntry) implements LayerStep {
        @Override
        public Tensor result(Tensor before, Tensor after) {
            return after;
        }
    }

    /**
     * A gated step: before + gate * (after - before). The gate is a learned number that starts at 0. At 0 the
     * numbers stay exactly as they were, and the gate can still learn: the result's gradient with respect to the
     * gate is the change, which is not 0.
     */
    record Gated(int layer, int cacheEntry, Parameter gate) implements LayerStep {
        @Override
        public Tensor result(Tensor before, Tensor after) {
            Tensor change = after.sub(before);  // what this step would add
            return before.add(gate.mul(change));
        }
    }
}
