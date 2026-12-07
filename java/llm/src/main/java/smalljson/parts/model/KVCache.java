package smalljson.parts.model;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import smalljson.math.Tensor;
import smalljson.parts.layers.Functions;

/**
 * The keys and values of every token so far. With it, each new token of an answer needs one short step through the
 * model, not a run over the whole text again (Python: KVCache in architectures/common/backbone.py).
 *
 * <p>Each layer pass has its own numbered entry. The dense layers use entries 0 to 29, their own layer numbers. A
 * model that runs a layer a second time gives that pass an entry of its own (30 and up), so it never overwrites the
 * keys and values of the first run.
 */
public final class KVCache {
    /** The keys and values that one layer pass made for every token so far: (batch, 3, tokens so far, 64) each. */
    public static final class Entry {
        private Tensor keys;
        private Tensor values;

        /** Adds the new tokens' keys and values after the stored ones, and returns them all: {keys, values}. */
        public Tensor[] add(Tensor newKeys, Tensor newValues) {
            if (keys != null) {
                newKeys = Functions.cat(List.of(keys, newKeys), 2);
                newValues = Functions.cat(List.of(values, newValues), 2);
            }
            keys = newKeys;
            values = newValues;
            return new Tensor[] {keys, values};
        }

        public int length() {
            return keys == null ? 0 : keys.dim(2);
        }
    }

    private final Map<Integer, Entry> entries = new HashMap<>();

    public Entry entry(int number) {
        return entries.computeIfAbsent(number, n -> new Entry());
    }

    /**
     * How many tokens are stored already. Each pass over the tokens adds them once to entry 0 (the first layer),
     * so entry 0 tells, even with the looped kind's extra passes, which have entries of their own.
     */
    public int length() {
        return entries.containsKey(0) ? entries.get(0).length() : 0;
    }
}
