package smalljson.parts.training;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;

import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Example;

/**
 * Which examples go together in each batch (Python: parts/training/batcher.py). Endless batches, each pass over the
 * data in a new order; a last batch that is not full is skipped. The order comes from Python's random numbers, so with the
 * same seed the batches are the Python version's batches. The core page turns each batch into tokens (Training.encode),
 * and {@link Batch#pad} pads them into one table.
 */
public final class Batcher implements Iterable<List<Example>> {
    private final List<Example> examples;
    private final int size;
    private final PythonRandom rng;

    public Batcher(List<Example> examples, int size, PythonRandom rng) {
        if (size < 1 || examples.size() < size) {
            throw new IllegalArgumentException("a batch needs at least 1 example and at most " + examples.size()
                                               + " (got " + size + ")");
        }
        this.examples = examples;
        this.size = size;
        this.rng = rng;
    }

    @Override
    public Iterator<List<Example>> iterator() {
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < examples.size(); i++) {
            order.add(i);
        }
        return new Iterator<>() {
            private int start = examples.size();  // a new order is drawn before the first batch

            @Override
            public boolean hasNext() {
                return true;
            }

            @Override
            public List<Example> next() {
                if (start + size > order.size()) {
                    rng.shuffle(order);
                    start = 0;
                }
                List<Example> picked = new ArrayList<>();
                for (int i = start; i < start + size; i++) {
                    picked.add(examples.get(order.get(i)));
                }
                start += size;
                return picked;
            }
        };
    }
}
