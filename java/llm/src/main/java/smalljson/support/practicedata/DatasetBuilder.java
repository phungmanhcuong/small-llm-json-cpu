package smalljson.support.practicedata;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Example;
import smalljson.text.PythonText;

/**
 * Repeats step 1 (pick an answer) and step 2 (write a message) until a file is full. No message appears twice in
 * any file, not even in another letter case or without its end punctuation, so no test message can also be a
 * training message.
 */
public class DatasetBuilder {
    private final PythonRandom rng;
    private final Set<String> taken = new HashSet<>();

    public DatasetBuilder(long seed, List<String> avoid) {
        this.rng = new PythonRandom(BigInteger.valueOf(seed));
        for (String message : avoid) {
            taken.add(sameText(message));
        }
    }

    public DatasetBuilder(long seed) {
        this(seed, List.of());
    }

    /** The form used to decide whether two messages are the same: lower case, no end punctuation. */
    public static String sameText(String message) {
        return PythonText.rstrip(PythonText.strip(PythonText.lower(message)), ".!?");
    }

    public List<Example> build(int count, AnswerSampler sampler, MessageWriter writer) {
        List<Example> examples = new ArrayList<>();
        int tries = 0;
        while (examples.size() < count) {
            tries++;
            if (tries > 100 * count + 1000) {  // far more than needed: the sampler and writer cannot make enough
                throw new IllegalStateException("could not make " + count + " different messages (made "
                                                + examples.size() + ")");
            }
            AnswerSampler.Sampled sampled = sampler.sample(rng);
            String message = writer.write(rng, sampled.answer(), sampled.quarterTo());
            if (taken.add(sameText(message))) {
                examples.add(new Example(message, sampled.answer()));
            }
        }
        return examples;
    }

    /**
     * train: what the model learns from. test_same: new messages with the training patterns and places. test_new:
     * patterns and places that never appear in training.
     *
     * <p>All three files come from one stream of random numbers, in this order. So changing {@code train} (or
     * {@code varied}, or {@code quarterTo}) also changes the test files. To try other training data against the
     * same tests, use trainOnly and pass the test files' messages as {@code avoid}, as make-data --train-only does.
     */
    public Map<String, List<Example>> makeFiles(int train, int test, double varied, double quarterTo,
                                                boolean trainOnly) {
        Map<String, List<Example>> files = new LinkedHashMap<>();
        files.put("train", build(train, new AnswerSampler(PlacesAndPatterns.TRAIN_PLACES, varied, quarterTo),
                                 new MessageWriter(PlacesAndPatterns.TRAIN_PATTERNS)));
        if (!trainOnly) {
            files.put("test_same", build(test, new AnswerSampler(PlacesAndPatterns.TRAIN_PLACES),
                                         new MessageWriter(PlacesAndPatterns.TRAIN_PATTERNS)));
            files.put("test_new", build(test, new AnswerSampler(PlacesAndPatterns.NEW_PLACES),
                                        new MessageWriter(PlacesAndPatterns.NEW_PATTERNS)));
        }
        return files;
    }

    /** The shipped files' settings: 3,000 training rows and 200 rows in each test file. */
    public Map<String, List<Example>> makeFiles() {
        return makeFiles(3000, 200, 0.0, 0.0, false);
    }
}
