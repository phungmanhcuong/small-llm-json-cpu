package smalljson.support.cli;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import smalljson.parts.data.Example;
import smalljson.support.practicedata.DatasetBuilder;
import smalljson.support.storage.JsonlFile;

/**
 * Write the practice data: short delivery requests and the JSON answer for each one (Python: make_data.py).
 * Code writes everything, the messages and the answers, so every answer is right by construction. With the same
 * seed the files are byte for byte the files the Python version writes.
 */
public final class MakeData {
    public static final String USAGE = String.join("\n",
        "make-data [OUT] [--train 3000] [--test 200] [--seed 20261206] [--train-only] [--varied-places 0.0]",
        "          [--quarter-to 0.0] [--avoid FILE ...]",
        "  Writes OUT/train.jsonl, OUT/test_same.jsonl and OUT/test_new.jsonl (OUT is data by default).",
        "  --test           rows in each test file",
        "  --train-only     write only train.jsonl (keeps the test files); needs --avoid with the test files",
        "  --varied-places  share of training rows with a made-up place",
        "  --quarter-to     share of training rows with a 'quarter to' time",
        "  --avoid          files whose messages must not appear in training");

    private MakeData() {
    }

    public static void run(String[] args) {
        Arguments options = new Arguments(args);
        int train = options.intValue("--train", 3000);
        int test = options.intValue("--test", 200);
        long seed = Long.parseLong(options.value("--seed", "20261206"));
        boolean trainOnly = options.flag("--train-only");
        double varied = options.doubleValue("--varied-places", 0.0);
        double quarterTo = options.doubleValue("--quarter-to", 0.0);
        List<String> avoidFiles = options.list("--avoid");
        List<String> rest = options.positionals(0, 1);
        Path out = Path.of(rest.isEmpty() ? "data" : rest.get(0));
        if (trainOnly && avoidFiles.isEmpty()) {
            throw new Arguments.UsageError("--train-only needs --avoid with the test files, so no test message can "
                                           + "reach training");
        }
        List<String> avoid = new ArrayList<>();  // never train on a test message
        for (String file : avoidFiles) {
            avoid.addAll(new JsonlFile(Path.of(file)).messages());
        }
        DatasetBuilder builder = new DatasetBuilder(seed, avoid);
        Map<String, List<Example>> files = builder.makeFiles(train, test, varied, quarterTo, trainOnly);
        for (Map.Entry<String, List<Example>> file : files.entrySet()) {
            new JsonlFile(out.resolve(file.getKey() + ".jsonl")).write(file.getValue());
            System.out.println(out.resolve(file.getKey()) + ".jsonl: " + file.getValue().size() + " rows");
        }
    }
}
