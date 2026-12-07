package smalljson;

import java.util.Arrays;
import java.util.List;
import java.util.function.ToIntFunction;

import smalljson.math.MatMul;
import smalljson.support.cli.Arguments;
import smalljson.support.cli.Evaluate;
import smalljson.support.cli.Export;
import smalljson.support.cli.GeminiData;
import smalljson.support.cli.MakeData;
import smalljson.support.cli.MakeResults;
import smalljson.support.cli.Train;
import smalljson.support.cli.TryModel;

/**
 * The Java version's one command. Each job does what one of the Python version's scripts does, with the same
 * options and the same defaults:
 *
 * <pre>
 *   make-data      make_data.py       write the practice data
 *   gemini-data    gemini_data.py     write Gemini prompts, or check Gemini's replies
 *   train          train.py           fine-tune a model
 *   evaluate       evaluate.py        test a model, or score saved answers again
 *   try            try_model.py       try a model on your own messages
 *   export         export_model.py    pack a model for a release (16-bit weights)
 *   make-results   make_results.py    rebuild the results tables and charts from runs/
 * </pre>
 *
 * Run it with java/smalljson.sh, which starts Java with the settings it is fastest with.
 */
public final class Main {
    private record Job(String name, String about, String usage, ToIntFunction<String[]> run) {
    }

    private static final List<Job> JOBS = List.of(
        new Job("make-data", "write the practice data (make_data.py)", MakeData.USAGE, always0(MakeData::run)),
        new Job("gemini-data", "write Gemini prompts, or check Gemini's replies (gemini_data.py)", GeminiData.USAGE,
                always0(GeminiData::run)),
        new Job("train", "fine-tune a model (train.py)", Train.USAGE, always0(Train::run)),
        new Job("evaluate", "test a model, or score saved answers again (evaluate.py)", Evaluate.USAGE,
                always0(Evaluate::run)),
        new Job("try", "try a model on your own messages (try_model.py)", TryModel.USAGE, always0(TryModel::run)),
        new Job("export", "pack a model for a release, with 16-bit weights (export_model.py)", Export.USAGE,
                always0(Export::run)),
        new Job("make-results", "rebuild the results tables and charts from runs/ (make_results.py)",
                MakeResults.USAGE, MakeResults::run));

    private static boolean noted;

    private Main() {
    }

    private interface Runner {
        void run(String[] args);
    }

    private static ToIntFunction<String[]> always0(Runner runner) {
        return args -> {
            runner.run(args);
            return 0;
        };
    }

    public static void main(String[] args) {
        System.exit(run(args));
    }

    /** Runs one job and returns its exit code: 0 done, 1 a check failed, 2 a wrong command line. A failing job throws. */
    public static int run(String[] args) {
        Job job = args.length == 0 ? null : JOBS.stream().filter(j -> j.name().equals(args[0])).findFirst()
            .orElse(null);
        if (job == null) {
            boolean asked = args.length > 0 && (args[0].equals("--help") || args[0].equals("-h"));
            (asked ? System.out : System.err).println(jobList());
            return asked ? 0 : 2;
        }
        List<String> options = Arrays.asList(args).subList(1, args.length);
        if (options.contains("--help") || options.contains("-h")) {
            System.out.println(job.usage());
            return 0;
        }
        try {
            return job.run().applyAsInt(options.toArray(new String[0]));
        } catch (Arguments.UsageError wrong) {
            System.err.println(job.usage() + "\nerror: " + wrong.getMessage());
            return 2;
        }
    }

    /** Once per run: a tip when Java runs without the vector module, which makes the matrix math about 5x slower. */
    public static void noteSpeed() {
        if (!MatMul.VECTORS && !noted) {
            noted = true;
            System.err.println("note: Java runs without its vector module, so the matrix math is about 5 times slower;"
                               + " start Java with --add-modules jdk.incubator.vector, as java/smalljson.sh does");
        }
    }

    private static String jobList() {
        StringBuilder text = new StringBuilder("usage: java/smalljson.sh JOB [options]\njobs:\n");
        for (Job job : JOBS) {
            text.append(String.format("  %-13s %s%n", job.name(), job.about()));
        }
        return text.append("Add --help after a job for its options.").toString();
    }
}
