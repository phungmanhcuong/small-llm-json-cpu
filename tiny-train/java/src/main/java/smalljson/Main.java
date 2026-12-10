package smalljson;

import java.util.Arrays;
import java.util.List;
import java.util.function.ToIntFunction;

import smalljson.support.cli.Arguments;
import smalljson.support.cli.NewModel;
import smalljson.support.cli.Train;

/**
 * The one command of this folder, with the two jobs that training a model from scratch needs. Each job does what one
 * of the Python version's scripts does:
 *
 * <pre>
 *   new-model      new_model.py       make a model with random weights
 *   train          train.py           train a model
 * </pre>
 *
 * Run it with tiny-train/java/smalljson.sh, which starts Java with the settings it is fastest with.
 */
public final class Main {
    private record Job(String name, String about, String usage, ToIntFunction<String[]> run) {
    }

    private static final List<Job> JOBS = List.of(
        new Job("new-model", "make a model with random weights, to train from scratch (new_model.py)",
                NewModel.USAGE, always0(NewModel::run)),
        new Job("train", "train a model (train.py)", Train.USAGE, always0(Train::run)));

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

    private static String jobList() {
        StringBuilder text = new StringBuilder("usage: tiny-train/java/smalljson.sh JOB [options]\njobs:\n");
        for (Job job : JOBS) {
            text.append(String.format("  %-13s %s%n", job.name(), job.about()));
        }
        return text.append("Add --help after a job for its options.").toString();
    }
}
