package smalljson;

import java.util.Arrays;
import java.util.List;
import java.util.function.Consumer;

import smalljson.cli.Arguments;
import smalljson.cli.GeminiData;
import smalljson.cli.MakeData;

/**
 * The Java version's one command. Each job does what one of the Python version's scripts does, with the same
 * options and the same defaults:
 *
 * <pre>
 *   java -jar java/target/smalljson.jar make-data [OUT] ...            (make_data.py)
 *   java -jar java/target/smalljson.jar gemini-data prompts|check ...  (gemini_data.py)
 * </pre>
 */
public final class Main {
    private record Job(String name, String about, String usage, Consumer<String[]> run) {
    }

    private static final List<Job> JOBS = List.of(
        new Job("make-data", "write the practice data (make_data.py)", MakeData.USAGE, MakeData::run),
        new Job("gemini-data", "write Gemini prompts, or check Gemini's replies (gemini_data.py)", GeminiData.USAGE,
                GeminiData::run));

    private Main() {
    }

    public static void main(String[] args) {
        System.exit(run(args));
    }

    /** Runs one job and returns its exit code: 0 done, 2 a wrong command line. A failing job throws. */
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
            job.run().accept(options.toArray(new String[0]));
            return 0;
        } catch (Arguments.UsageError wrong) {
            System.err.println(job.usage() + "\nerror: " + wrong.getMessage());
            return 2;
        }
    }

    private static String jobList() {
        StringBuilder text = new StringBuilder("usage: java -jar smalljson.jar JOB [options]\njobs:\n");
        for (Job job : JOBS) {
            text.append(String.format("  %-13s %s%n", job.name(), job.about()));
        }
        return text.append("Add --help after a job for its options.").toString();
    }
}
