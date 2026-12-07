package smalljson.support.cli;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import smalljson.support.results.Results;

/**
 * Build the README results table and the training charts from the files in runs/, so they cannot drift from the
 * evidence (Python: make_results.py). Both versions build exactly the same text.
 */
public final class MakeResults {
    public static final String USAGE = String.join("\n",
        "make-results [--check] [--root .]",
        "  rewrite the table in README.md and lesson 8, and the charts in lesson 5, from runs/",
        "  --check   fail if either is out of date",
        "  --root    the folder of the repo (with README.md, docs/ and runs/)");

    private MakeResults() {
    }

    /** Returns 1 when --check finds a block out of date, else 0. */
    public static int run(String[] args) {
        Arguments options = new Arguments(args);
        boolean check = options.flag("--check");
        Path root = Path.of(options.value("--root", "."));
        options.positionals(0, 0);
        Path runs = root.resolve("runs");
        List<Results.GeneratedBlock> blocks = List.of(
            new Results.ResultsTable(runs, root.resolve("README.md"), false),
            new Results.ResultsTable(runs, root.resolve("docs/learn/08-experiments.md"), true),
            new Results.TrainingCharts(runs, root.resolve("docs/learn/05-training.md")));
        if (check) {
            List<String> stale = new ArrayList<>();
            for (Results.GeneratedBlock block : blocks) {
                if (!block.isCurrent()) {
                    stale.add(root.relativize(block.document).toString());
                }
            }
            if (!stale.isEmpty()) {
                System.err.println("out of date: " + String.join(", ", stale) + "; run make-results");
                return 1;
            }
            System.out.println("the results tables (README, lesson 8) and the training charts match runs/");
            return 0;
        }
        for (Results.GeneratedBlock block : blocks) {
            block.write();
        }
        System.out.println("results tables (README, lesson 8) and training charts rebuilt from runs/");
        return 0;
    }
}
