package smalljson.support.cli;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import smalljson.parts.data.Example;
import smalljson.support.gemini.GeminiPromptBuilder;
import smalljson.support.gemini.GeminiReplies;
import smalljson.support.storage.JsonlFile;
import smalljson.text.Json;

/**
 * Messages written by Gemini, with answers picked and checked by code (Python: gemini_data.py). Gemini only writes
 * the wording. The answer for each message was chosen by code before Gemini saw it, and a message is kept only if
 * code can find every fact of its answer in the text.
 */
public final class GeminiData {
    public static final String USAGE = String.join("\n",
        "gemini-data prompts OUT [--sends 6] [--per-send 100] [--seed 1206]",
        "    Picks the answers, then writes one prompt file per send and answers.jsonl.",
        "gemini-data check OUT REPLY.md ... [--train-sends 4] [--data data]",
        "    Reads Gemini's replies, keeps only messages that really say their answer, and writes",
        "    DATA/gemini_train.jsonl (from the first sends) and DATA/gemini_test.jsonl (from the rest).");

    private GeminiData() {
    }

    public static void run(String[] args) {
        if (args.length == 0 || !(args[0].equals("prompts") || args[0].equals("check"))) {
            throw new Arguments.UsageError("say prompts or check");
        }
        Arguments options = new Arguments(Arrays.copyOfRange(args, 1, args.length));
        if (args[0].equals("prompts")) {
            int sends = options.intValue("--sends", 6);
            int perSend = options.intValue("--per-send", 100);
            long seed = Long.parseLong(options.value("--seed", "1206"));
            Path out = Path.of(options.positionals(1, 1).get(0));
            new GeminiPromptBuilder(seed, perSend).write(out, sends);
            return;
        }
        int trainSends = options.intValue("--train-sends", 4);
        Path data = Path.of(options.value("--data", "data"));
        List<String> words = options.positionals(2, Integer.MAX_VALUE);
        List<Path> replies = new ArrayList<>();
        for (String reply : words.subList(1, words.size())) {
            replies.add(Path.of(reply));
        }
        GeminiReplies.Result result = new GeminiReplies(Path.of(words.get(0)).resolve("answers.jsonl"))
            .check(replies, trainSends);
        Map<String, Object> report = result.report();
        for (Map.Entry<String, List<Example>> split : result.kept().entrySet()) {
            new JsonlFile(data.resolve("gemini_" + split.getKey() + ".jsonl")).write(split.getValue());
            report.put("gemini_" + split.getKey(), split.getValue().size());
        }
        System.out.println(Json.indent(report, 1));
    }
}
