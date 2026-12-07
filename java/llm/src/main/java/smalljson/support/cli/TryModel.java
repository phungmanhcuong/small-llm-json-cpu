package smalljson.support.cli;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import smalljson.core.Training;
import smalljson.parts.data.PromptFormat;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.tokenizer.ByteLevelBpeTokenizer;
import smalljson.support.storage.Checkpoint;
import smalljson.text.Json;
import smalljson.text.PythonFormat;
import smalljson.text.PythonText;

/**
 * Try the trained model on your own messages (Python: try_model.py). Runs on a normal CPU. The model folder is the
 * one you unzip from the GitHub release, or the --out folder of the train job.
 */
public final class TryModel {
    public static final String USAGE = String.join("\n",
        "try MODEL_FOLDER [MESSAGE ...]",
        "  try small-llm-json-dense \"Hi, can you pick up 3 boxes from North Gate tomorrow at 5 pm?\"",
        "  try small-llm-json-dense          (then type messages, one per line; Ctrl-D to stop)");

    private TryModel() {
    }

    public static void run(String[] args) {
        if (args.length < 1) {
            throw new Arguments.UsageError("give a model folder");
        }
        Speed.note();
        Checkpoint checkpoint = new Checkpoint(Path.of(args[0]));
        LanguageModel model = checkpoint.load().model();
        ByteLevelBpeTokenizer tokenizer = checkpoint.tokenizer();
        List<String> messages = new ArrayList<>(Arrays.asList(args).subList(1, args.length));
        if (messages.isEmpty()) {
            try (BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
                for (String line = in.readLine(); line != null; line = in.readLine()) {
                    if (!PythonText.strip(line).isEmpty()) {
                        answer(model, tokenizer, PythonText.strip(line));
                    }
                }
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            return;
        }
        for (String message : messages) {
            answer(model, tokenizer, message);
        }
    }

    private static void answer(LanguageModel model, ByteLevelBpeTokenizer tokenizer, String message) {
        long started = System.nanoTime();
        String text = Training.answers(model, tokenizer, List.of(new PromptFormat().prompt(message)), 1,
                                   PromptFormat.MAX_ANSWER_TOKENS).get(0).text();
        String shown;
        try {
            shown = Json.indent(Json.parse(text), 2);
        } catch (Json.JsonException notJson) {
            shown = "(not valid JSON) " + text;
        }
        System.out.println("> " + message + "\n" + shown + "\n(" + PythonFormat.fixed((System.nanoTime() - started) / 1e9, 1)
                           + " s)\n");
        System.out.flush();
    }
}
