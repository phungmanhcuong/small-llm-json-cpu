package smalljson.support.gemini;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Answer;
import smalljson.parts.data.Task;
import smalljson.support.practicedata.PlacesAndPatterns;
import smalljson.support.storage.JsonlFile;
import smalljson.text.Json;
import smalljson.text.PythonText;

/**
 * Picks the answers first, then writes the prompts that ask Gemini for one message per answer (Python:
 * GeminiPromptBuilder in support/gemini.py).
 *
 * <p>It draws its random numbers in its own order (the time first), because the published prompts and answers were
 * made that way: the same seed must give the same files. The prompt keys ("JOB slj_r1_data1_u0") are the ones those
 * prompts were sent with; "_u0" and "_u1" were two Gemini accounts. Every answer uses a training place, also in the
 * sends that become the Gemini test file: that file tests new wording, not new places.
 */
public final class GeminiPromptBuilder {
    static final String HEAD = String.join("\n",
        "JOB {key}.",
        "Independent task: ignore all earlier messages and chats.",
        "Write realistic short messages that customers might send to a courier company. Each line below gives an id",
        "and the facts that one message must state. Write exactly one message per id.",
        "Rules:",
        "- State every fact and nothing that contradicts it: the action (pickup, delivery, return or cancel), how many",
        "  items and what kind, the day, the time, the place, and whether it is urgent.",
        "- Copy the place name exactly as given.",
        "- Write the number as digits or as a word; for 12 you may also write \"a dozen\".",
        "- Say the time the way people do: \"17:30\", \"5:30 pm\", \"5:30pm\", \"half past 5 in the evening\", "
            + "\"quarter to 6",
        "  in the evening\", \"quarter past 9 in the morning\", \"noon\". Unless you use 24-hour time, make it clear "
            + "whether",
        "  it is morning, afternoon or evening.",
        "- Say the day as a weekday name (or its 3-letter short form), \"today\" or \"tomorrow\". Mention no other day.",
        "- If urgent is true, say so plainly (\"urgent\", \"ASAP\", \"as soon as possible\", \"right away\"). If "
            + "urgent is",
        "  false, use none of those words.",
        "- Vary the style a lot: casual or formal, short or long, different word order, with or without a greeting,",
        "  some in lower case, some small typos in other words (never in the place, number, day or time).",
        "- At most 35 words per message.",
        "Output: one fenced code block and nothing else. Each line: the id, a TAB, the message. Keep the ids in order.",
        "",
        "The facts:",
        "");

    private final PythonRandom rng;
    private final int perSend;

    public GeminiPromptBuilder(long seed, int perSend) {
        this.rng = new PythonRandom(seed);
        this.perSend = perSend;
    }

    public GeminiPromptBuilder() {
        this(1206, 100);
    }

    Answer pickAnswer() {
        int hour = rng.choice(Task.HOURS);
        int minute = rng.choice(Task.MINUTES);
        String action = rng.choice(Task.ACTIONS);
        String item = rng.choice(Task.ITEMS);
        int quantity = rng.choice(Task.QUANTITIES);
        String day = rng.choice(Task.DAYS);
        String place = rng.choice(PlacesAndPatterns.TRAIN_PLACES);
        boolean urgent = rng.random() < Task.URGENT_SHARE;
        String time = PythonText.twoDigits(hour) + ":" + PythonText.twoDigits(minute);
        return new Answer(action, item, quantity, day, time, place, urgent);
    }

    /** Writes prompts/KEY.md for each send, and answers.jsonl with every answer and its id. */
    public void write(Path out, int sends) {
        List<Map<String, Object>> answers = new ArrayList<>();
        try {
            Files.createDirectories(out.resolve("prompts"));
            for (int send = 1; send <= sends; send++) {
                int account = (send - 1) % 2;  // the sends alternate between two Gemini accounts
                String key = "slj_r1_data" + send + "_u" + account;
                List<String> lines = new ArrayList<>();
                for (int number = 1; number <= perSend; number++) {
                    String id = "g" + send + "_" + String.format("%03d", number);
                    Answer answer = pickAnswer();
                    Map<String, Object> row = new LinkedHashMap<>();
                    row.put("id", id);
                    row.put("send", send);
                    row.put("answer", answer.toMap());
                    answers.add(row);
                    lines.add(id + "\t" + Json.dumps(answer.toMap()));
                }
                String prompt = HEAD.replace("{key}", key) + String.join("\n", lines) + "\n";
                Files.writeString(out.resolve("prompts").resolve(key + ".md"), prompt, StandardCharsets.UTF_8);
                System.out.println(account + ":prompts/" + key + ".md");
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        new JsonlFile(out.resolve("answers.jsonl")).writeRows(answers);
    }
}
