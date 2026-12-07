package smalljson.support.gemini;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import smalljson.parts.data.Answer;
import smalljson.parts.data.Example;
import smalljson.support.practicedata.DatasetBuilder;
import smalljson.support.storage.JsonlFile;
import smalljson.text.PyRegex;
import smalljson.text.PythonText;

/** Reads Gemini's reply files and keeps only the messages that say their answer (Python: GeminiReplies). */
public final class GeminiReplies {
    /** An id, a TAB, the message. */
    static final Pattern LINE = PyRegex.compile("^\\s*(g\\d+_\\d{3,})\\s*\\t\\s*(.+?)\\s*$");

    /** One answer line of a reply: the id of the answer it is for, and the message. */
    public record Line(String id, String message) {
    }

    /** The kept examples ({"train": [...], "test": [...]}) and the report of what was dropped and why. */
    public record Result(Map<String, List<Example>> kept, Map<String, Object> report) {
    }

    private final Map<String, Map<String, Object>> answers = new LinkedHashMap<>();
    private final MessageChecker checker;
    private final Set<String> avoid = new HashSet<>();

    /** {@code avoid}: messages that must not be kept, for example the code-written ones. */
    public GeminiReplies(Path answersPath, MessageChecker checker, List<String> avoid) {
        for (Map<String, Object> row : new JsonlFile(answersPath).rows()) {
            answers.put((String) row.get("id"), row);
        }
        this.checker = checker == null ? new MessageChecker() : checker;
        for (String message : avoid) {
            this.avoid.add(DatasetBuilder.sameText(message));
        }
    }

    public GeminiReplies(Path answersPath) {
        this(answersPath, null, List.of());
    }

    /** Every answer line in the replies. If an id appears twice, the first copy counts. */
    public List<Line> lines(List<Path> replyPaths) {
        List<Line> lines = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        for (Path path : replyPaths) {
            String text;
            try {
                text = Files.readString(path, StandardCharsets.UTF_8);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            for (String line : PythonText.splitLines(text)) {
                Matcher match = LINE.matcher(line);
                if (match.lookingAt() && answers.containsKey(match.group(1)) && seen.add(match.group(1))) {
                    lines.add(new Line(match.group(1), match.group(2)));
                }
            }
        }
        return lines;
    }

    /**
     * Checks every reply line. A message that repeats a kept one (or one in {@code avoid}), ignoring capitals and
     * end punctuation, is dropped too, so the same message can never be in two files.
     */
    public Result check(List<Path> replyPaths, int trainSends) {
        Map<String, List<Example>> kept = new LinkedHashMap<>();
        kept.put("train", new ArrayList<>());
        kept.put("test", new ArrayList<>());
        Map<String, Integer> failedChecks = new LinkedHashMap<>();
        int lineCount = 0;
        int dropped = 0;
        Set<String> seen = new HashSet<>(avoid);
        for (Line line : lines(replyPaths)) {
            lineCount++;
            Map<String, Object> row = answers.get(line.id());
            @SuppressWarnings("unchecked")
            Answer answer = Answer.fromMap((Map<String, Object>) row.get("answer"));
            List<String> wrong = checker.problems(line.message(), answer);
            if (seen.contains(DatasetBuilder.sameText(line.message()))) {
                wrong.add("repeated");
            }
            for (String fact : wrong) {
                failedChecks.merge(fact, 1, Integer::sum);
            }
            if (!wrong.isEmpty()) {
                dropped++;
                continue;
            }
            seen.add(DatasetBuilder.sameText(line.message()));
            String split = (Long) row.get("send") <= trainSends ? "train" : "test";
            kept.get(split).add(new Example(line.message(), answer, line.id()));
        }
        Map<String, Object> report = new LinkedHashMap<>();
        report.put("replies", replyPaths.size());
        report.put("lines", lineCount);
        report.put("kept", kept.get("train").size() + kept.get("test").size());
        report.put("dropped", dropped);
        report.put("missing", answers.size() - lineCount);
        report.put("failed_checks", failedChecks);
        return new Result(kept, report);
    }
}
