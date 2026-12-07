package smalljson.parts.evaluation;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import smalljson.parts.data.PromptFormat;
import smalljson.parts.data.Task;
import smalljson.support.storage.JsonlFile;
import smalljson.text.Json;

/**
 * Marks answers (Python: StrictScorer in evaluation.py). Right means: exactly one JSON object, the same 7 fields, and
 * each value equal in value and in type.
 */
public final class StrictScorer {
    private final PromptFormat format = new PromptFormat();

    /**
     * The answer as a JSON object, or null. It must be one JSON object and nothing else: extra words around it make it
     * invalid, and so do a field written twice and the non-standard values NaN and Infinity. The text is cut at the
     * end token first; that is harmless on text that was already cut, so raw model text works too.
     */
    @SuppressWarnings("unchecked")
    public Map<String, Object> parse(String text) {
        Object value;
        try {
            value = Json.parseStrict(format.answerPart(text), true);
        } catch (Json.JsonException wrong) {
            return null;
        }
        return value instanceof Map ? (Map<String, Object>) value : null;
    }

    /** Python's name for the type of a JSON value: 1 is an int, 1.0 a float, true a bool, and these differ. */
    private static String type(Object value) {
        if (value == null) {
            return "NoneType";
        }
        if (value instanceof Boolean) {
            return "bool";
        }
        if (value instanceof Integer || value instanceof Long || value instanceof BigInteger) {
            return "int";
        }
        if (value instanceof Double || value instanceof Float) {
            return "float";
        }
        return value.getClass().getSimpleName();
    }

    /** Equal value and equal type: in Python 1 == True, but 1 is not a right answer for true. */
    static boolean same(Object got, Object right) {
        if (!type(got).equals(type(right))) {
            return false;
        }
        if (got == null) {
            return true;
        }
        if (type(got).equals("int")) {
            return new BigInteger(got.toString()).equals(new BigInteger(right.toString()));
        }
        if (type(got).equals("float")) {
            return ((Number) got).doubleValue() == ((Number) right).doubleValue();  // as Python's ==: NaN is not equal
        }
        return got.equals(right);
    }

    /** answers: the right answers as JSON objects. outputs: what the model wrote, one text per answer. */
    public Map<String, Object> score(List<Map<String, Object>> answers, List<String> outputs) {
        if (answers.isEmpty()) {
            throw new IllegalArgumentException("nothing to score");
        }
        if (answers.size() != outputs.size()) {  // a missing output is an error, not a wrong answer
            throw new IllegalArgumentException("there are " + answers.size() + " answers but " + outputs.size()
                                               + " outputs");
        }
        int exact = 0;
        int valid = 0;
        Map<String, Integer> fields = new LinkedHashMap<>();
        for (String name : Task.FIELDS) {
            fields.put(name, 0);
        }
        for (int i = 0; i < answers.size(); i++) {
            Map<String, Object> answer = answers.get(i);
            Map<String, Object> got = parse(outputs.get(i));  // null if the output is not exactly one JSON object
            valid += got != null ? 1 : 0;
            if (got == null) {
                got = Map.of();  // an invalid output gets no field right
            }
            boolean all = got.keySet().equals(answer.keySet());
            for (Map.Entry<String, Object> field : answer.entrySet()) {
                all &= got.containsKey(field.getKey()) && same(got.get(field.getKey()), field.getValue());
            }
            exact += all ? 1 : 0;
            for (String name : Task.FIELDS) {
                boolean right = got.containsKey(name) && same(got.get(name), answer.get(name));
                fields.put(name, fields.get(name) + (right ? 1 : 0));
            }
        }
        double n = answers.size();
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("rows", answers.size());
        result.put("exact", exact / n);
        result.put("valid_json", valid / n);
        Map<String, Object> shares = new LinkedHashMap<>();
        for (Map.Entry<String, Integer> field : fields.entrySet()) {
            shares.put(field.getKey(), field.getValue() / n);
        }
        result.put("fields", shares);
        return result;
    }

    /**
     * Scores the saved answers of a folder again (no model needed) and writes summary_strict.json. Each file gets its
     * own entry, so a short trial run's file is never mixed into the whole test's score.
     */
    @SuppressWarnings("unchecked")
    public Map<String, Object> rescore(Path folder) {
        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("rescored_from", folder.toString());
        List<Path> files;
        try (Stream<Path> listing = Files.list(folder)) {
            files = listing.filter(p -> p.getFileName().toString().startsWith("predictions_")
                                        && p.getFileName().toString().endsWith(".jsonl"))
                .sorted().collect(Collectors.toList());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        for (Path file : files) {
            List<Map<String, Object>> answers = new ArrayList<>();
            List<String> outputs = new ArrayList<>();
            for (Map<String, Object> row : new JsonlFile(file).rows()) {
                answers.add((Map<String, Object>) row.get("answer"));
                outputs.add((String) row.get("output"));
            }
            String name = file.getFileName().toString();
            summary.put(name.substring("predictions_".length(), name.length() - ".jsonl".length()),
                        score(answers, outputs));
        }
        try {
            Files.writeString(folder.resolve("summary_strict.json"), Json.indent(summary, 1) + "\n",
                              StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return summary;
    }
}
