package smalljson.parts.data;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * One message and its right answer: a line of a data file. Gemini's messages also carry the id of the prompt line
 * they answer; for the others {@code id} is null.
 */
public record Example(String message, Answer answer, String id) {

    public Example(String message, Answer answer) {
        this(message, answer, null);
    }

    public Map<String, Object> toMap() {
        Map<String, Object> row = new LinkedHashMap<>();
        row.put("message", message);
        row.put("answer", answer.toMap());
        if (id != null) {
            row.put("id", id);
        }
        return row;
    }

    @SuppressWarnings("unchecked")
    public static Example fromMap(Map<String, Object> row) {
        return new Example((String) row.get("message"), Answer.fromMap((Map<String, Object>) row.get("answer")),
                           (String) row.get("id"));
    }
}
