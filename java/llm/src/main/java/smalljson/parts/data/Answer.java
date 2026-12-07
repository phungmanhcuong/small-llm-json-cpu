package smalljson.parts.data;

import java.util.LinkedHashMap;
import java.util.Map;

import smalljson.text.Json;

/** The seven fields a message must be turned into. {@code time} is 24-hour "HH:MM". */
public record Answer(String action, String item, int quantity, String day, String time, String place,
                     boolean urgent) {

    public int hour() {
        return Integer.parseInt(time.substring(0, 2));
    }

    public int minute() {
        return Integer.parseInt(time.substring(3));
    }

    /** The fields in their fixed order. */
    public Map<String, Object> toMap() {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("action", action);
        map.put("item", item);
        map.put("quantity", quantity);
        map.put("day", day);
        map.put("time", time);
        map.put("place", place);
        map.put("urgent", urgent);
        return map;
    }

    /** The exact text the model learns to write: compact JSON, fields in their fixed order. */
    public String toJson() {
        return Json.compact(toMap());
    }

    /** A whole number read from JSON (a Long), or one this class wrote into a map (an Integer). */
    private static int quantity(Object value) {
        return value instanceof Integer ? (Integer) value : Math.toIntExact((Long) value);
    }

    /** An answer from a data file's {@code "answer"} object (other keys are ignored, as in Python). */
    public static Answer fromMap(Map<String, Object> values) {
        for (String field : Task.FIELDS) {
            if (!values.containsKey(field)) {
                throw new IllegalArgumentException("the answer has no \"" + field + "\"");
            }
        }
        return new Answer((String) values.get("action"), (String) values.get("item"),
                          quantity(values.get("quantity")), (String) values.get("day"),
                          (String) values.get("time"), (String) values.get("place"), (Boolean) values.get("urgent"));
    }
}
