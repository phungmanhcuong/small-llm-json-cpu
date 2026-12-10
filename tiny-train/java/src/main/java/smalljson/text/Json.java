package smalljson.text;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Reading and writing JSON, the way Python's {@code json} module does.
 *
 * <p>Reading gives plain Java values: {@code Map<String, Object>} (keys in file order), {@code List<Object>},
 * {@code String}, {@code Long} (or {@code BigInteger} for a huge whole number), {@code Double}, {@code Boolean} and
 * {@code null}. Whole numbers and floats stay different, as in Python: {@code 1} is a Long, {@code 1.0} a Double.
 *
 * <p>Writing gives exactly the text of Python's {@code json.dumps}: in the default style ({@code ", "} and
 * {@code ": "}), the compact style ({@code separators=(",", ":")}) or with {@code indent}. Every character outside
 * plain ASCII is written as {@code \\uXXXX}, as Python does by default.
 */
public final class Json {
    private Json() {
    }

    /** A JSON text that breaks the rules. */
    public static final class JsonException extends RuntimeException {
        private static final long serialVersionUID = 1L;

        JsonException(String message) {
            super(message);
        }
    }

    // ----- reading

    /** Reads a JSON text the way Python's {@code json.loads} does: a key written twice keeps its last value. */
    public static Object parse(String text) {
        return new Reader(text, false, false).document();
    }

    /**
     * Reads a JSON text, refusing a key written twice (Python would keep the last one without a word) and, if
     * {@code refuseSpecialNumbers}, the values NaN, Infinity and -Infinity, which are not standard JSON.
     */
    public static Object parseStrict(String text, boolean refuseSpecialNumbers) {
        return new Reader(text, true, refuseSpecialNumbers).document();
    }

    private static final class Reader {
        private final String text;
        private final boolean refuseRepeatedKeys;
        private final boolean refuseSpecialNumbers;
        private int at;

        Reader(String text, boolean refuseRepeatedKeys, boolean refuseSpecialNumbers) {
            this.text = text;
            this.refuseRepeatedKeys = refuseRepeatedKeys;
            this.refuseSpecialNumbers = refuseSpecialNumbers;
        }

        Object document() {
            skipSpace();
            Object value = value();
            skipSpace();
            if (at != text.length()) {
                throw fail("extra text after the value");
            }
            return value;
        }

        private JsonException fail(String what) {
            return new JsonException(what + " at character " + at);
        }

        private void skipSpace() {  // Python's json allows exactly these four
            while (at < text.length() && " \t\n\r".indexOf(text.charAt(at)) >= 0) {
                at++;
            }
        }

        private Object value() {
            if (at >= text.length()) {
                throw fail("a value was expected");
            }
            char c = text.charAt(at);
            switch (c) {
                case '{':
                    return object();
                case '[':
                    return array();
                case '"':
                    return string();
                default:
                    break;
            }
            if (text.startsWith("true", at)) {
                at += 4;
                return Boolean.TRUE;
            }
            if (text.startsWith("false", at)) {
                at += 5;
                return Boolean.FALSE;
            }
            if (text.startsWith("null", at)) {
                at += 4;
                return null;
            }
            for (String special : new String[] {"NaN", "Infinity", "-Infinity"}) {
                if (text.startsWith(special, at)) {
                    if (refuseSpecialNumbers) {
                        throw fail("the value " + special + " is not allowed");
                    }
                    at += special.length();
                    return special.equals("NaN") ? Double.NaN
                            : special.equals("Infinity") ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
                }
            }
            return number();
        }

        private Map<String, Object> object() {
            Map<String, Object> result = new LinkedHashMap<>();
            at++;  // {
            skipSpace();
            if (at < text.length() && text.charAt(at) == '}') {
                at++;
                return result;
            }
            while (true) {
                skipSpace();
                if (at >= text.length() || text.charAt(at) != '"') {
                    throw fail("a key in double quotes was expected");
                }
                String key = string();
                skipSpace();
                expect(':');
                skipSpace();
                Object value = value();
                if (refuseRepeatedKeys && result.containsKey(key)) {
                    throw fail("the key \"" + key + "\" is written twice");
                }
                result.put(key, value);
                skipSpace();
                if (at < text.length() && text.charAt(at) == ',') {
                    at++;
                    continue;
                }
                expect('}');
                return result;
            }
        }

        private List<Object> array() {
            List<Object> result = new ArrayList<>();
            at++;  // [
            skipSpace();
            if (at < text.length() && text.charAt(at) == ']') {
                at++;
                return result;
            }
            while (true) {
                skipSpace();
                result.add(value());
                skipSpace();
                if (at < text.length() && text.charAt(at) == ',') {
                    at++;
                    continue;
                }
                expect(']');
                return result;
            }
        }

        private void expect(char c) {
            if (at >= text.length() || text.charAt(at) != c) {
                throw fail("'" + c + "' was expected");
            }
            at++;
        }

        private String string() {
            at++;  // the opening quote
            StringBuilder out = new StringBuilder();
            while (true) {
                if (at >= text.length()) {
                    throw fail("the text ends inside a string");
                }
                char c = text.charAt(at++);
                if (c == '"') {
                    return out.toString();
                }
                if (c < 0x20) {
                    throw fail("a control character inside a string");  // as Python's strict mode
                }
                if (c != '\\') {
                    out.append(c);
                    continue;
                }
                if (at >= text.length()) {
                    throw fail("the text ends inside an escape");
                }
                char e = text.charAt(at++);
                switch (e) {
                    case '"':
                    case '\\':
                    case '/':
                        out.append(e);
                        break;
                    case 'b':
                        out.append('\b');
                        break;
                    case 'f':
                        out.append('\f');
                        break;
                    case 'n':
                        out.append('\n');
                        break;
                    case 'r':
                        out.append('\r');
                        break;
                    case 't':
                        out.append('\t');
                        break;
                    case 'u':
                        if (at + 4 > text.length()) {
                            throw fail("a \\u escape needs 4 hex digits");
                        }
                        try {
                            out.append((char) Integer.parseInt(text.substring(at, at + 4), 16));
                        } catch (NumberFormatException wrong) {
                            throw fail("a \\u escape needs 4 hex digits");
                        }
                        at += 4;
                        break;
                    default:
                        throw fail("an unknown escape \\" + e);
                }
            }
        }

        /** -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?, the number Python's json reads. */
        private Object number() {
            int start = at;
            if (at < text.length() && text.charAt(at) == '-') {
                at++;
            }
            if (at < text.length() && text.charAt(at) == '0') {
                at++;
            } else if (at < text.length() && text.charAt(at) >= '1' && text.charAt(at) <= '9') {
                while (at < text.length() && Character.isDigit(text.charAt(at)) && text.charAt(at) < 128) {
                    at++;
                }
            } else {
                at = start;
                throw fail("a value was expected");
            }
            boolean whole = true;
            if (at + 1 < text.length() && text.charAt(at) == '.' && isDigit(text.charAt(at + 1))) {
                whole = false;
                at++;
                while (at < text.length() && isDigit(text.charAt(at))) {
                    at++;
                }
            }
            if (at < text.length() && (text.charAt(at) == 'e' || text.charAt(at) == 'E')) {
                int mark = at;
                at++;
                if (at < text.length() && (text.charAt(at) == '+' || text.charAt(at) == '-')) {
                    at++;
                }
                if (at < text.length() && isDigit(text.charAt(at))) {
                    whole = false;
                    while (at < text.length() && isDigit(text.charAt(at))) {
                        at++;
                    }
                } else {
                    at = mark;  // not an exponent: the number ends before the e
                }
            }
            String written = text.substring(start, at);
            if (!whole) {
                return Double.parseDouble(written);
            }
            BigInteger big = new BigInteger(written);
            return big.bitLength() < 64 ? (Object) big.longValue() : big;
        }

        private static boolean isDigit(char c) {
            return c >= '0' && c <= '9';
        }
    }

    // ----- writing

    /** Python's {@code json.dumps(value)}: {@code ", "} between items and {@code ": "} after keys. */
    public static String dumps(Object value) {
        StringBuilder out = new StringBuilder();
        write(out, value, ", ", ": ", -1, 0);
        return out.toString();
    }

    /** Python's {@code json.dumps(value, separators=(",", ":"))}. */
    public static String compact(Object value) {
        StringBuilder out = new StringBuilder();
        write(out, value, ",", ":", -1, 0);
        return out.toString();
    }

    /** Python's {@code json.dumps(value, indent=indent)}: one item per line, nested items moved in further. */
    public static String indent(Object value, int indent) {
        StringBuilder out = new StringBuilder();
        write(out, value, ",", ": ", indent, 0);
        return out.toString();
    }

    private static void write(StringBuilder out, Object value, String itemSeparator, String keySeparator, int indent,
                              int level) {
        if (value == null) {
            out.append("null");
        } else if (value instanceof Boolean) {
            out.append((Boolean) value ? "true" : "false");
        } else if (value instanceof String) {
            writeString(out, (String) value);
        } else if (value instanceof Double || value instanceof Float) {
            out.append(PythonFloat.repr(((Number) value).doubleValue()));
        } else if (value instanceof Number) {  // Integer, Long, BigInteger: a whole number
            out.append(value.toString());
        } else if (value instanceof Map) {
            Map<?, ?> map = (Map<?, ?>) value;
            if (map.isEmpty()) {
                out.append("{}");
                return;
            }
            out.append('{');
            boolean first = true;
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                if (!first) {
                    out.append(itemSeparator);
                }
                first = false;
                newLine(out, indent, level + 1);
                writeString(out, String.valueOf(entry.getKey()));
                out.append(keySeparator);
                write(out, entry.getValue(), itemSeparator, keySeparator, indent, level + 1);
            }
            newLine(out, indent, level);
            out.append('}');
        } else if (value instanceof List) {
            List<?> list = (List<?>) value;
            if (list.isEmpty()) {
                out.append("[]");
                return;
            }
            out.append('[');
            boolean first = true;
            for (Object item : list) {
                if (!first) {
                    out.append(itemSeparator);
                }
                first = false;
                newLine(out, indent, level + 1);
                write(out, item, itemSeparator, keySeparator, indent, level + 1);
            }
            newLine(out, indent, level);
            out.append(']');
        } else {
            throw new IllegalArgumentException("cannot write a " + value.getClass().getSimpleName() + " as JSON");
        }
    }

    private static void newLine(StringBuilder out, int indent, int level) {
        if (indent >= 0) {
            out.append('\n').append(" ".repeat(indent * level));
        }
    }

    /** A string in double quotes. Everything outside the printable ASCII characters is written as \\uXXXX. */
    private static void writeString(StringBuilder out, String text) {
        out.append('"');
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            switch (c) {
                case '"':
                    out.append("\\\"");
                    break;
                case '\\':
                    out.append("\\\\");
                    break;
                case '\n':
                    out.append("\\n");
                    break;
                case '\r':
                    out.append("\\r");
                    break;
                case '\t':
                    out.append("\\t");
                    break;
                case '\b':
                    out.append("\\b");
                    break;
                case '\f':
                    out.append("\\f");
                    break;
                default:
                    if (c < 0x20 || c > 0x7e) {
                        out.append(String.format("\\u%04x", (int) c));
                    } else {
                        out.append(c);
                    }
            }
        }
        out.append('"');
    }
}
