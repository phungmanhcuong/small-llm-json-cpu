package smalljson.util;

import java.util.Locale;
import java.util.Map;

/**
 * Python's string methods that the project uses, with Python's exact rules: {@code strip()} uses Python's list of
 * space characters (Java's {@code String.strip()} uses a slightly different list), and {@code format} fills
 * {@code {name}} slots the way {@code str.format(**words)} does.
 */
public final class PythonText {
    private PythonText() {
    }

    /** Python's {@code str.isspace()} for one character (Unicode 15, as in Python 3.12). */
    public static boolean isSpace(int c) {
        return (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20) || c == 0x85 || c == 0xa0 || c == 0x1680
                || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f
                || c == 0x3000;
    }

    /** Python's {@code text.strip()}: no space characters at either end. */
    public static String strip(String text) {
        int start = 0;
        int end = text.length();
        while (start < end && isSpace(text.charAt(start))) {
            start++;
        }
        while (end > start && isSpace(text.charAt(end - 1))) {
            end--;
        }
        return text.substring(start, end);
    }

    /** Python's {@code text.rstrip(chars)}: none of these characters at the end. */
    public static String rstrip(String text, String chars) {
        int end = text.length();
        while (end > 0 && chars.indexOf(text.charAt(end - 1)) >= 0) {
            end--;
        }
        return text.substring(0, end);
    }

    /** Python's {@code text.lower()}. */
    public static String lower(String text) {
        return text.toLowerCase(Locale.ROOT);
    }

    /** {@code text[:1].upper() + text[1:]}: the first character as a capital. */
    public static String capital(String text) {
        if (text.isEmpty()) {
            return text;
        }
        int first = Character.charCount(text.codePointAt(0));
        return text.substring(0, first).toUpperCase(Locale.ROOT) + text.substring(first);
    }

    /** Python's {@code pattern.format(**words)} for patterns made only of text and {@code {name}} slots. */
    public static String format(String pattern, Map<String, String> words) {
        StringBuilder out = new StringBuilder();
        int at = 0;
        while (at < pattern.length()) {
            int open = pattern.indexOf('{', at);
            if (open < 0) {
                out.append(pattern, at, pattern.length());
                break;
            }
            int close = pattern.indexOf('}', open);
            if (close < 0) {
                throw new IllegalArgumentException("a { without its } in: " + pattern);
            }
            String name = pattern.substring(open + 1, close);
            String word = words.get(name);
            if (word == null) {
                throw new IllegalArgumentException("no word for {" + name + "} in: " + pattern);
            }
            out.append(pattern, at, open).append(word);
            at = close + 1;
        }
        return out.toString();
    }

    /** Python's {@code f"{number:02d}"}: at least two digits. */
    public static String twoDigits(int number) {
        return number < 10 && number >= 0 ? "0" + number : Integer.toString(number);
    }
}
