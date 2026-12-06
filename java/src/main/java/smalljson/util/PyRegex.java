package smalljson.util;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Regular expressions with the meaning Python's {@code re} module gives them, for text patterns.
 *
 * <p>Python and Java read most pattern syntax the same way. Four short codes differ: in Python, {@code \w},
 * {@code \s}, {@code \d} and {@code \b} also match letters, spaces and digits outside plain English text (an
 * accented letter, a non-breaking space, an Arabic digit). In Java they match plain ASCII only. So this class
 * rewrites those four codes into explicit lists of characters before Java reads the pattern:
 *
 * <ul>
 *   <li>{@code \w}: Python's word characters, letters, numbers and the underscore: {@code [\p{L}\p{N}_]}</li>
 *   <li>{@code \s}: Python's space characters (the same list as {@code str.isspace()})</li>
 *   <li>{@code \d}: decimal digits of every script: {@code \p{Nd}}</li>
 *   <li>{@code \b}: a border between a word character and another character, by the {@code \w} above</li>
 * </ul>
 *
 * Every pattern is also compiled with {@code UNIX_LINES}, so {@code .} and {@code $} treat only "\n" as a line
 * break, as Python does. Compiled patterns are kept, as Python's {@code re} module keeps them.
 */
public final class PyRegex {
    private PyRegex() {
    }

    /** The characters of Python's \w, for use inside [...]. */
    public static final String WORD = "\\p{L}\\p{N}_";
    /** The characters of Python's \s (str.isspace), for use inside [...]. */
    public static final String SPACE = "\\t\\n\\x0B\\f\\r\\x1C-\\x20\\x85\\xA0\\u1680\\u2000-\\u200A\\u2028\\u2029"
        + "\\u202F\\u205F\\u3000";
    private static final String DIGIT = "\\p{Nd}";
    private static final String BORDER = "(?:(?<=[" + WORD + "])(?![" + WORD + "])|(?<![" + WORD + "])(?=[" + WORD
        + "]))";

    private static final Map<String, Pattern> COMPILED = new ConcurrentHashMap<>();

    /** A Python pattern, compiled for Java with Python's meaning. */
    public static Pattern compile(String python) {
        return COMPILED.computeIfAbsent(python, p -> Pattern.compile(translate(p), Pattern.UNIX_LINES));
    }

    /** A Python pattern written in re.VERBOSE style: spaces and # comments in it are ignored. */
    public static Pattern compileVerbose(String python) {
        return COMPILED.computeIfAbsent("(?x)" + python,
            p -> Pattern.compile(translate(python), Pattern.UNIX_LINES | Pattern.COMMENTS));
    }

    /** Rewrites \w, \W, \s, \S, \d and \b into the explicit lists above; everything else stays as written. */
    static String translate(String python) {
        StringBuilder out = new StringBuilder();
        boolean inClass = false;
        for (int i = 0; i < python.length(); i++) {
            char c = python.charAt(i);
            if (c == '\\' && i + 1 < python.length()) {
                char code = python.charAt(++i);
                out.append(inClass ? insideClass(code) : outsideClass(code));
                continue;
            }
            if (c == '[' && !inClass) {
                inClass = true;
                out.append(c);
                if (i + 1 < python.length() && python.charAt(i + 1) == '^') {
                    out.append(python.charAt(++i));
                }
                if (i + 1 < python.length() && python.charAt(i + 1) == ']') {  // a ] first in [...] is a plain ]
                    out.append("\\]");
                    i++;
                }
                continue;
            }
            if (c == ']' && inClass) {
                inClass = false;
            } else if (inClass && (c == '[' || c == '&')) {  // plain characters in Python, special inside [...] in Java
                out.append('\\');
            }
            out.append(c);
        }
        return out.toString();
    }

    private static String outsideClass(char code) {
        switch (code) {
            case 'w':
                return "[" + WORD + "]";
            case 'W':
                return "[^" + WORD + "]";
            case 's':
                return "[" + SPACE + "]";
            case 'S':
                return "[^" + SPACE + "]";
            case 'd':
                return DIGIT;
            case 'b':
                return BORDER;
            default:
                return "\\" + code;
        }
    }

    private static String insideClass(char code) {
        switch (code) {
            case 'w':
                return WORD;
            case 's':
                return SPACE;
            case 'd':
                return DIGIT;
            case 'W':
            case 'S':
            case 'b':
                throw new IllegalArgumentException("\\" + code + " inside [...] is not supported");
            default:
                return "\\" + code;
        }
    }

    /**
     * Python's re.escape: the text as a pattern that matches exactly this text. Like Python, it puts a backslash
     * only before ASCII signs and spaces; letters and every non-ASCII character stand for themselves.
     */
    public static String escape(String text) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c < 128 && !Character.isLetterOrDigit(c) && c != '_') {
                out.append('\\');
            }
            out.append(c);
        }
        return out.toString();
    }

    /** Python's {@code re.search(pattern, text) is not None}. */
    public static boolean search(String pattern, String text) {
        return compile(pattern).matcher(text).find();
    }

    /** The [start, end] of every match, as Python's re.finditer gives them. */
    public static List<int[]> spans(Pattern pattern, String text) {
        List<int[]> spans = new ArrayList<>();
        Matcher match = pattern.matcher(text);
        while (match.find()) {
            spans.add(new int[] {match.start(), match.end()});
        }
        return spans;
    }

    /** Python's {@code pattern.match(text, pos)}: a match that starts exactly at {@code pos}. */
    public static boolean matchesAt(Pattern pattern, String text, int pos) {
        Matcher match = pattern.matcher(text);
        match.region(pos, text.length());
        match.useTransparentBounds(true);  // look-behinds may see the text before pos, as in Python
        match.useAnchoringBounds(false);
        return match.lookingAt();
    }

    /** Python's {@code re.split(pattern, text)[-1]}: the text after the last match. */
    public static String afterLastMatch(Pattern pattern, String text) {
        Matcher match = pattern.matcher(text);
        int end = 0;
        while (match.find()) {
            end = match.end();
        }
        return text.substring(end);
    }

    /** Python's {@code re.findall(pattern, text)} for a pattern without groups. */
    public static List<String> findAll(Pattern pattern, String text) {
        List<String> found = new ArrayList<>();
        Matcher match = pattern.matcher(text);
        while (match.find()) {
            found.add(match.group());
        }
        return found;
    }
}
