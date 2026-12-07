package smalljson.support.cli;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * The options of one command, read like Python's argparse reads them: {@code --name value} (or
 * {@code --name=value}), {@code --flag}, {@code --name a b c} for a list, and plain words for the positional
 * arguments. A command reads each of its options once, then calls {@link #positionals}, which refuses any option
 * the command does not know.
 */
public final class Arguments {
    /** A wrong command line: Main prints the message and the usage, and stops with exit code 2, as argparse does. */
    public static final class UsageError extends RuntimeException {
        private static final long serialVersionUID = 1L;

        public UsageError(String message) {
            super(message);
        }
    }

    private final List<String> left;

    public Arguments(String[] args) {
        this.left = new ArrayList<>(Arrays.asList(args));
    }

    /** The value of {@code --name}, or {@code fallback} when it is not given. */
    public String value(String name, String fallback) {
        for (int i = 0; i < left.size(); i++) {
            String word = left.get(i);
            if (word.equals(name)) {
                if (i + 1 >= left.size() || isOption(left.get(i + 1))) {
                    throw new UsageError(name + " needs a value");
                }
                String value = left.get(i + 1);
                left.subList(i, i + 2).clear();
                return value;
            }
            if (word.startsWith(name + "=")) {
                left.remove(i);
                return word.substring(name.length() + 1);
            }
        }
        return fallback;
    }

    /** A whole number, or null when the option is not given. */
    public Integer optionalInt(String name) {
        String value = value(name, null);
        try {
            return value == null ? null : Integer.valueOf(value);
        } catch (NumberFormatException wrong) {
            throw new UsageError(name + " needs a whole number, not " + value);
        }
    }

    public int intValue(String name, int fallback) {
        String value = value(name, null);
        try {
            return value == null ? fallback : Integer.parseInt(value);
        } catch (NumberFormatException wrong) {
            throw new UsageError(name + " needs a whole number, not " + value);
        }
    }

    public double doubleValue(String name, double fallback) {
        String value = value(name, null);
        if (value == null) {
            return fallback;
        }
        // Python's float() also reads these words, in any letter case: "nan", "inf", "infinity"
        String word = value.strip().toLowerCase(java.util.Locale.ROOT);
        String size = word.startsWith("-") || word.startsWith("+") ? word.substring(1) : word;
        if (size.equals("nan")) {
            return Double.NaN;
        }
        if (size.equals("inf") || size.equals("infinity")) {
            return word.startsWith("-") ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
        }
        try {
            return Double.parseDouble(value);
        } catch (NumberFormatException wrong) {
            throw new UsageError(name + " needs a number, not " + value);
        }
    }

    /** Whether {@code --name} is given (an option without a value). */
    public boolean flag(String name) {
        return left.remove(name);
    }

    /** The words after {@code --name}, up to the next option (empty when it is not given). */
    public List<String> list(String name) {
        int at = left.indexOf(name);
        if (at < 0) {
            return new ArrayList<>();
        }
        int end = at + 1;
        while (end < left.size() && !isOption(left.get(end))) {
            end++;
        }
        List<String> values = new ArrayList<>(left.subList(at + 1, end));
        left.subList(at, end).clear();
        return values;
    }

    /** The plain words left, between {@code min} and {@code max} of them. Refuses an option nobody read. */
    public List<String> positionals(int min, int max) {
        for (String word : left) {
            if (isOption(word)) {
                throw new UsageError("unknown option " + word);
            }
        }
        if (left.size() < min || left.size() > max) {
            throw new UsageError("expected " + (min == max ? min : min + " to " + max) + " arguments, got "
                                 + left.size() + ": " + left);
        }
        return left;
    }

    private static boolean isOption(String word) {
        return word.startsWith("--") || (word.startsWith("-") && word.length() > 1 && !Character.isDigit(word.charAt(1)));
    }
}
