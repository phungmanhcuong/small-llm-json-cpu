package smalljson.parts.tokenizer;

import java.util.ArrayList;
import java.util.List;

/**
 * Step 2 of tokenizing: cut text into pieces with GPT-2's rules. At each position the first rule that fits wins:
 *
 * <ol>
 *   <li>'s 't 're 've 'm 'll 'd (lower case only)</li>
 *   <li>an optional space, then letters</li>
 *   <li>an optional space, then numbers (with splitDigits, the digits were cut apart before these rules run, so a
 *       space before a digit stays a piece of its own: "at 12" gives "at", " ", "1", "2")</li>
 *   <li>an optional space, then other symbols (punctuation, emoji, ...)</li>
 *   <li>a run of white space; if a word follows, its last space is left to go in front of that word</li>
 * </ol>
 *
 * The text is handled as whole characters (Unicode code points), as Python handles it: Java keeps an emoji as two
 * halves, and a half is neither a letter nor a number.
 */
public final class PieceSplitter {
    private static final String[] CONTRACTIONS = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    private static final char SPACE = 'S';
    private static final char LETTER = 'L';
    private static final char NUMBER = 'N';
    private static final char OTHER = 'O';

    private final boolean splitDigits;

    public PieceSplitter(boolean splitDigits) {
        this.splitDigits = splitDigits;
    }

    /** The pieces of a text, in order. With splitDigits, every digit is cut out first ("12" gives "1", "2"). */
    public List<String> split(String text) {
        List<String> pieces = new ArrayList<>();
        for (int[] chunk : splitDigits ? digitChunks(text.codePoints().toArray())
                                       : List.of(text.codePoints().toArray())) {
            rulePieces(chunk, pieces);
        }
        return pieces;
    }

    /**
     * "S" white space, "L" letter, "N" number (from Unicode's character groups), "O" anything else: punctuation,
     * symbols, emoji, accent marks. White space is Python's str.isspace() without \x1c-\x1f (Unicode White_Space).
     */
    static char kind(int c) {
        boolean space = (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680
            || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
        if (space) {
            return SPACE;
        }
        switch (Character.getType(c)) {
            case Character.UPPERCASE_LETTER:
            case Character.LOWERCASE_LETTER:
            case Character.TITLECASE_LETTER:
            case Character.MODIFIER_LETTER:
            case Character.OTHER_LETTER:
                return LETTER;
            case Character.DECIMAL_DIGIT_NUMBER:
            case Character.LETTER_NUMBER:
            case Character.OTHER_NUMBER:
                return NUMBER;
            default:
                return OTHER;
        }
    }

    /** Before the rules, every digit becomes a chunk of its own: "at 12:45" gives "at ", "1", "2", ":", "4", "5". */
    private static List<int[]> digitChunks(int[] text) {
        List<int[]> chunks = new ArrayList<>();
        int start = 0;
        for (int i = 0; i < text.length; i++) {
            if (kind(text[i]) == NUMBER) {
                if (i > start) {
                    chunks.add(java.util.Arrays.copyOfRange(text, start, i));
                }
                chunks.add(new int[] {text[i]});
                start = i + 1;
            }
        }
        if (start < text.length) {
            chunks.add(java.util.Arrays.copyOfRange(text, start, text.length));
        }
        return chunks;
    }

    private static void rulePieces(int[] text, List<String> pieces) {
        int i = 0;
        while (i < text.length) {
            int end = contractionEnd(text, i);  // each rule returns where its piece ends, or -1 if it does not fit
            if (end < 0) {
                end = runEnd(text, i);
            }
            if (end < 0) {
                end = spaceEnd(text, i);  // rule 5 always fits: the character at i is white space by now
            }
            pieces.add(new String(text, i, end - i));
            i = end;
        }
    }

    /** Rule 1: a contraction such as 's or 'll. */
    private static int contractionEnd(int[] text, int i) {
        for (String contraction : CONTRACTIONS) {
            if (i + contraction.length() <= text.length) {
                boolean same = true;
                for (int k = 0; k < contraction.length(); k++) {
                    same &= text[i + k] == contraction.charAt(k);
                }
                if (same) {
                    return i + contraction.length();
                }
            }
        }
        return -1;
    }

    /** Rules 2 to 4: an optional space, then a run of letters, of numbers, or of other characters. */
    private static int runEnd(int[] text, int i) {
        int start = text[i] == ' ' && i + 1 < text.length ? i + 1 : i;
        char kind = kind(text[start]);
        if (kind == SPACE) {
            return -1;
        }
        int end = start + 1;
        while (end < text.length && kind(text[end]) == kind) {
            end++;
        }
        return end;
    }

    /**
     * Rule 5: a run of white space. If something else follows, the run's last white-space character is left out of
     * the run: a plain space then goes in front of the next word (rules 2-4), and any other one, such as a newline,
     * becomes a piece of its own.
     */
    private static int spaceEnd(int[] text, int i) {
        int end = i + 1;
        while (end < text.length && kind(text[end]) == SPACE) {
            end++;
        }
        if (end < text.length && end - i > 1) {
            end--;
        }
        return end;
    }
}
