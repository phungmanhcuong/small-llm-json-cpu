package smalljson.parts.tokenizer;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

/**
 * The 256 visible characters that stand for the 256 possible byte values (GPT-2's "bytes_to_unicode").
 *
 * <p>Printable bytes stand for themselves ("a" is "a"). The others move to unused characters, so the space byte is
 * shown as "Ġ" and the newline byte as "Ċ". The merge list and the vocabulary are written in these characters.
 */
public final class ByteAlphabet {
    private final int[] charOf = new int[256];
    private final Map<Integer, Integer> byteOf = new HashMap<>();

    public ByteAlphabet() {
        int moved = 0;
        for (int b = 0; b < 256; b++) {
            boolean printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            charOf[b] = printable ? b : 256 + moved++;
            byteOf.put(charOf[b], b);
        }
    }

    /** The visible characters for these bytes, one per byte. */
    public String toChars(byte[] data) {
        StringBuilder chars = new StringBuilder();
        for (byte b : data) {
            chars.appendCodePoint(charOf[b & 0xFF]);
        }
        return chars.toString();
    }

    /**
     * The bytes a token stands for. Every character of a normal token is in the alphabet. A token with any other
     * character stands for its own UTF-8 text.
     */
    public byte[] toBytes(String chars) {
        if (chars.codePoints().allMatch(byteOf::containsKey)) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            chars.codePoints().forEach(c -> out.write(byteOf.get(c)));
            return out.toByteArray();
        }
        return chars.getBytes(StandardCharsets.UTF_8);
    }
}
