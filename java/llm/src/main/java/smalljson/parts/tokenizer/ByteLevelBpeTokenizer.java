package smalljson.parts.tokenizer;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import smalljson.text.Json;

/**
 * Text to token numbers and back, the way SmolLM2's tokenizer works: "byte-level BPE", the design GPT-2 introduced
 * (Python: tokenizer.py).
 *
 * <ol>
 *   <li>Special tokens such as &lt;|im_start|&gt; are cut out first. Each one is a single token.</li>
 *   <li>The rest is cut into pieces: words, numbers, punctuation, spaces ({@link PieceSplitter}).</li>
 *   <li>Each piece is turned into bytes (UTF-8), and each byte into one visible character ({@link ByteAlphabet}).
 *       A byte whose character is not in the vocabulary is dropped, as Hugging Face's tokenizer does.</li>
 *   <li>BPE: in each piece, the two neighbours whose pair comes first in the merge list are joined, again and
 *       again, until no pair is on the list. Each part that is left is one token.</li>
 * </ol>
 * Decoding runs the steps backwards: token, visible characters, bytes, text.
 */
public final class ByteLevelBpeTokenizer {
    /** Two neighbouring parts of a piece, as one entry of the merge list. */
    private record Pair(String first, String second) {
    }

    private final Map<String, Integer> vocab;
    private final Map<Pair, Integer> ranks = new HashMap<>();
    private final Map<String, Integer> addedTokens;
    private final Map<Integer, String> tokenOf = new HashMap<>();
    private final ByteAlphabet alphabet = new ByteAlphabet();
    private final PieceSplitter splitter;
    private final Pattern addedPattern;
    private final Map<String, List<String>> cache = new ConcurrentHashMap<>();

    /**
     * {@code vocab}: token text to number. {@code merges}: the pairs to join, the first is joined first.
     * {@code addedTokens}: the special tokens, matched whole before any other step. {@code splitDigits}: cut every
     * digit apart before the other rules ("123" gives "1", "2", "3").
     */
    public ByteLevelBpeTokenizer(Map<String, Integer> vocab, List<List<String>> merges, Map<String, Integer> addedTokens,
                                 boolean splitDigits) {
        this.vocab = vocab;
        for (int rank = 0; rank < merges.size(); rank++) {  // a pair listed twice keeps its last place, as in Python
            List<String> merge = merges.get(rank);
            if (merge.size() == 2) {
                ranks.put(new Pair(merge.get(0), merge.get(1)), rank);
            }
        }
        this.addedTokens = addedTokens;
        Map<String, Integer> all = new LinkedHashMap<>(vocab);
        all.putAll(addedTokens);
        for (Map.Entry<String, Integer> token : all.entrySet()) {
            tokenOf.put(token.getValue(), token.getKey());
        }
        this.splitter = new PieceSplitter(splitDigits);
        List<String> longestFirst = new ArrayList<>(addedTokens.keySet());
        longestFirst.sort((a, b) -> Integer.compare(b.codePointCount(0, b.length()), a.codePointCount(0, a.length())));
        StringBuilder pattern = new StringBuilder();
        for (String token : longestFirst) {
            pattern.append(pattern.length() == 0 ? "" : "|").append(Pattern.quote(token));
        }
        this.addedPattern = addedTokens.isEmpty() ? null : Pattern.compile(pattern.toString());
    }

    /**
     * A tokenizer from a Hugging Face tokenizer.json file. {@code splitDigits} null follows the file; false copies
     * the transformers library (version 5), which skips the file's digit step, so "12" stays one piece.
     */
    @SuppressWarnings("unchecked")
    public static ByteLevelBpeTokenizer fromFile(Path path, Boolean splitDigits) {
        Map<String, Object> spec;
        try {
            spec = (Map<String, Object>) Json.parse(Files.readString(path, StandardCharsets.UTF_8));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        Map<String, Object> model = (Map<String, Object>) spec.get("model");
        if (!"BPE".equals(model.get("type")) || truthy(spec.get("normalizer")) || truthy(model.get("byte_fallback"))) {
            throw new IllegalArgumentException(path + ": only byte-level BPE without a normalizer is supported "
                                               + "(SmolLM2's kind)");
        }
        Map<String, Object> pre = (Map<String, Object>) spec.get("pre_tokenizer");
        List<Map<String, Object>> steps = "Sequence".equals(pre.get("type"))
            ? (List<Map<String, Object>>) (List<?>) pre.get("pretokenizers") : List.of(pre);
        List<Object> names = new ArrayList<>();
        for (Map<String, Object> step : steps) {
            names.add(step.get("type"));
        }
        Map<String, Object> last = steps.get(steps.size() - 1);
        Object useRegex = last.containsKey("use_regex") ? last.get("use_regex") : Boolean.TRUE;
        if (!(names.equals(List.of("ByteLevel")) || names.equals(List.of("Digits", "ByteLevel")))
                || truthy(last.get("add_prefix_space")) || !truthy(useRegex)) {
            throw new IllegalArgumentException(path + ": unsupported pre-tokenizer steps " + names);
        }
        boolean digitStep = names.get(0).equals("Digits");
        if (digitStep && !truthy(steps.get(0).get("individual_digits"))) {
            throw new IllegalArgumentException(path + ": the Digits step must split every digit");
        }
        // Settings that change the token numbers or the decoded text in Hugging Face, and that this class does not
        // copy. SmolLM2's file has none of them.
        List<String> unsupported = new ArrayList<>();
        for (String key : List.of("unk_token", "dropout", "ignore_merges", "continuing_subword_prefix",
                                  "end_of_word_suffix")) {
            if (truthy(model.get(key))) {
                unsupported.add(key);
            }
        }
        if (!postProcessorAddsNothing((Map<String, Object>) spec.get("post_processor"))) {
            unsupported.add("post_processor");
        }
        Map<String, Object> decoder = (Map<String, Object>) spec.get("decoder");
        if (decoder == null || !"ByteLevel".equals(decoder.get("type"))) {
            unsupported.add("decoder");
        }
        if (!unsupported.isEmpty()) {
            throw new IllegalArgumentException(path + ": settings this tokenizer does not support: "
                                               + String.join(", ", unsupported));
        }
        List<List<String>> merges = new ArrayList<>();
        for (Object merge : (List<Object>) model.get("merges")) {
            merges.add(merge instanceof String ? List.of(((String) merge).split(" ", -1)) : (List<String>) merge);
        }
        List<String> flags = List.of("lstrip", "rstrip", "single_word", "normalized");
        Map<String, Integer> added = new LinkedHashMap<>();
        for (Object one : (List<Object>) spec.get("added_tokens")) {
            Map<String, Object> token = (Map<String, Object>) one;
            for (String flag : flags) {
                if (truthy(token.get(flag))) {
                    throw new IllegalArgumentException(path + ": special tokens with " + String.join(", ", flags)
                                                       + " are not supported");
                }
            }
            added.put((String) token.get("content"), ((Long) token.get("id")).intValue());
        }
        Map<String, Integer> vocab = new HashMap<>();
        for (Map.Entry<String, Object> token : ((Map<String, Object>) model.get("vocab")).entrySet()) {
            vocab.put(token.getKey(), ((Long) token.getValue()).intValue());
        }
        return new ByteLevelBpeTokenizer(vocab, merges, added, splitDigits == null ? digitStep : splitDigits);
    }

    /** Python's truth test for a JSON value: null, false, 0, "" and empty lists or objects are false. */
    private static boolean truthy(Object value) {
        if (value == null) {
            return false;
        }
        if (value instanceof Boolean) {
            return (Boolean) value;
        }
        if (value instanceof Number) {
            return ((Number) value).doubleValue() != 0;
        }
        if (value instanceof String) {
            return !((String) value).isEmpty();
        }
        if (value instanceof Map) {
            return !((Map<?, ?>) value).isEmpty();
        }
        return !(value instanceof List) || !((List<?>) value).isEmpty();
    }

    /**
     * Hugging Face's post-processor can add tokens around the text, such as a start token. This class adds none, so
     * it accepts only a post-processor that adds nothing: none at all; ByteLevel, which changes only the character
     * positions it reports; or a template that is just the text itself (the v0.1.0 release models have that one).
     */
    static boolean postProcessorAddsNothing(Map<String, Object> processor) {
        Object kind = processor == null ? "ByteLevel" : processor.getOrDefault("type", "ByteLevel");
        if ("ByteLevel".equals(kind)) {
            return true;
        }
        Object justTheText = List.of(Map.of("Sequence", Map.of("id", "A", "type_id", 0L)));
        return "TemplateProcessing".equals(kind) && justTheText.equals(processor.get("single"))
            && !truthy(processor.get("special_tokens"));
    }

    /** The number of a token, or null when there is no such token. */
    public Integer tokenId(String token) {
        return addedTokens.containsKey(token) ? addedTokens.get(token) : vocab.get(token);
    }

    public List<Integer> encode(String text) {
        List<Integer> ids = new ArrayList<>();
        List<String> parts = new ArrayList<>();
        if (addedPattern == null) {
            parts.add(text);
        } else {  // step 1: special tokens stay whole
            Matcher match = addedPattern.matcher(text);
            int at = 0;
            while (match.find()) {
                parts.add(text.substring(at, match.start()));
                parts.add(match.group());
                at = match.end();
            }
            parts.add(text.substring(at));
        }
        for (String part : parts) {
            if (addedTokens.containsKey(part)) {
                ids.add(addedTokens.get(part));
            } else if (!part.isEmpty()) {
                for (String piece : splitter.split(part)) {  // step 2
                    for (String token : bpe(piece)) {
                        ids.add(vocab.get(token));
                    }
                }
            }
        }
        return ids;
    }

    /** Steps 3 and 4 for one piece: its tokens, as text. The result is kept for the next time, and cannot change. */
    public List<String> bpe(String piece) {
        return cache.computeIfAbsent(piece, p -> {
            List<List<String>> stages = mergeSteps(p);
            return Collections.unmodifiableList(stages.get(stages.size() - 1));
        });
    }

    /**
     * Every stage of step 4 for one piece, from single byte characters to the final tokens. Only the last stage is
     * needed to tokenize; the others show how BPE works.
     */
    public List<List<String>> mergeSteps(String piece) {
        // Step 3. A byte whose character is not in the vocabulary is dropped before any joining, as Hugging Face
        // does when the file has no "unk_token": its neighbours then meet and may be joined.
        List<String> parts = new ArrayList<>();
        alphabet.toChars(piece.getBytes(StandardCharsets.UTF_8)).codePoints().forEach(c -> {
            String character = new String(Character.toChars(c));
            if (vocab.containsKey(character)) {
                parts.add(character);
            }
        });
        List<List<String>> stages = new ArrayList<>();
        stages.add(parts);
        List<String> current = parts;
        while (current.size() > 1) {  // step 4: join the best pair everywhere it appears, then look again
            int best = Integer.MAX_VALUE;
            int at = -1;
            for (int i = 0; i + 1 < current.size(); i++) {
                Integer rank = ranks.get(new Pair(current.get(i), current.get(i + 1)));
                if (rank != null && rank < best) {
                    best = rank;
                    at = i;
                }
            }
            if (at < 0) {
                break;
            }
            String first = current.get(at);
            String second = current.get(at + 1);
            List<String> joined = new ArrayList<>();
            int i = 0;
            while (i < current.size()) {
                if (i + 1 < current.size() && current.get(i).equals(first) && current.get(i + 1).equals(second)) {
                    joined.add(first + second);
                    i += 2;
                } else {
                    joined.add(current.get(i));
                    i += 1;
                }
            }
            current = joined;
            stages.add(current);
        }
        return stages;
    }

    /**
     * The text of these token numbers. Bytes that are not valid UTF-8 become "�", exactly where Python's
     * {@code decode("utf-8", errors="replace")} puts them.
     */
    public String decode(List<Integer> ids) {
        ByteArrayOutputStream data = new ByteArrayOutputStream();
        for (int id : ids) {
            byte[] bytes = alphabet.toBytes(tokenOf.get(id));
            data.write(bytes, 0, bytes.length);
        }
        return decodeUtf8(data.toByteArray());
    }

    /**
     * Python's {@code data.decode("utf-8", errors="replace")}. Java's own decoder sometimes puts one "�" where
     * Python puts several (for the bytes ED A0 80, an encoded surrogate, Python puts three), so this follows
     * Python's rule by hand: a broken character becomes one "�" for its first byte and the bytes after it that
     * were still valid, and the next byte starts afresh.
     */
    public static String decodeUtf8(byte[] data) {
        StringBuilder out = new StringBuilder();
        int i = 0;
        while (i < data.length) {
            int first = data[i] & 0xFF;
            if (first < 0x80) {
                out.append((char) first);
                i++;
                continue;
            }
            int more;  // how many continuation bytes this first byte needs
            int low = 0x80;  // the range allowed for the second byte (narrower after E0, ED, F0 and F4)
            int high = 0xBF;
            if (first >= 0xC2 && first <= 0xDF) {
                more = 1;
            } else if (first >= 0xE0 && first <= 0xEF) {
                more = 2;
                low = first == 0xE0 ? 0xA0 : 0x80;  // no overlong forms
                high = first == 0xED ? 0x9F : 0xBF;  // no surrogates
            } else if (first >= 0xF0 && first <= 0xF4) {
                more = 3;
                low = first == 0xF0 ? 0x90 : 0x80;  // no overlong forms
                high = first == 0xF4 ? 0x8F : 0xBF;  // nothing above U+10FFFF
            } else {  // 80-C1 and F5-FF never start a character
                out.append('�');
                i++;
                continue;
            }
            int code = first & (0x3F >> more);
            int taken = 1;
            while (taken <= more && i + taken < data.length) {
                int next = data[i + taken] & 0xFF;
                if (next < (taken == 1 ? low : 0x80) || next > (taken == 1 ? high : 0xBF)) {
                    break;
                }
                code = (code << 6) | (next & 0x3F);
                taken++;
            }
            if (taken > more) {
                out.appendCodePoint(code);
            } else {
                out.append('�');
            }
            i += taken;
        }
        return out.toString();
    }
}
