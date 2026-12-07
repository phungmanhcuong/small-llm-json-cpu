package smalljson.parts.tokenizer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import smalljson.Repo;
import smalljson.parts.data.Example;
import smalljson.support.practicedata.DatasetBuilder;
import smalljson.support.storage.JsonlFile;
import smalljson.text.Json;

/**
 * The tokenizer (Python: tests/test_tokenizer.py). The expected token numbers were recorded from Hugging Face's
 * own tokenizer (tests/fixtures/tokenizer_cases.json), so this checks the Java version against the real thing.
 */
class TokenizerTest {
    private static final String FILE = "tests/fixtures/smollm2_tokenizer.json";
    private static ByteLevelBpeTokenizer tokenizer;  // the file's settings: digits split
    private static ByteLevelBpeTokenizer likeTransformers;  // without the digit step, like transformers 5
    private static Map<String, Object> cases;

    @TempDir
    Path tmp;

    @BeforeAll
    @SuppressWarnings("unchecked")
    static void load() {
        tokenizer = ByteLevelBpeTokenizer.fromFile(Repo.path(FILE), null);
        likeTransformers = ByteLevelBpeTokenizer.fromFile(Repo.path(FILE), false);
        cases = (Map<String, Object>) Repo.json("tests/fixtures/tokenizer_cases.json");
    }

    private static List<Integer> ints(Object numbers) {
        List<Integer> ints = new ArrayList<>();
        for (Object number : (List<?>) numbers) {
            ints.add(((Long) number).intValue());
        }
        return ints;
    }

    @Test
    @SuppressWarnings("unchecked")
    void trickyTextsMatchTheTokenizersLibrary() {
        for (Object one : (List<Object>) cases.get("tricky")) {
            Map<String, Object> tricky = (Map<String, Object>) one;
            String text = (String) tricky.get("text");
            assertEquals(ints(tricky.get("raw_ids")), tokenizer.encode(text), text);
            assertEquals(tricky.get("raw_decoded"), tokenizer.decode(ints(tricky.get("raw_ids"))), text);
            assertEquals(ints(tricky.get("ids")), likeTransformers.encode(text), text);
            assertEquals(tricky.get("decoded"), likeTransformers.decode(ints(tricky.get("ids"))), text);
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void fullPromptsWithSpecialTokens() {
        List<Object> prompts = (List<Object>) cases.get("prompts");
        assertEquals(200, prompts.size());
        for (Object one : prompts) {
            Map<String, Object> prompt = (Map<String, Object>) one;
            assertEquals(ints(prompt.get("raw_ids")), tokenizer.encode((String) prompt.get("text")));
            assertEquals(ints(prompt.get("ids")), likeTransformers.encode((String) prompt.get("text")));
        }
    }

    /** The 4,000 messages of the project: 3,400 code-written ones and the 600 Gemini ones. */
    static List<String> allMessages() {
        Map<String, List<Example>> files = new DatasetBuilder(20261206).makeFiles();
        List<String> messages = new ArrayList<>();
        for (String name : List.of("train", "test_same", "test_new")) {
            for (Example example : files.get(name)) {
                messages.add(example.message());
            }
        }
        for (String name : List.of("gemini_train", "gemini_test")) {
            messages.addAll(new JsonlFile(Repo.path("gemini/" + name + ".jsonl")).messages());
        }
        return messages;
    }

    /** SHA-256 of Python's json.dumps of the token lists, as the Python test computes it. */
    private static String idsHash(List<List<Integer>> tokenLists) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256")
                .digest(Json.dumps(tokenLists).getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void all4000MessagesBothWays() {
        Map<String, Object> recorded = (Map<String, Object>) cases.get("messages");
        List<String> messages = allMessages();
        assertEquals(recorded.get("count"), (long) messages.size());
        for (ByteLevelBpeTokenizer each : List.of(tokenizer, likeTransformers)) {
            List<List<Integer>> tokenLists = new ArrayList<>();
            long tokens = 0;
            for (String message : messages) {
                tokenLists.add(each.encode(message));
                tokens += tokenLists.get(tokenLists.size() - 1).size();
            }
            assertEquals(recorded.get("tokens"), tokens);
            assertEquals(recorded.get("sha256_of_ids"), idsHash(tokenLists));
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void theCheckCanFail() throws IOException {  // one merge rule removed must change the message check
        Map<String, Object> spec = (Map<String, Object>) Repo.json(FILE);
        List<Object> merges = (List<Object>) ((Map<String, Object>) spec.get("model")).get("merges");
        merges.remove(200);
        Path broken = tmp.resolve("tokenizer.json");
        Files.writeString(broken, Json.dumps(spec), StandardCharsets.UTF_8);
        ByteLevelBpeTokenizer missingOne = ByteLevelBpeTokenizer.fromFile(broken, null);
        List<List<Integer>> tokenLists = new ArrayList<>();
        for (String message : allMessages()) {
            tokenLists.add(missingOne.encode(message));
        }
        assertNotEquals(((Map<String, Object>) cases.get("messages")).get("sha256_of_ids"), idsHash(tokenLists));
    }

    @Test
    void piecesFollowGpt2Rules() {
        PieceSplitter split = new PieceSplitter(true);
        assertEquals(List.of("Please", " pick", " up", " ", "1", "2", " boxes"), split.split("Please pick up 12 boxes"));
        assertEquals(List.of("we", "'ll", " ", " go", "\n", "\n", "now"), split.split("we'll  go\n\nnow"));
        assertEquals(List.of("at", " 12", ":", "45"), new PieceSplitter(false).split("at 12:45"));
    }

    @Test
    void specialTokensAndRoundTrip() {
        assertEquals(List.of(1, 4093, 198), tokenizer.encode("<|im_start|>user\n"));
        assertEquals(2, tokenizer.tokenId("<|im_end|>"));
        String text = "Giao 3 thùng 📦 đến Hà Nội<|im_end|>";
        assertEquals(text, tokenizer.decode(tokenizer.encode(text)));
    }

    @Test
    void bytesMissingFromTheVocabularyAreDroppedLikeHuggingFace() {
        // Recorded with Hugging Face's tokenizers 0.23.3 (the same cases as the Python test).
        Map<String, List<Integer>> expected = new LinkedHashMap<>();
        expected.put("\u0004", List.of());
        expected.put("a\u0004b", List.of(81, 82));
        expected.put(new String(Character.toChars(0x40000)), List.of(218, 218, 218));
        expected.put("x\u0013y z", List.of(104, 105, 1892));
        expected.put("ok \u001d!", List.of(2231, 5728));
        expected.put("\u0006\u0014\u0016", List.of());
        expected.put("!!\u0004!!", List.of(36689));
        expected.put("..\u001d..", List.of(5592));
        expected.put("  \u0013  ", List.of(216, 216, 256));
        expected.put("ab\u0016cd", List.of(369, 13133));
        expected.put("\u0004\u0004 hello", List.of(33662));
        expected.put("12\u000645", List.of(33, 34, 36, 37));
        expected.put("<|im_end|>\u0004<|im_start|>", List.of(2, 1));
        expected.put("--\u0014--", List.of(586));
        expected.put("\n\u001d\n", List.of(198, 198));
        expected.put("pick\u0013up 3 boxes", List.of(18188, 1110, 216, 35, 10155));
        for (Map.Entry<String, List<Integer>> one : expected.entrySet()) {
            assertEquals(one.getValue(), tokenizer.encode(one.getKey()), one.getKey());
        }
    }

    @Test
    void aTokenizerWithoutSpecialTokens() {
        Map<String, Object> spec = loadSpec();
        @SuppressWarnings("unchecked")
        Map<String, Object> model = (Map<String, Object>) spec.get("model");
        Map<String, Integer> vocab = new LinkedHashMap<>();
        for (Map.Entry<String, Object> token : asMap(model.get("vocab")).entrySet()) {
            vocab.put(token.getKey(), ((Long) token.getValue()).intValue());
        }
        List<List<String>> merges = new ArrayList<>();
        for (Object merge : (List<?>) model.get("merges")) {
            merges.add(List.of(((String) merge).split(" ", -1)));
        }
        ByteLevelBpeTokenizer plain = new ByteLevelBpeTokenizer(vocab, merges, Map.of(), true);
        assertEquals(List.of(28120, 905), plain.encode("hello world"));
        assertEquals(List.of(28120, 905), tokenizer.encode("hello world"));
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> asMap(Object value) {
        return (Map<String, Object>) value;
    }

    private static Map<String, Object> loadSpec() {
        return asMap(Repo.json(FILE));
    }

    private Path write(Map<String, Object> spec) throws IOException {
        Path path = tmp.resolve("tokenizer.json");
        Files.writeString(path, Json.dumps(spec), StandardCharsets.UTF_8);
        return path;
    }

    @Test
    @SuppressWarnings("unchecked")
    void settingsItCannotFollowAreRefused() throws IOException {
        Map<String, Object> spec = loadSpec();
        List<Object> steps = (List<Object>) asMap(spec.get("pre_tokenizer")).get("pretokenizers");
        asMap(steps.get(steps.size() - 1)).put("use_regex", false);
        Path path = write(spec);
        assertThrows(IllegalArgumentException.class, () -> ByteLevelBpeTokenizer.fromFile(path, null));

        spec = loadSpec();
        asMap(((List<Object>) spec.get("added_tokens")).get(0)).put("single_word", true);
        Path flagged = write(spec);
        IllegalArgumentException wrong = assertThrows(IllegalArgumentException.class,
                                                      () -> ByteLevelBpeTokenizer.fromFile(flagged, null));
        assertTrue(wrong.getMessage().contains("not supported"));

        Object[][] changes = {{"model", "unk_token", "<unk>"}, {"model", "dropout", 0.1},
                              {"model", "ignore_merges", true}, {"model", "continuing_subword_prefix", "##"},
                              {"model", "end_of_word_suffix", "</w>"},
                              {null, "post_processor", Map.of("type", "TemplateProcessing")}, {null, "decoder", null}};
        for (Object[] change : changes) {
            Map<String, Object> changed = loadSpec();
            (change[0] == null ? changed : asMap(changed.get((String) change[0]))).put((String) change[1], change[2]);
            Path file = write(changed);
            wrong = assertThrows(IllegalArgumentException.class, () -> ByteLevelBpeTokenizer.fromFile(file, null));
            assertTrue(wrong.getMessage().contains((String) change[1]), wrong.getMessage());
        }
    }

    @Test
    void theTokenizerOfTheReleaseModelsLoads() throws IOException {
        Map<String, Object> sequence = Map.of("Sequence", Map.of("id", "A", "type_id", 0));
        Map<String, Object> justTheText = new LinkedHashMap<>();
        justTheText.put("type", "TemplateProcessing");
        justTheText.put("single", List.of(sequence));
        justTheText.put("pair", List.of(sequence, Map.of("Sequence", Map.of("id", "B", "type_id", 1))));
        justTheText.put("special_tokens", Map.of());
        Map<String, Object> spec = loadSpec();
        spec.put("post_processor", justTheText);
        Path path = write(spec);
        assertEquals(tokenizer.encode("Pick up 3 boxes"), ByteLevelBpeTokenizer.fromFile(path, null)
            .encode("Pick up 3 boxes"));
        Map<String, Object> withAStartToken = new LinkedHashMap<>(justTheText);
        withAStartToken.put("single", List.of(Map.of("SpecialToken", Map.of("id", "<|im_start|>", "type_id", 0)),
                                              sequence));
        withAStartToken.put("special_tokens", Map.of("<|im_start|>", Map.of("id", "<|im_start|>", "ids", List.of(1),
                                                                             "tokens", List.of("<|im_start|>"))));
        spec.put("post_processor", withAStartToken);
        Path refused = write(spec);
        IllegalArgumentException wrong = assertThrows(IllegalArgumentException.class,
                                                      () -> ByteLevelBpeTokenizer.fromFile(refused, null));
        assertTrue(wrong.getMessage().contains("post_processor"));
    }

    @Test
    void theSavedBpeResultCannotBeChangedByAccident() {
        assertThrows(UnsupportedOperationException.class, () -> tokenizer.bpe(" boxes").add("x"));
        assertEquals(List.of(10155), tokenizer.encode(" boxes"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void charactersOfEveryUnicodeGroupSplitLikePython() {
        List<Object> recorded = (List<Object>) Repo.json("tests/fixtures/java/tokenizer_extra.json");
        assertEquals(400, recorded.size());
        PieceSplitter splitter = new PieceSplitter(true);
        for (Object one : recorded) {
            Map<String, Object> sample = (Map<String, Object>) one;
            String text = (String) sample.get("text");
            String what = sample.get("group") + ": " + text;
            assertEquals(sample.get("pieces"), splitter.split(text), what);
            assertEquals(ints(sample.get("ids")), tokenizer.encode(text), what);
            assertEquals(ints(sample.get("ids_without_digit_step")), likeTransformers.encode(text), what);
            assertEquals(sample.get("decoded"), tokenizer.decode(ints(sample.get("ids"))), what);
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void brokenUtf8IsReplacedWherePythonReplacesIt() {
        List<Object> recorded = (List<Object>) Repo.json("tests/fixtures/java/utf8_replace.json");
        assertTrue(recorded.size() > 300);
        for (Object one : recorded) {
            Map<String, Object> sample = (Map<String, Object>) one;
            byte[] data = HexFormat.of().parseHex((String) sample.get("hex"));
            assertEquals(sample.get("text"), ByteLevelBpeTokenizer.decodeUtf8(data), (String) sample.get("hex"));
        }
    }
}
