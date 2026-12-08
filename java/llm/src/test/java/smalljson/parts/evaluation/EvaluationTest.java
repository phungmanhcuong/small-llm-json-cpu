package smalljson.parts.evaluation;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import smalljson.Repo;
import smalljson.core.Training;
import smalljson.parts.data.PromptFormat;
import smalljson.parts.layers.Init;
import smalljson.parts.model.LanguageModel;
import smalljson.parts.model.ModelConfig;
import smalljson.parts.tokenizer.ByteLevelBpeTokenizer;
import smalljson.support.cli.Evaluate;
import smalljson.support.practicedata.DatasetBuilder;
import smalljson.support.storage.Checkpoint;
import smalljson.support.storage.JsonlFile;
import smalljson.text.Json;

/** Scoring must be strict, and must give the published scores again from the saved answers (Python: test_evaluation). */
class EvaluationTest {
    private static final StrictScorer SCORER = new StrictScorer();
    private static final ByteLevelBpeTokenizer TOKENIZER =
        Checkpoint.readTokenizer(Repo.path("tests/fixtures/smollm2_tokenizer.json"), null);

    @TempDir
    Path tmp;

    private static Map<String, Object> right() {
        Map<String, Object> answer = new LinkedHashMap<>();
        answer.put("action", "pickup");
        answer.put("item", "box");
        answer.put("quantity", 3L);
        answer.put("day", "Monday");
        answer.put("time", "17:30");
        answer.put("place", "Mill Lane");
        answer.put("urgent", true);
        return answer;
    }

    private static String text(Map<String, Object> answer) {
        return Json.compact(answer);
    }

    @Test
    @SuppressWarnings("unchecked")
    void onlyTheWholeAnswerCounts() {
        Map<String, Object> one = right();
        one.put("urgent", 1L);  // 1 is not true
        Map<String, Object> noDay = right();
        noDay.remove("day");
        List<String> outputs = List.of(text(right()), text(one), "Sure! " + text(right()), text(noDay),
                                       text(right()) + "<|im_end|>\nmore text");  // after the end token: ignored
        List<Map<String, Object>> answers = new ArrayList<>();
        for (int i = 0; i < outputs.size(); i++) {
            answers.add(right());
        }
        Map<String, Object> result = SCORER.score(answers, outputs);
        assertEquals(2 / 5.0, result.get("exact"));
        assertEquals(4 / 5.0, result.get("valid_json"));
        assertEquals(3 / 5.0, ((Map<String, Object>) result.get("fields")).get("urgent"));
        assertEquals(3 / 5.0, ((Map<String, Object>) result.get("fields")).get("day"));
    }

    @Test
    void aFieldWrittenTwiceOrNanIsNotValidJson() {
        String twice = text(right()).substring(0, text(right()).length() - 1) + ",\"action\":\"cancel\"}";
        assertNull(SCORER.parse(twice));
        Map<String, Object> one = right();
        one.put("quantity", 1L);
        assertNull(SCORER.parse(text(one).replaceFirst("1", "NaN")));
        assertThrows(IllegalArgumentException.class, () -> SCORER.score(List.of(right(), right()), List.of(text(right()))));
        assertThrows(IllegalArgumentException.class, () -> SCORER.score(List.of(), List.of()));
    }

    @Test
    @SuppressWarnings("unchecked")
    void savedAnswersGiveThePublishedScoresAgain() throws IOException {
        List<Path> folders;
        try (Stream<Path> listing = Files.list(Repo.path("runs"))) {
            folders = listing.filter(Files::isDirectory).sorted().collect(Collectors.toList());
        }
        int checked = 0;
        for (Path folder : folders) {
            Path copy = Files.createDirectory(tmp.resolve(folder.getFileName().toString()));
            try (Stream<Path> files = Files.list(folder)) {
                for (Path file : files.collect(Collectors.toList())) {
                    String name = file.getFileName().toString();
                    if (name.startsWith("predictions_") && name.endsWith(".jsonl")) {
                        Files.copy(file, copy.resolve(name));
                    }
                }
            }
            Map<String, Object> published = (Map<String, Object>) Json.parse(
                Files.readString(folder.resolve("summary_strict.json")));
            Map<String, Object> again = Evaluate.rescore(copy);
            published.remove("rescored_from");
            again.remove("rescored_from");
            assertEquals(Json.dumps(published), Json.dumps(again), folder.getFileName().toString());
            checked++;
        }
        assertTrue(checked >= 11, "only " + checked + " runs");
    }

    private static LanguageModel randomModel(int layers) {
        Init.seed(0);
        ModelConfig config = ModelConfig.builder()
            .hiddenSize(32)
            .intermediateSize(64)
            .numHiddenLayers(layers)
            .numAttentionHeads(4)
            .numKeyValueHeads(2)
            .headDim(8)
            .build();
        LanguageModel model = new LanguageModel(config);
        model.eval();
        return model;
    }

    private Path tests(long seed, int rows) {
        Path file = tmp.resolve("test_tiny.jsonl");
        new JsonlFile(file).write(new DatasetBuilder(seed).makeFiles(rows, 200, 0, 0, true).get("train"));
        return file;
    }

    @Test
    void theEvaluatorAnswersScoresAndSaves() {
        Map<String, Object> result = Evaluate.testFile(randomModel(2), TOKENIZER, List.of(), 2, 6, tests(3, 5), tmp, 0);
        List<Map<String, Object>> saved = new JsonlFile(tmp.resolve("predictions_test_tiny.jsonl")).rows();
        assertEquals(5, result.get("rows"));
        assertEquals(5, saved.size());
        assertEquals(0.0, result.get("exact"));  // a random model gets nothing right
        assertTrue(saved.stream().allMatch(row -> row.get("output") instanceof String));
        assertTrue(saved.stream().allMatch(row -> row.get("finished") instanceof Boolean));
    }

    @Test
    void aShortTrialRunKeepsItsOwnFile() {
        Evaluate.testFile(randomModel(1), TOKENIZER, List.of(), 2, 2, tests(4, 4), tmp, 2);
        assertTrue(Files.exists(tmp.resolve("predictions_test_tiny_first2.jsonl")));
        assertFalse(Files.exists(tmp.resolve("predictions_test_tiny.jsonl")));
    }

    @Test
    void answersSayWhetherTheWriterFinished() {
        int end = TOKENIZER.tokenId("<|im_end|>");
        // in each batch of 2, the first answer ends with the end token; the second runs out of room
        Training.AnswerWriter writer = (prompts, endId, padId, most) -> {
            List<List<Integer>> written = new ArrayList<>();
            for (int i = 0; i < prompts.size(); i++) {
                written.add(i % 2 == 0 ? List.of(90, end) : List.of(90, 91));
            }
            return written;
        };
        List<Boolean> finished = Training.answersFrom(writer, TOKENIZER, List.of("a", "b", "c", "d"), 2, 2).stream()
            .map(Training.WrittenAnswer::finished).collect(Collectors.toList());
        assertEquals(List.of(true, false, true, false), finished);
    }

    @Test
    void theEvaluatorRefusesABatchBelowOneAndANegativeLimitAndWritesInTestMode() {
        IllegalArgumentException wrong = assertThrows(IllegalArgumentException.class,
            () -> Training.answersFrom((prompts, endId, padId, most) -> List.of(), TOKENIZER, List.of("x"), 0, 72));
        assertTrue(wrong.getMessage().contains("batch"));
        wrong = assertThrows(IllegalArgumentException.class,
            () -> Evaluate.testFile(randomModel(1), TOKENIZER, List.of(), 2, 72, tests(4, 4), tmp, -1));
        assertTrue(wrong.getMessage().contains("limit"));
        LanguageModel model = randomModel(1);
        model.train(true);
        Training.answers(model, TOKENIZER, List.of(new PromptFormat().prompt("Pick up 3 boxes")), 2, 2);
        assertFalse(model.isTraining());
    }
}
