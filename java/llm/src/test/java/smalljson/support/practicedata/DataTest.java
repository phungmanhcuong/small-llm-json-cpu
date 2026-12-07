package smalljson.support.practicedata;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import smalljson.Repo;
import smalljson.Sha256;
import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Answer;
import smalljson.parts.data.Example;
import smalljson.parts.data.Task;
import smalljson.support.storage.JsonlFile;

/** The practice data (Python: tests/test_data.py). */
class DataTest {
    /** SHA-256 of the files the Python version ships, from tests/test_data.py. Java must make the same bytes. */
    static final Map<String, String> SHIPPED = Map.of(
        "train", "e594a4bec1867a8db345ce2f314d4c3004104cb614810faf7e999e211b374647",
        "test_same", "026033fc8c84f8c0d196f458958f700a27ac0f84d1f89b473acebe48e87df572",
        "test_new", "dd4b076a16d590d39f9a0d1005bdca16c0574a9e6c85627da373d60eead9c190",
        "v2_train", "fe55eacefd1af6549a79ff8ce65bc5672490c008e3e191f0c7e7ea510c03d579");

    @TempDir
    Path tmp;

    private String fileHash(List<Example> examples, String name) {
        Path path = tmp.resolve(name + ".jsonl");
        new JsonlFile(path).write(examples);
        return Sha256.of(path);
    }

    private static List<String> messages(List<Example> examples) {
        List<String> messages = new ArrayList<>();
        for (Example example : examples) {
            messages.add(example.message());
        }
        return messages;
    }

    @Test
    void timePhrasesSayTheRightTime() {
        assertTrue(Phrasebook.timePhrases(17, 30).containsAll(
            List.of("17:30", "5:30 pm", "5:30pm", "half past 5 in the evening")));
        assertTrue(Phrasebook.timePhrases(12, 0).containsAll(List.of("noon", "midday", "12 pm")));
        assertTrue(Phrasebook.timePhrases(16, 45).contains("quarter to 5 in the evening"));
        assertTrue(Phrasebook.timePhrases(9, 15).contains("quarter past 9 in the morning"));
        assertFalse(Phrasebook.timePhrases(11, 45).stream().anyMatch(p -> p.startsWith("quarter to 12")));
        assertTrue(Phrasebook.timePhrases(8, 0).contains("8 o'clock in the morning"));
    }

    @Test
    void quantityPhrases() {
        assertEquals(List.of("12", "twelve", "a dozen"), Phrasebook.quantityPhrases(12));
        assertEquals(List.of("1", "one", "a", "a single"), Phrasebook.quantityPhrases(1));
    }

    @Test
    void shippedFilesHaveTheirRecordedBytes() {
        Map<String, List<Example>> files = new DatasetBuilder(20261206).makeFiles();
        for (String name : List.of("train", "test_same", "test_new")) {
            assertEquals(SHIPPED.get(name), fileHash(files.get(name), name), name);
        }
        List<String> avoid = new ArrayList<>(messages(files.get("test_same")));
        avoid.addAll(messages(files.get("test_new")));
        avoid.addAll(new JsonlFile(Repo.path("gemini/gemini_test.jsonl")).messages());
        Map<String, List<Example>> v2 = new DatasetBuilder(20261207, avoid).makeFiles(3000, 200, 0.5, 0.2, true);
        assertEquals(List.of("train"), new ArrayList<>(v2.keySet()));
        assertEquals(SHIPPED.get("v2_train"), fileHash(v2.get("train"), "v2_train"));
    }

    @Test
    void filesSayTheirAnswersAndKeepTestsApart() {
        Map<String, List<Example>> files = new DatasetBuilder(20261206).makeFiles(300, 60, 0.0, 0.0, false);
        List<String> all = new ArrayList<>();
        for (List<Example> examples : files.values()) {
            for (Example example : examples) {
                all.add(example.message());
                assertTrue(example.message().toLowerCase().contains(example.answer().place().toLowerCase()));
                assertEquals(Task.FIELDS, new ArrayList<>(example.answer().toMap().keySet()));
            }
        }
        assertEquals(all.size(), new HashSet<>(all).size(), "a message appears twice");
        for (Example example : files.get("train")) {
            assertFalse(PlacesAndPatterns.NEW_PLACES.contains(example.answer().place()));
        }
        for (Example example : files.get("test_new")) {
            assertTrue(PlacesAndPatterns.NEW_PLACES.contains(example.answer().place()));
        }
        for (Example example : files.get("test_same")) {
            assertTrue(PlacesAndPatterns.TRAIN_PLACES.contains(example.answer().place()));
        }
        for (String marker : List.of("Booking request", "Note for the driver", "ideally", "Just checking")) {
            for (Example example : files.get("train")) {  // these are in the new patterns only
                assertFalse(example.message().toLowerCase().contains(marker.toLowerCase()));
            }
        }
    }

    @Test
    void variedTrainingDataNeverHoldsATestMessage() {
        Map<String, List<Example>> base = new DatasetBuilder(20261206).makeFiles(300, 60, 0.0, 0.0, false);
        List<String> tests = new ArrayList<>(messages(base.get("test_same")));
        tests.addAll(messages(base.get("test_new")));
        List<Example> rows = new DatasetBuilder(7, tests).makeFiles(400, 200, 0.5, 0.2, true).get("train");
        Set<String> testKeys = new HashSet<>();
        for (String message : tests) {
            testKeys.add(DatasetBuilder.sameText(message));
        }
        int madeUp = 0;
        int quarterTo = 0;
        for (Example example : rows) {
            assertFalse(testKeys.contains(DatasetBuilder.sameText(example.message())));
            assertFalse(PlacesAndPatterns.NEW_PLACES.contains(example.answer().place()));
            madeUp += PlacesAndPatterns.TRAIN_PLACES.contains(example.answer().place()) ? 0 : 1;
            quarterTo += example.message().toLowerCase().contains("quarter to") ? 1 : 0;
        }
        double share = madeUp / (double) rows.size();
        assertTrue(share > 0.35 && share < 0.65, "made-up place share " + share);
        assertTrue(quarterTo / (double) rows.size() > 0.15);
    }

    @Test
    void quarterToNeedsATimeThatCanBeSaidThatWay() {
        Answer answer = new Answer("pickup", "box", 3, "Monday", "14:00", "Mill Lane", false);
        IllegalArgumentException wrong = assertThrows(IllegalArgumentException.class,
            () -> new MessageWriter(PlacesAndPatterns.TRAIN_PATTERNS).write(new PythonRandom(0), answer, true));
        assertTrue(wrong.getMessage().contains("quarter to"));
    }

    @Test
    void quarterTo12IsNeverUsedAtEitherEndOfTheDay() {
        for (int hour : new int[] {11, 23}) {
            assertFalse(Phrasebook.timePhrases(hour, 45).stream().anyMatch(p -> p.contains("quarter to")));
        }
        assertEquals(List.of(8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19), AnswerSampler.QUARTER_TO_HOURS);
    }

    @Test
    void aFileThatCannotBeFilledStopsWithAnError() {
        MessageWriter sameMessage = new MessageWriter(List.of()) {  // always writes the same message
            @Override
            public String write(PythonRandom rng, Answer answer, boolean quarterTo) {
                return "Pick up 3 boxes.";
            }
        };
        IllegalStateException wrong = assertThrows(IllegalStateException.class,
            () -> new DatasetBuilder(0).build(2, new AnswerSampler(PlacesAndPatterns.TRAIN_PLACES), sameMessage));
        assertTrue(wrong.getMessage().contains("different messages"));
    }

    @Test
    void readsBackWhatItWrote() {
        List<Example> examples = new DatasetBuilder(1).makeFiles(20, 5, 0.0, 0.0, false).get("test_new");
        Path path = tmp.resolve("round.jsonl");
        new JsonlFile(path).write(examples);
        assertEquals(examples, new JsonlFile(path).examples());
    }
}
