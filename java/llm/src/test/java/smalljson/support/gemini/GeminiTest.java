package smalljson.support.gemini;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import smalljson.Main;
import smalljson.Repo;
import smalljson.Sha256;
import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Answer;
import smalljson.parts.data.Example;
import smalljson.support.practicedata.DatasetBuilder;
import smalljson.support.practicedata.Phrasebook;
import smalljson.support.storage.JsonlFile;

/**
 * The Gemini checker, prompts and replies (Python: tests/test_gemini.py). The checker must give the Python checker's
 * exact verdicts, recorded in tests/fixtures/java/checker_cases.json by record_java_checker.py.
 */
class GeminiTest {
    private static final MessageChecker CHECKER = new MessageChecker();

    @TempDir
    Path tmp;

    @SuppressWarnings("unchecked")
    private static Map<String, Object> cases() {
        return (Map<String, Object>) Repo.json("tests/fixtures/java/checker_cases.json");
    }

    /** Compares every verdict and reports the first few that differ, with their messages. */
    private static void assertSameVerdicts(String name, List<String> messages, List<Answer> answers,
                                           List<Object> expected) {
        assertEquals(expected.size(), messages.size(), name);
        List<String> differ = new ArrayList<>();
        for (int i = 0; i < messages.size(); i++) {
            List<String> got = CHECKER.problems(messages.get(i), answers.get(i));
            if (!got.equals(expected.get(i))) {
                differ.add(i + ": Python " + expected.get(i) + ", Java " + got + ": " + messages.get(i));
            }
        }
        assertTrue(differ.isEmpty(), name + ": " + differ.size() + " verdicts differ, first: "
                   + differ.subList(0, Math.min(5, differ.size())));
    }

    @Test
    @SuppressWarnings("unchecked")
    void handCasesGetPythonsVerdicts() {
        List<String> messages = new ArrayList<>();
        List<Answer> answers = new ArrayList<>();
        List<Object> expected = new ArrayList<>();
        for (Object one : (List<Object>) cases().get("hand")) {
            Map<String, Object> hand = (Map<String, Object>) one;
            messages.add((String) hand.get("message"));
            answers.add(Answer.fromMap((Map<String, Object>) hand.get("answer")));
            expected.add(hand.get("problems"));
        }
        assertEquals(268, messages.size());
        assertSameVerdicts("hand", messages, answers, expected);
    }

    @Test
    @SuppressWarnings("unchecked")
    void allGeminiMessagesGetPythonsVerdicts() {
        List<Example> gemini = new JsonlFile(Repo.path("gemini/gemini_train.jsonl")).examples();
        gemini.addAll(new JsonlFile(Repo.path("gemini/gemini_test.jsonl")).examples());
        List<String> messages = new ArrayList<>();
        List<Answer> own = new ArrayList<>();
        for (Example example : gemini) {
            messages.add(example.message());
            own.add(example.answer());
        }
        assertSameVerdicts("gemini_own", messages, own, (List<Object>) cases().get("gemini_own"));
        Map<String, Object> old = (Map<String, Object>) Repo.json("tests/fixtures/checker_verdicts.json");
        List<Answer> wrong = new ArrayList<>();
        for (Object answer : (List<Object>) old.get("wrong_answers")) {
            wrong.add(Answer.fromMap((Map<String, Object>) answer));
        }
        assertSameVerdicts("gemini_wrong", messages, wrong, (List<Object>) cases().get("gemini_wrong"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void codeWrittenMessagesGetPythonsVerdicts() {
        Map<String, List<Example>> files = new DatasetBuilder(20261206).makeFiles();
        List<Example> written = new ArrayList<>(files.get("test_same"));
        written.addAll(files.get("test_new"));
        written.addAll(files.get("train").subList(0, 600));
        List<String> messages = new ArrayList<>();
        List<Answer> own = new ArrayList<>();
        for (Example example : written) {
            messages.add(example.message());
            own.add(example.answer());
        }
        List<Answer> shuffled = new ArrayList<>(own);
        new PythonRandom(11).shuffle(shuffled);
        assertSameVerdicts("data_own", messages, own, (List<Object>) cases().get("data_own"));
        assertSameVerdicts("data_wrong", messages, shuffled, (List<Object>) cases().get("data_wrong"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void timeFormsArePythons() {
        Map<String, Object> recorded = (Map<String, Object>) cases().get("time_forms");
        assertEquals(96, recorded.size());
        for (Map.Entry<String, Object> time : recorded.entrySet()) {
            int hour = Integer.parseInt(time.getKey().substring(0, 2));
            int minute = Integer.parseInt(time.getKey().substring(3));
            List<String> forms = new ArrayList<>(CHECKER.timeForms(hour, minute));
            forms.sort(null);
            assertEquals(time.getValue(), forms, time.getKey());
        }
    }

    @Test
    void promptsAreTheOnesThatWereSent() {
        new GeminiPromptBuilder().write(tmp, 6);
        assertEquals("6f515787cfb2a5958e330c665322f3803ca336d768869cfa72977cfa9265ef5f",
                     Sha256.of(tmp.resolve("answers.jsonl")));
        assertEquals("0049a64f7e905d6f0cce4e1a46592b96b955d7969469b61136c2b0afef996294",
                     Sha256.of(tmp.resolve("prompts/slj_r1_data1_u0.md")));
    }

    /** A message that states every fact plainly. */
    private static String say(Answer answer) {
        String verb = Map.of("pickup", "pick up", "delivery", "deliver", "return", "return", "cancel", "cancel")
            .get(answer.action());
        return "please " + verb + " " + answer.quantity() + " " + Phrasebook.itemWord(answer.item(), answer.quantity())
            + " at " + answer.place() + " " + answer.day() + " at " + answer.time() + (answer.urgent() ? " urgent" : "");
    }

    @SuppressWarnings("unchecked")
    private Map<String, Answer> answersById() {
        Map<String, Answer> answers = new java.util.LinkedHashMap<>();
        for (Map<String, Object> row : new JsonlFile(tmp.resolve("answers.jsonl")).rows()) {
            answers.put((String) row.get("id"), Answer.fromMap((Map<String, Object>) row.get("answer")));
        }
        return answers;
    }

    private Path reply(String text) throws IOException {
        Path reply = tmp.resolve("reply.md");
        Files.writeString(reply, text, StandardCharsets.UTF_8);
        return reply;
    }

    private static List<String> ids(List<Example> examples) {
        List<String> ids = new ArrayList<>();
        for (Example example : examples) {
            ids.add(example.id());
        }
        return ids;
    }

    @Test
    void repliesAreCheckedAndSplit() throws IOException {
        new GeminiPromptBuilder(1206, 2).write(tmp, 2);
        Map<String, Answer> answers = answersById();
        Path reply = reply("```\n"
            + "g1_001\t" + say(answers.get("g1_001")) + "\n"
            + "g1_001\tthis second copy is ignored\n"
            + "g1_002\t" + say(answers.get("g1_002")).replace(answers.get("g1_002").place(), "Nowhere Lane") + "\n"
            + "g2_001\t" + say(answers.get("g2_001")) + "\n"
            + "```\n");
        GeminiReplies.Result result = new GeminiReplies(tmp.resolve("answers.jsonl")).check(List.of(reply), 1);
        assertEquals(List.of("g1_001"), ids(result.kept().get("train")));
        assertEquals(List.of("g2_001"), ids(result.kept().get("test")));
        Map<String, Object> report = result.report();
        assertEquals(3, report.get("lines"));
        assertEquals(2, report.get("kept"));
        assertEquals(1, report.get("missing"));
        assertEquals(1, report.get("dropped"));
        assertEquals(Map.of("place", 1), report.get("failed_checks"));
    }

    @Test
    void aRepeatedReplyMessageIsDropped() throws IOException {
        new GeminiPromptBuilder(1206, 2).write(tmp, 2);
        String text = say(answersById().get("g1_001"));
        Path reply = reply("g1_001\t" + text + "\ng2_001\t" + text.toUpperCase() + ".\n");
        GeminiReplies.Result result = new GeminiReplies(tmp.resolve("answers.jsonl")).check(List.of(reply), 1);
        // the second copy is dropped (it is checked against another answer, so other facts fail too)
        assertEquals(1, ((Map<?, ?>) result.report().get("failed_checks")).get("repeated"));
        assertEquals(1, result.report().get("dropped"));
        assertEquals(1, result.report().get("kept"));
    }

    @Test
    void aDroppedMessageDoesNotBlockALaterOne() throws IOException {
        new GeminiPromptBuilder(1206, 2).write(tmp, 1);
        String text = say(answersById().get("g1_002"));
        Path reply = reply("g1_001\t" + text + "\ng1_002\t" + text + "\n");  // wrong for g1_001, right for g1_002
        GeminiReplies.Result result = new GeminiReplies(tmp.resolve("answers.jsonl")).check(List.of(reply), 1);
        assertEquals(List.of("g1_002"), ids(result.kept().get("train")));
        assertEquals(1, result.report().get("dropped"));
        result = new GeminiReplies(tmp.resolve("answers.jsonl"), null, List.of(text.toUpperCase()))
            .check(List.of(reply), 1);
        assertTrue(result.kept().get("train").isEmpty());
        assertEquals(2, ((Map<?, ?>) result.report().get("failed_checks")).get("repeated"));  // both lines repeat it
    }

    @Test
    void replyIdsMayHaveFourDigits() {
        var match = GeminiReplies.LINE.matcher("g1_1000\tPick up 3 boxes");
        assertTrue(match.lookingAt());
        assertEquals("g1_1000", match.group(1));
    }

    @Test
    void commandLineWritesPromptsAndChecksReplies() throws IOException {
        assertEquals(0, Main.run(new String[] {"gemini-data", "prompts", tmp.toString(), "--sends", "2",
                                               "--per-send", "2"}));
        String text = say(answersById().get("g2_002"));
        Path reply = reply("g2_002\t" + text + "\n");
        Path data = tmp.resolve("data");
        assertEquals(0, Main.run(new String[] {"gemini-data", "check", tmp.toString(), reply.toString(),
                                               "--train-sends", "1", "--data", data.toString()}));
        assertEquals(List.of(text), new JsonlFile(data.resolve("gemini_test.jsonl")).messages());
        assertTrue(new JsonlFile(data.resolve("gemini_train.jsonl")).rows().isEmpty());
        assertEquals(2, Main.run(new String[] {"gemini-data", "neither"}));
    }
}
