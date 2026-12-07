package smalljson.parts.data;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

/** The prompt text and the answer text (Python: parts/data/prompt.py and parts/data/task.py). */
class PromptFormatTest {
    @Test
    void anAnswerSurvivesTheTripThroughAMap() {  // toMap() keeps the quantity as an Integer; JSON gives a Long
        Answer answer = new Answer("pickup", "box", 2, "today", "09:00", "North Gate", false);
        assertEquals(answer, Answer.fromMap(answer.toMap()));
        assertThrows(IllegalArgumentException.class, () -> Example.fromMap(Map.of("answer", answer.toMap())));
    }

    private final PromptFormat format = new PromptFormat();
    private final Answer answer = new Answer("pickup", "box", 3, "Monday", "09:15", "Mill Lane", true);

    @Test
    void promptAndTargetAreSmolLm2ChatTurns() {
        assertEquals("<|im_start|>user\nTurn this request into JSON: Pick up 3 boxes<|im_end|>\n"
                     + "<|im_start|>assistant\n", format.prompt("Pick up 3 boxes"));
        assertEquals("{\"action\":\"pickup\",\"item\":\"box\",\"quantity\":3,\"day\":\"Monday\",\"time\":\"09:15\","
                     + "\"place\":\"Mill Lane\",\"urgent\":true}<|im_end|>", format.target(answer));
    }

    @Test
    void answerPartIsTheTextBeforeTheEndToken() {
        assertEquals("{\"a\":1}", format.answerPart("  {\"a\":1} <|im_end|>more<|im_end|>"));
        assertEquals("no end", format.answerPart("no end\n"));
        assertEquals("x", format.answerPart(" x　"));  // Python's strip() removes these spaces too
    }

    @Test
    void promptWithExamplesStartsWithTheInstructions() {
        String text = format.promptWithExamples("Bring 2 bags", List.of(new Example("Pick up 3 boxes", answer)));
        assertEquals(PromptFormat.INSTRUCTIONS + format.prompt("Pick up 3 boxes") + format.target(answer) + "\n"
                     + format.prompt("Bring 2 bags"), text);
    }
}
