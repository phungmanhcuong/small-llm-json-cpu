package smalljson.parts.data;

import java.util.List;

import smalljson.text.PythonText;

/**
 * What the model reads and what it must write: SmolLM2's chat format, a user turn with the request, then the
 * assistant turn, which the model writes. Training and testing both use this class, so they cannot drift.
 */
public final class PromptFormat {
    /** The token that ends a turn; the model writes it when its answer is done. */
    public static final String END = "<|im_end|>";
    /** The most tokens an answer may take when the model writes it: room for any 7-field answer (as in Python). */
    public static final int MAX_ANSWER_TOKENS = 72;
    private static final String BEFORE_MESSAGE = "<|im_start|>user\nTurn this request into JSON: ";
    private static final String AFTER_MESSAGE = "<|im_end|>\n<|im_start|>assistant\n";
    /** The untrained model never saw the short prompt, so for a fair "before" score it gets these instructions. */
    public static final String INSTRUCTIONS =
        "<|im_start|>system\nYou turn delivery requests into JSON with exactly these keys: action (pickup, "
        + "delivery, return or cancel), item (box, envelope, parcel, bag or pallet), quantity (a number), day "
        + "(Monday to Sunday, today or tomorrow), time (24-hour HH:MM), place (the place name), urgent (true or "
        + "false). Reply with the JSON only.<|im_end|>\n";

    public String prompt(String message) {
        return BEFORE_MESSAGE + message + AFTER_MESSAGE;
    }

    /** What the model must write after the prompt: the answer's JSON and the end token. */
    public String target(Answer answer) {
        return answer.toJson() + END;
    }

    /** The prompt for a message, with worked examples before it when there are any (for the untrained model). */
    public String prompt(String message, List<Example> shots) {
        return shots.isEmpty() ? prompt(message) : promptWithExamples(message, shots);
    }

    /** The "before" prompt: instructions, then worked examples, then the message. */
    public String promptWithExamples(String message, List<Example> shots) {
        StringBuilder text = new StringBuilder(INSTRUCTIONS);
        for (Example shot : shots) {
            text.append(prompt(shot.message())).append(target(shot.answer())).append('\n');
        }
        return text.append(prompt(message)).toString();
    }

    /** The text the model wrote before its end token. */
    public String answerPart(String written) {
        int end = written.indexOf(END);
        return PythonText.strip(end < 0 ? written : written.substring(0, end));
    }
}
