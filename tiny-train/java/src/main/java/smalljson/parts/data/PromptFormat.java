package smalljson.parts.data;

/**
 * What the model reads and what it must write: SmolLM2's chat format, a user turn with the request, then the
 * assistant turn, which the model writes. Training and testing (in the full version) both use this class, so they
 * cannot drift.
 */
public final class PromptFormat {
    /** The token that ends a turn; the model writes it when its answer is done. */
    public static final String END = "<|im_end|>";
    private static final String BEFORE_MESSAGE = "<|im_start|>user\nTurn this request into JSON: ";
    private static final String AFTER_MESSAGE = "<|im_end|>\n<|im_start|>assistant\n";

    public String prompt(String message) {
        return BEFORE_MESSAGE + message + AFTER_MESSAGE;
    }

    /** What the model must write after the prompt: the answer's JSON and the end token. */
    public String target(Answer answer) {
        return answer.toJson() + END;
    }
}
