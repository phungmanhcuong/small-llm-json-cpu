"""What the model reads and what it must write. Training and testing (in the full version) both use this class, so
they cannot drift."""


class PromptFormat:
    """SmolLM2's chat format: a user turn with the request, then the assistant turn, which the model writes."""

    END = "<|im_end|>"  # the token that ends a turn; the model writes it when its answer is done
    TEMPLATE = "<|im_start|>user\nTurn this request into JSON: {message}<|im_end|>\n<|im_start|>assistant\n"

    def prompt(self, message):
        """What the model reads."""
        return self.TEMPLATE.format(message=message)

    def target(self, answer):
        """What the model must write after the prompt: the answer's JSON and the end token."""
        return answer.to_json() + self.END
