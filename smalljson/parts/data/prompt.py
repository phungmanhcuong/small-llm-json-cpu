"""What the model reads and what it must write. Training and testing both use this class, so they cannot drift."""


class PromptFormat:
    """SmolLM2's chat format: a user turn with the request, then the assistant turn, which the model writes."""

    END = "<|im_end|>"  # the token that ends a turn; the model writes it when its answer is done
    TEMPLATE = "<|im_start|>user\nTurn this request into JSON: {message}<|im_end|>\n<|im_start|>assistant\n"
    # The untrained model never saw that short prompt, so for a fair "before" score it gets these instructions.
    INSTRUCTIONS = (
        "<|im_start|>system\nYou turn delivery requests into JSON with exactly these keys: action (pickup, "
        "delivery, return or cancel), item (box, envelope, parcel, bag or pallet), quantity (a number), day "
        "(Monday to Sunday, today or tomorrow), time (24-hour HH:MM), place (the place name), urgent (true or "
        "false). Reply with the JSON only.<|im_end|>\n"
    )

    def prompt(self, message, shots=()):
        """What the model reads. With worked examples (shots), the "before" prompt for the untrained model."""
        if shots:
            return self.prompt_with_examples(message, shots)
        return self.TEMPLATE.format(message=message)

    def target(self, answer):
        """What the model must write after the prompt: the answer's JSON and the end token."""
        return answer.to_json() + self.END

    def prompt_with_examples(self, message, shots):
        """The "before" prompt: instructions, then worked examples, then the message."""
        examples = "".join(self.prompt(shot.message) + self.target(shot.answer) + "\n" for shot in shots)
        return self.INSTRUCTIONS + examples + self.prompt(message)

    def answer_part(self, written):
        """The text the model wrote before its end token."""
        return written.split(self.END)[0].strip()
