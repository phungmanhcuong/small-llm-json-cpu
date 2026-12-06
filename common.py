"""What the model sees. Training and testing both use this file, so they cannot drift apart."""
import json

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
END = "<|im_end|>"
FIELDS = ["action", "item", "quantity", "day", "time", "place", "urgent"]

# The short prompt the model is trained on.
PROMPT = "<|im_start|>user\nTurn this request into JSON: {message}<|im_end|>\n<|im_start|>assistant\n"

# The untrained model never saw that prompt, so for a fair "before" score it gets instructions.
INSTRUCTIONS = (
    "<|im_start|>system\nYou turn delivery requests into JSON with exactly these keys: action (pickup, "
    "delivery, return or cancel), item (box, envelope, parcel, bag or pallet), quantity (a number), day "
    "(Monday to Sunday, today or tomorrow), time (24-hour HH:MM), place (the place name), urgent (true or "
    "false). Reply with the JSON only.<|im_end|>\n"
)


def answer_text(answer):
    return json.dumps(answer, separators=(",", ":"))


def read(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream]
