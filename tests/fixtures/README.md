# Test fixtures

Reference outputs, recorded once before the 0.2 refactor. The tests use them to prove that the new code gives the
same results as the code and libraries it replaced.

| File | What it holds | Made by |
|---|---|---|
| `smollm2_tokenizer.json` | The tokenizer file of SmolLM2-135M-Instruct, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`. From Hugging Face, Apache-2.0 license. | downloaded |
| `tokenizer_cases.json` | The token numbers for 132 tricky texts (many languages, emoji, digits, special tokens), 200 full prompts, and a hash over all 4,000 messages in `data/` and `gemini/`. Two versions: `raw_ids` from the tokenizers library reading the file as written, `ids` from transformers 5, which drops the file's "split every digit" step. They differ on one tricky text and on none of the messages. | `recorders/record_tokenizer_cases.py` |
| `tiny_llama/` | A tiny random Llama model (4 layers, 32 numbers wide, 96 tokens), with the logits and the greedy answer that Hugging Face transformers computes for it. | `recorders/record_tiny_llama.py` |
| `checker_verdicts.json` | The old Gemini checker's verdict on all 600 Gemini messages: with their own answer, and with another message's answer. | `recorders/record_checker_verdicts.py` (run at commit `3d857d9`) |
| `torch_reference/` | What PyTorch computed before the project dropped it: for the tiny model as dense, loop and moe on one fixed batch, the losses, every gradient, and every weight after two training steps; and how PyTorch rounds 2,000 random numbers to bfloat16. The NumPy engine must give the same. | `recorders/record_torch_reference.py` (run at commit `d89a944`, PyTorch 2.15.0) |

`recorders/fuzz_tokenizer.py` compared our tokenizer with both Hugging Face versions on 20,000 random messy
texts (spaces of many kinds, digits from several alphabets, accents, emoji, special tokens): 0 differences.

The recorders need PyTorch or the `transformers` library. The project itself needs neither, and the tests
never run the recorders.
