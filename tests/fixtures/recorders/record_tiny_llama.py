"""Record a tiny random Llama model and what Hugging Face transformers computes with it.

The project's own model (smalljson/model.py) must give the same logits and the same greedy answer from the same
weights. Needs transformers, which the project itself does not use. Run from the repo root:

    python tests/fixtures/recorders/record_tiny_llama.py tests/fixtures/tiny_llama
"""
import json
import sys
from pathlib import Path

import torch
import transformers

out = Path(sys.argv[1])
torch.manual_seed(0)
config = transformers.LlamaConfig(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                  rms_norm_eps=1e-5, rope_theta=100000.0, tie_word_embeddings=True, hidden_act="silu",
                                  bos_token_id=1, eos_token_id=2, pad_token_id=0)
model = transformers.LlamaForCausalLM(config).eval()
noise = 0.3  # the default start weights are so small that every token gets the same answer; noise makes them differ
with torch.no_grad():
    for weight in model.parameters():
        weight.add_(torch.randn_like(weight) * noise)
ids = torch.tensor([[5, 17, 42, 9, 77, 3, 64, 21, 88, 30, 11, 50], [60, 2, 33, 33, 8, 91, 14, 72, 5, 46, 39, 27]])
with torch.no_grad():
    logits = model(input_ids=ids).logits
    generated = model.generate(ids[:1, :6], max_new_tokens=10, do_sample=False, eos_token_id=None, pad_token_id=0)
model.save_pretrained(out)
(out / "generation_config.json").unlink(missing_ok=True)
expected = {"source": f"transformers {transformers.__version__} LlamaForCausalLM, attention "
                      f"{model.config._attn_implementation}, weight noise {noise}",
            "input_ids": ids.tolist(), "logits": logits.tolist(), "greedy_prompt": ids[:1, :6].tolist(),
            "greedy_output": generated.tolist()}
(out / "expected.json").write_text(json.dumps(expected))
print(out, "greedy:", generated[0].tolist())
