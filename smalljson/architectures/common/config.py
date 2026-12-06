"""The model's sizes, and reading them from a Hugging Face config.json."""
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

# What Hugging Face's LlamaConfig uses when a setting is missing from config.json.
LLAMA_DEFAULTS = {"vocab_size": 32000, "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
                  "num_attention_heads": 32, "rms_norm_eps": 1e-6, "max_position_embeddings": 2048,
                  "tie_word_embeddings": False}


@dataclass
class ModelConfig:
    """The model's sizes. The defaults are SmolLM2-135M's. (Reading a config.json is different: like Hugging Face,
    from_file fills any setting the file leaves out with Llama's own default.)"""

    vocab_size: int = 49152  # how many different tokens exist
    hidden_size: int = 576  # numbers per token between the layers
    intermediate_size: int = 1536  # width inside the feed-forward part
    num_hidden_layers: int = 30
    num_attention_heads: int = 9  # query heads
    num_key_value_heads: int = 3  # key/value heads; each one is shared by 3 query heads ("grouped-query attention")
    head_dim: int = 64  # numbers per head
    rms_norm_eps: float = 1e-5
    rope_theta: float = 100000.0  # sets how fast the rotary angles turn
    max_position_embeddings: int = 8192
    tie_word_embeddings: bool = True  # the output layer reuses the input embeddings

    @classmethod
    def from_file(cls, path):
        """Settings missing from the file get the defaults of Hugging Face's Llama, not SmolLM2's."""
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        for key, value in LLAMA_DEFAULTS.items():
            if values.get(key) is None:
                values[key] = value
        rope = values.get("rope_parameters") or {}
        scaling = values.get("rope_scaling") or {}
        unsupported = (values.get("model_type") not in (None, "llama")  # Qwen2, for one, has biases it never names
                       or (scaling.get("rope_type") or scaling.get("type") or "default") != "default"
                       or (rope.get("rope_type") or "default") != "default"
                       or (values.get("hidden_act") or "silu") != "silu"
                       or values.get("attention_bias") or values.get("mlp_bias"))
        if unsupported:
            raise ValueError(f"{path}: this model uses settings that smalljson's Llama does not support")
        if values.get("rope_theta") is None:  # newer files keep it under rope_parameters; Llama's default is 10,000
            values["rope_theta"] = rope.get("rope_theta") or 10000.0
        if values.get("head_dim") is None:
            values["head_dim"] = values["hidden_size"] // values["num_attention_heads"]
        if values.get("num_key_value_heads") is None:  # older Llama files: one key/value head per query head
            values["num_key_value_heads"] = values["num_attention_heads"]
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in known})

    def save(self, path):
        """Hugging Face's format, so a saved dense model also loads in the transformers library."""
        data = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_act": "silu", **asdict(self)}
        Path(path).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
