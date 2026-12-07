"""Saving and loading a model of any kind.

A model folder holds:
    config.json        the sizes (Hugging Face's format)
    model.safetensors  the weights; a weight shared by two parts is stored once
    tokenizer.json     the tokenizer
    arch.json          the kind, for example {"arch": "moe", "experts": 4, "topk": 2, "every": 2}
A folder without arch.json is a dense model, such as the downloaded base model.
"""
import json
import shutil
from pathlib import Path

import numpy as np

from smalljson.parts.kinds import Dense, ModelKind
from smalljson.parts.layers.init import no_random_weights
from smalljson.parts.model import LanguageModel, ModelConfig
from smalljson.parts.tokenizer.tokenizer import ByteLevelBPETokenizer
from smalljson.support.weights import SafetensorsFile


class Checkpoint:
    """One model folder. It reads folders saved by smalljson 0.2, by smalljson 0.1 (the v0.1.0 release models)
    and by Hugging Face."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def kind(self):
        path = self.folder / "arch.json"
        return ModelKind.from_dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else Dense()

    def tokenizer(self, split_digits=None):
        return read_tokenizer(self.folder / "tokenizer.json", split_digits)

    def load(self):
        """Returns the model (32-bit numbers, in test mode) and its kind."""
        config = read_config(self.folder / "config.json")
        kind = self.kind()
        with no_random_weights():  # every weight is read from the file below
            model = LanguageModel(config)
            kind.apply(model)
        weights = SafetensorsFile(self.folder / "model.safetensors").read()
        weights = {name: np.asarray(values, dtype=np.float32) for name, values in self.upgrade(weights).items()}
        missing, unexpected = model.load_state_dict(weights)
        # With tied weights the output layer IS the embedding table (one table, two names), so the file stores it
        # once, and loading the embedding table fills both.
        if config.tie_word_embeddings:
            assert model.lm_head.weight is model.model.embed_tokens.weight
        # A tied table is stored under one of its two names: SmolLM2 keeps model.embed_tokens.weight, other savers
        # keep lm_head.weight. Either is fine, as long as the other one is the only name missing.
        names = {"lm_head.weight", "model.embed_tokens.weight"}
        if config.tie_word_embeddings and len(names & set(missing)) == 1:
            missing = set(missing) - names
        missing = set(missing)
        if missing or unexpected:
            raise ValueError(f"{self.folder}: the weights do not fit a {kind.name} model "
                             f"(missing {sorted(missing)[:3]}, unexpected {sorted(unexpected)[:3]})")
        return model.eval(), kind

    def save(self, model, kind, tokenizer_file=None, half=False):
        """half=True stores 16-bit weights (bfloat16), which halves the file: the release models are stored this
        way. tokenizer_file is copied into the folder, unless it is None or already there."""
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "config.json").write_text(json.dumps(model.config.to_dict(), indent=1) + "\n", encoding="utf-8")
        tied = model.config.tie_word_embeddings
        weights = {name: values for name, values in model.state_dict().items()
                   if not (tied and name == "lm_head.weight")}  # the tied output layer is the embedding table
        SafetensorsFile(self.folder / "model.safetensors").write(weights, bfloat16=half)
        if tokenizer_file and Path(tokenizer_file).resolve() != (self.folder / "tokenizer.json").resolve():
            shutil.copyfile(tokenizer_file, self.folder / "tokenizer.json")
        (self.folder / "arch.json").write_text(json.dumps(kind.to_dict(), indent=1) + "\n", encoding="utf-8")

    @staticmethod
    def upgrade(weights):
        """Weight names from smalljson 0.1. Its looped model wrapped every layer ("model.layers.3.layer.mlp...")
        and kept its 15 gates as layers 30 to 44 ("model.layers.30.gate")."""
        if not any(".layer." in name for name in weights):
            return weights
        first_extra = 1 + max(int(name.split(".")[2]) for name in weights if ".layer." in name)
        renamed = {}
        for name, tensor in weights.items():
            parts = name.split(".")
            if parts[:2] == ["model", "layers"] and parts[3:] == ["gate"]:
                renamed[f"model.extra_passes.{int(parts[2]) - first_extra}.gate"] = tensor
            else:
                renamed[name.replace(".layer.", ".", 1)] = tensor
        return renamed


def read_tokenizer(path, split_digits=None):
    """The tokenizer of a tokenizer.json file (split_digits: see ByteLevelBPETokenizer.from_spec)."""
    return ByteLevelBPETokenizer.from_spec(json.loads(Path(path).read_text(encoding="utf-8")), split_digits, path)


def read_config(path):
    """The model sizes of a config.json file."""
    return ModelConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), path)
