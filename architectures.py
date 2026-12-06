"""Three versions of the same pretrained model: dense, looped and mixture-of-experts (MoE).

dense  the model as it comes: 30 different layers, each run once.
loop   keep all 30 layers, then run the top 15 a second time with the same weights. Each extra pass is
       scaled by a learned gate that starts at 0, so the looped model starts with exactly the dense
       model's answers and learns how much the extra depth should count. (A first design kept every
       second layer and ran that stack twice. It scrambled what the model knew: 0% right after 7 minutes.)
moe    in every second layer, the feed-forward block becomes 4 copies (experts) and a small router sends
       each token to 2 of them. The two choices get weights that add up to 1, and the copies start equal,
       so the MoE model starts with exactly the dense model's answers ("sparse upcycling").

save_model() and load_model() store any of the three, so train.py, evaluate.py and try_model.py
work the same way for all of them.
"""
import copy
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM

DEFAULTS = {"dense": {}, "loop": {"loops": 2, "start": None}, "moe": {"experts": 4, "topk": 2, "every": 2}}
# loop "start": the first layer that runs again (None = the top half: 15 of 30 layers run twice)


class Pass(nn.Module):
    """One pass through a layer that is shared with other passes.

    The weights are shared. Only the slot in the generation cache differs, so that each pass keeps
    its own keys and values while the model writes an answer token by token.
    """

    def __init__(self, layer, slot):
        super().__init__()
        self.layer = layer
        self.slot = slot

    def forward(self, *args, **kwargs):
        self.layer.self_attn.layer_idx = self.slot
        return self.layer(*args, **kwargs)


class GatedPass(Pass):
    """An extra pass through a shared layer. Its change to the hidden state is multiplied by a learned gate
    that starts at 0: at the start the pass changes nothing, and training decides how much it counts."""

    def __init__(self, layer, slot):
        super().__init__(layer, slot)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, hidden_states, *args, **kwargs):
        out = super().forward(hidden_states, *args, **kwargs)
        return hidden_states + self.gate * (out - hidden_states)


class MoEFeedForward(nn.Module):
    """`experts` copies of a feed-forward block and a router that picks `topk` of them per token."""

    def __init__(self, block, experts, topk):
        super().__init__()
        self.experts = nn.ModuleList(copy.deepcopy(block) for _ in range(experts))
        self.router = nn.Linear(block.gate_proj.in_features, experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)  # random, so tokens spread over the experts
        self.topk = topk
        self.aux = None
        self.token_mask = None  # set by the trainer: which positions are real tokens, not padding

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        real = self.token_mask
        if real is not None and real.numel() == flat.shape[0]:
            out = torch.zeros_like(flat)  # padding positions get no expert: nothing reads them
            out[real] = self.route(flat[real])
            return out.reshape(x.shape)
        return self.route(flat).reshape(x.shape)

    def route(self, flat):
        probs = F.softmax(self.router(flat).float(), dim=-1)
        top, chosen = probs.topk(self.topk, dim=-1)
        weights = (top / top.sum(-1, keepdim=True)).to(flat.dtype)  # the chosen experts' weights add up to 1
        out = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            picked = chosen == index
            rows = picked.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel():  # each expert runs only on the tokens sent to it
                weight = (weights * picked).sum(-1)[rows].unsqueeze(-1)
                out.index_add_(0, rows, expert(flat[rows]) * weight)
        # Load-balancing loss (Switch Transformer): smallest when every expert gets an equal share.
        share = F.one_hot(chosen, len(self.experts)).float().sum((0, 1)) / (flat.shape[0] * self.topk)
        self.aux = len(self.experts) * (share * probs.mean(0)).sum()
        return out


def transform(model, arch):
    """Turn the dense model into the version that `arch` names. Changes the model in place."""
    kind = arch["arch"]
    layers = model.model.layers
    if kind == "loop":
        start = arch["start"] if arch.get("start") is not None else len(layers) // 2
        passes = [Pass(layer, slot) for slot, layer in enumerate(layers)]
        for _ in range(arch["loops"] - 1):
            for layer in list(layers)[start:]:
                passes.append(GatedPass(layer, len(passes)))  # each pass gets its own cache slot
        model.config.base_layers = len(layers)  # save_model stores the original layer count
        model.model.layers = nn.ModuleList(passes)
        model.config.num_hidden_layers = len(passes)
    elif kind == "moe":
        for index, layer in enumerate(layers):
            if (index + 1) % arch["every"] == 0:
                layer.mlp = MoEFeedForward(layer.mlp, arch["experts"], arch["topk"])
    elif kind != "dense":
        raise ValueError(f"unknown architecture {kind!r}")
    return model


def mark_real_tokens(model, mask):
    """Tell the MoE blocks which positions are real tokens (mask 1) for the next forward pass; None clears it."""
    for module in model.modules():
        if isinstance(module, MoEFeedForward):
            module.token_mask = None if mask is None else mask.reshape(-1).bool()


def balance_loss(model):
    """Mean load-balancing loss over the MoE blocks of the last forward pass (0 for dense and loop)."""
    values = [m.aux for m in model.modules() if isinstance(m, MoEFeedForward) and m.aux is not None]
    return torch.stack(values).mean() if values else torch.zeros(())


def unique_weights(model):
    """State dict with every shared tensor once (looped layers and tied embeddings share tensors)."""
    kept, seen = {}, set()
    for name, tensor in model.state_dict().items():
        key = (tensor.data_ptr(), tuple(tensor.shape))
        if key not in seen:
            seen.add(key)
            kept[name] = tensor
    return kept


def save_model(model, tokenizer, folder, arch):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if arch["arch"] == "dense":
        model.save_pretrained(folder)
    else:
        config = copy.deepcopy(model.config)
        config.num_hidden_layers = getattr(model.config, "base_layers", config.num_hidden_layers)
        config.save_pretrained(folder)
        save_file({k: v.contiguous() for k, v in unique_weights(model).items()}, str(folder / "model.safetensors"))
    tokenizer.save_pretrained(folder)
    (folder / "arch.json").write_text(json.dumps(arch, indent=1) + "\n")


def load_model(source):
    """Load a model saved by save_model, or a plain Hugging Face model (the untrained one)."""
    arch_file = Path(source) / "arch.json"
    arch = json.loads(arch_file.read_text()) if arch_file.exists() else {"arch": "dense"}
    if arch["arch"] == "dense":
        return AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32)
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(source)).float()
    transform(model, arch)
    state = {k: v.float() for k, v in load_file(str(Path(source) / "model.safetensors")).items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected = set(unique_weights(model))
    if unexpected or set(missing) & expected:
        raise ValueError(f"{source}: weights do not fit the {arch['arch']} model "
                         f"(missing {sorted(set(missing) & expected)[:3]}, unexpected {unexpected[:3]})")
    model.tie_weights()
    return model.eval()


def describe(model):
    unique = sum(t.numel() for t in unique_weights(model).values() if t.is_floating_point())
    return f"{unique:,} weights"
