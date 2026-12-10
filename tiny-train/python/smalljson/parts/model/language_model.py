"""LanguageModel: the whole model's weights. core/model.py runs them."""
from smalljson.parts.layers import Linear, Module
from smalljson.parts.model.backbone import Backbone


class LanguageModel(Module):
    """The weights of the whole model: the backbone (embeddings, layers, final norm) and the output layer.
    core/model.py has what the model does with them: hidden_states and scores.

    The output layer (lm_head) gives a score to each of the 49,152 tokens. With tied weights it reuses the
    embedding table: a token's score is how well the last layer's numbers match that token's row."""

    def __init__(self, config):
        self.config = config
        self.model = Backbone.build(config)  # named "model" because Hugging Face's weight names start "model."
        shared = self.model.embed_tokens.weight if config.tie_word_embeddings else None
        self.lm_head = Linear(config.hidden_size, config.vocab_size, shared_weight=shared)

    def weights_to_train(self):
        """The weights that training moves: every weight, each once (the tied table has two names)."""
        for weight in self.parameters():
            weight.requires_grad = True
        return [w for w in self.parameters() if w.requires_grad]
