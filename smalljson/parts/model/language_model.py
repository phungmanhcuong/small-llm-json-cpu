"""LanguageModel: the whole model's weights. core/model.py runs them."""
from smalljson.parts.layers import Linear, Module
from smalljson.parts.model.backbone import Backbone


class LanguageModel(Module):
    """The weights of the whole model: the backbone (embeddings, layers, final norm) and the output layer.
    core/model.py has what the model does with them: hidden_states, scores and write.

    The output layer (lm_head) gives a score to each of the 49,152 tokens. With tied weights it reuses the
    embedding table: a token's score is how well the last layer's numbers match that token's row."""

    def __init__(self, config):
        self.config = config
        self.model = Backbone.build(config)  # named "model" because Hugging Face's weight names start "model."
        shared = self.model.embed_tokens.weight if config.tie_word_embeddings else None
        self.lm_head = Linear(config.hidden_size, config.vocab_size, shared_weight=shared)

    def weights_to_train(self, top_layers=0):
        """The weights that training moves: every weight (top_layers 0), or only the top `top_layers` layers and the
        final norm. With top_layers above 0 everything else stays frozen: the embedding table, the output layer
        (tied or not) and the lower layers. For the dense kind only (TrainingSettings.check)."""
        if not 0 <= top_layers <= len(self.model.layers):
            raise ValueError(f"train_layers must be from 0 (every weight) to {len(self.model.layers)}")
        for weight in self.parameters():
            weight.requires_grad = top_layers == 0
        if top_layers:
            for part in [*self.model.layers[-top_layers:], self.model.norm]:
                for weight in part.parameters():
                    weight.requires_grad = True
        return [w for w in self.parameters() if w.requires_grad]
