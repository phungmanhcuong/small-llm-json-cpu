package smalljson.parts.model;

import smalljson.math.Tensor;
import smalljson.parts.layers.Module;

/** A part that works on each token alone: the feed-forward part, or the mixture of experts that replaces it. */
public abstract class TokenPart extends Module {
    public abstract Tensor forward(Tensor x);
}
