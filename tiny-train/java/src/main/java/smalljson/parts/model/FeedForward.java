package smalljson.parts.model;

import smalljson.math.Tensor;
import smalljson.parts.layers.Functions;
import smalljson.parts.layers.Linear;
import smalljson.parts.layers.Module;

/**
 * Works on each token alone: widen (two ways), let one way gate the other, narrow again ("SwiGLU"):
 * down_proj(silu(gate_proj(x)) * up_proj(x)).
 */
public final class FeedForward extends Module {
    private final Linear gateProj;
    private final Linear upProj;
    private final Linear downProj;

    public FeedForward(int hiddenSize, int innerSize) {
        gateProj = part("gate_proj", new Linear(hiddenSize, innerSize));
        upProj = part("up_proj", new Linear(hiddenSize, innerSize));
        downProj = part("down_proj", new Linear(innerSize, hiddenSize));
    }

    public Tensor forward(Tensor x) {
        return downProj.forward(Functions.silu(gateProj.forward(x)).mul(upProj.forward(x)));
    }
}
