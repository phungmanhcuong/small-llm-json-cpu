package smalljson.parts.model;

import smalljson.math.Tensor;
import smalljson.parts.layers.Functions;
import smalljson.parts.layers.Linear;
import smalljson.parts.layers.Parameter;

/**
 * Works on each token alone: widen (two ways), let one way gate the other, narrow again ("SwiGLU"):
 * down_proj(silu(gate_proj(x)) * up_proj(x)).
 */
public final class FeedForward extends TokenPart {
    private final Linear gateProj;
    private final Linear upProj;
    private final Linear downProj;

    public FeedForward(int hiddenSize, int innerSize) {
        this(new Linear(hiddenSize, innerSize), new Linear(hiddenSize, innerSize), new Linear(innerSize, hiddenSize));
    }

    private FeedForward(Linear gate, Linear up, Linear down) {
        gateProj = part("gate_proj", gate);
        upProj = part("up_proj", up);
        downProj = part("down_proj", down);
    }

    public Linear gateProj() {
        return gateProj;
    }

    /** A copy with weights of its own (Python: copy.deepcopy), for the experts of a mixture of experts. */
    public FeedForward copy() {
        FeedForward twin = new FeedForward(copyOf(gateProj), copyOf(upProj), copyOf(downProj));
        twin.train(training);
        return twin;
    }

    /** A Linear with a copy of this one's weight table (given as its table, so no random numbers are drawn). */
    private static Linear copyOf(Linear linear) {
        Parameter weight = linear.weight();
        Parameter copy = new Parameter(weight.data.clone(), weight.shape());
        copy.setRequiresGrad(weight.requiresGrad());
        return new Linear(weight.shape()[1], weight.shape()[0], copy);
    }

    @Override
    public Tensor forward(Tensor x) {
        return downProj.forward(Functions.silu(gateProj.forward(x)).mul(upProj.forward(x)));
    }
}
