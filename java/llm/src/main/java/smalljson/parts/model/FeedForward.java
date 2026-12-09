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
    private Linear gateProj;
    private Linear upProj;
    private Linear downProj;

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
    /** The linear layer of a name ("gate_proj", "up_proj" or "down_proj"). */
    public Linear projection(String name) {
        return switch (name) {
            case "gate_proj" -> gateProj;
            case "up_proj" -> upProj;
            case "down_proj" -> downProj;
            default -> throw new IllegalArgumentException("no projection " + name);
        };
    }

    /** Replaces a linear layer (the dynconv kind adds a convolution after it); its name stays. */
    public void setProjection(String name, Linear replacement) {
        switch (name) {
            case "gate_proj" -> gateProj = part(name, replacement);
            case "up_proj" -> upProj = part(name, replacement);
            case "down_proj" -> downProj = part(name, replacement);
            default -> throw new IllegalArgumentException("no projection " + name);
        }
    }

    public FeedForward copy() {
        FeedForward twin = new FeedForward(copyOf(gateProj), copyOf(upProj), copyOf(downProj));
        twin.train(training);
        return twin;
    }

    /** A Linear with a copy of this one's weight table (given as its table, so no random numbers are drawn). */
    private static Linear copyOf(Linear linear) {
        Parameter weight = linear.weight();
        Parameter copy = new Parameter(weight.data().clone(), weight.shape());
        copy.setRequiresGrad(weight.requiresGrad());
        return new Linear(weight.dim(1), weight.dim(0), copy);
    }

    @Override
    public Tensor forward(Tensor x) {
        return downProj.forward(Functions.silu(gateProj.forward(x)).mul(upProj.forward(x)));
    }
}
