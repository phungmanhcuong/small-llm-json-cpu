package smalljson.parts.layers;

import smalljson.math.Tensor;

/**
 * A weight table from {@code inputs} numbers to {@code outputs} numbers: each output is a weighted sum of all the
 * inputs. It starts with random weights between -1/sqrt(inputs) and 1/sqrt(inputs), as in PyTorch, unless it is given
 * a weight table to share (the tied output layer shares the embedding table). Llama's tables have no extra "bias"
 * numbers, so this one has none either. The table is stored as [outputs, inputs], as in PyTorch.
 */
public final class Linear extends Module {
    private Parameter weight;

    public Linear(int inputs, int outputs, Parameter sharedWeight) {
        if (sharedWeight != null) {
            weight = weight("weight", sharedWeight);
        } else {
            double bound = 1.0 / Math.sqrt(inputs);
            weight = weight("weight", new Parameter(Init.uniform(outputs * inputs, -bound, bound), outputs, inputs));
        }
    }

    public Linear(int inputs, int outputs) {
        this(inputs, outputs, null);
    }

    public Parameter weight() {
        return weight;
    }

    /** Replaces the weight table (the MoE router starts with weights of its own). */
    public void setWeight(Parameter replacement) {
        weight = weight("weight", replacement);
    }

    public Tensor forward(Tensor x) {
        return Functions.linear(x, weight);
    }
}
