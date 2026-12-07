package smalljson.parts.layers;

import java.util.AbstractMap;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

import smalljson.math.Tensor;

/**
 * A part of a model: it holds weights (Parameters) and smaller parts (Modules), each under a name (Python:
 * parts/layers/layers.py).
 *
 * <p>A weight's full name joins the names on the way to it: the part {@code model} of the language model, its
 * {@code layers}, the layer number, {@code self_attn}, {@code q_proj}, {@code weight} give
 * "model.layers.0.self_attn.q_proj.weight". Those are the names in the weight files, so a file made by Hugging Face
 * loads straight into these classes. Python finds the parts by looking at an object's attributes; Java has to be
 * told, so each part registers its weights and smaller parts with {@link #weight} and {@link #part}, in the same
 * order as the Python attributes. Setting a name again replaces the part and keeps its place, as in Python.
 *
 * <p>A weight can have two names: the tied output layer is the embedding table. {@link #namedWeights} gives every
 * name (what weight files use); {@link #namedParameters} gives every weight once (what the optimizer uses, so that a
 * shared weight moves once per step, not twice).
 */
public class Module {
    private final Map<String, Object> parts = new LinkedHashMap<>();  // name: Module or Parameter, in the order set
    protected boolean training = true;

    /** Registers (or replaces) a smaller part under a name, and returns it. */
    protected <T extends Module> T part(String name, T module) {
        parts.put(name, module);
        return module;
    }

    /** Registers (or replaces) a weight under a name, and returns it. */
    protected Parameter weight(String name, Parameter parameter) {
        parts.put(name, parameter);
        return parameter;
    }

    /** The smaller parts, in the order they were set. */
    public List<Map.Entry<String, Module>> namedChildren() {
        List<Map.Entry<String, Module>> children = new ArrayList<>();
        for (Map.Entry<String, Object> entry : parts.entrySet()) {
            if (entry.getValue() instanceof Module) {
                children.add(new AbstractMap.SimpleEntry<>(entry.getKey(), (Module) entry.getValue()));
            }
        }
        return children;
    }

    /** This part and every part inside it. */
    public List<Module> modules() {
        List<Module> found = new ArrayList<>();
        found.add(this);
        for (Map.Entry<String, Module> child : namedChildren()) {
            found.addAll(child.getValue().modules());
        }
        return found;
    }

    /** (full name, weight) for every weight, including a weight that two parts share (once per name). */
    public List<Map.Entry<String, Parameter>> namedWeights() {
        return namedWeights("");
    }

    private List<Map.Entry<String, Parameter>> namedWeights(String prefix) {
        List<Map.Entry<String, Parameter>> found = new ArrayList<>();
        for (Map.Entry<String, Object> entry : parts.entrySet()) {
            if (entry.getValue() instanceof Parameter) {
                found.add(new AbstractMap.SimpleEntry<>(prefix + entry.getKey(), (Parameter) entry.getValue()));
            }
        }
        for (Map.Entry<String, Module> child : namedChildren()) {
            found.addAll(child.getValue().namedWeights(prefix + child.getKey() + "."));
        }
        return found;
    }

    /** Every weight once, under its first name, as in PyTorch. */
    public List<Map.Entry<String, Parameter>> namedParameters() {
        Set<Parameter> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        List<Map.Entry<String, Parameter>> found = new ArrayList<>();
        for (Map.Entry<String, Parameter> weight : namedWeights()) {
            if (seen.add(weight.getValue())) {
                found.add(weight);
            }
        }
        return found;
    }

    public List<Parameter> parameters() {
        List<Parameter> found = new ArrayList<>();
        for (Map.Entry<String, Parameter> weight : namedParameters()) {
            found.add(weight.getValue());
        }
        return found;
    }

    /** How many numbers the weights hold. A shared weight (the tied output layer, a looped layer) counts once. */
    public long countWeights() {
        long count = 0;
        for (Parameter weight : parameters()) {
            count += weight.size();
        }
        return count;
    }

    /** {name: weight} for every weight name, shared weights under each of their names (as in PyTorch). */
    public Map<String, Parameter> stateDict() {
        Map<String, Parameter> state = new LinkedHashMap<>();
        for (Map.Entry<String, Parameter> weight : namedWeights()) {
            state.put(weight.getKey(), weight.getValue());
        }
        return state;
    }

    /** The names the model has but the given weights lack, and the names given that the model does not have. */
    public record LoadResult(List<String> missing, List<String> unexpected) {
    }

    /**
     * Copies the numbers of {@code weights} into the model's own weight tables. Returns the missing and unexpected
     * names, sorted; it does not refuse them (like PyTorch's strict=False): the caller decides.
     */
    public LoadResult loadStateDict(Map<String, Tensor> weights) {
        Map<String, Parameter> own = stateDict();
        for (Map.Entry<String, Tensor> entry : weights.entrySet()) {
            Parameter target = own.get(entry.getKey());
            if (target != null) {
                if (!Arrays.equals(target.shape(), entry.getValue().shape())) {
                    throw new IllegalArgumentException(entry.getKey() + ": the file has shape "
                        + Arrays.toString(entry.getValue().shape()) + ", the model " + Arrays.toString(target.shape()));
                }
                System.arraycopy(entry.getValue().data, 0, target.data, 0, target.data.length);
            }
        }
        Set<String> missing = new TreeSet<>(own.keySet());
        missing.removeAll(weights.keySet());
        Set<String> unexpected = new TreeSet<>(weights.keySet());
        unexpected.removeAll(own.keySet());
        return new LoadResult(new ArrayList<>(missing), new ArrayList<>(unexpected));
    }

    /** Training mode (true) or test mode for this part and every part inside it. Returns this part. */
    public Module train(boolean on) {
        for (Module module : modules()) {
            module.training = on;
        }
        return this;
    }

    public Module eval() {
        return train(false);
    }

    public boolean isTraining() {
        return training;
    }
}
