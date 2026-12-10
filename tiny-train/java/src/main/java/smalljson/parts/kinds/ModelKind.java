package smalljson.parts.kinds;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * What every kind of model has in common (Python: parts/kinds/kind.py). This folder has one kind, dense: the plain
 * transformer. The full version (java/) has more (looped, mixture of experts), and each changes the dense model
 * into itself. A kind is saved as arch.json, for example {"arch": "dense"}; {@link ModelKinds} makes a kind from it.
 */
public abstract class ModelKind {
    /** The kind's name in arch.json: "dense". */
    public abstract String name();

    /** The kind's settings, saved in arch.json after its name. */
    public Map<String, Object> settings() {
        return Map.of();
    }

    public Map<String, Object> toMap() {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("arch", name());
        map.putAll(settings());
        return map;
    }
}
