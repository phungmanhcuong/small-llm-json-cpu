package smalljson.parts.kinds;

import java.util.Map;

import smalljson.parts.kinds.dense.Dense;
import smalljson.text.Json;

/**
 * Makes a kind of model from its settings, as arch.json gives them. It lives here, next to the kinds, so that
 * ModelKind and the model itself never need to know the kinds. This folder has the dense kind only.
 */
public final class ModelKinds {
    private ModelKinds() {
    }

    /** The kind that an arch.json describes. */
    public static ModelKind fromMap(Map<String, Object> values) {
        Object name = values.get("arch");
        if ("dense".equals(name)) {
            return new Dense();
        }
        throw new IllegalArgumentException("unknown model kind " + Json.dumps(name)
                                           + "; this folder trains the dense kind only (the other kinds: java/)");
    }
}
