package smalljson.parts.kinds;

import java.util.Map;

import smalljson.parts.kinds.dense.Dense;
import smalljson.parts.kinds.dynconv.DynamicConv;
import smalljson.parts.kinds.looped.Looped;
import smalljson.parts.kinds.moe.MixtureOfExperts;
import smalljson.text.Json;

/**
 * Makes a kind of model from its settings, as arch.json (or the train job's options) gives them. It lives here, next
 * to the kinds, so that ModelKind and the model itself never need to know the kinds.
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
        if ("loop".equals(name)) {
            Object start = values.get("start");
            return new Looped(whole(values.getOrDefault("loops", 2L)), start == null ? null : whole(start));
        }
        if ("moe".equals(name)) {
            return new MixtureOfExperts(whole(values.getOrDefault("experts", 4L)), whole(values.getOrDefault("topk", 2L)),
                                        whole(values.getOrDefault("every", 2L)));
        }
        if ("dynconv".equals(name)) {
            if (Boolean.FALSE.equals(values.get("dynamic"))) {
                throw new IllegalArgumentException("the static control of dynconv (\"dynamic\": false) runs in the "
                                                   + "Python engine only");
            }
            return new DynamicConv((String) values.getOrDefault("where", "qkv"),
                                   whole(values.getOrDefault("rank", 16L)), whole(values.getOrDefault("width", 4L)));
        }
        throw new IllegalArgumentException("unknown model kind " + Json.dumps(name)
                                           + "; known: dense, loop, moe, dynconv");
    }

    private static int whole(Object value) {
        return ((Number) value).intValue();
    }
}
