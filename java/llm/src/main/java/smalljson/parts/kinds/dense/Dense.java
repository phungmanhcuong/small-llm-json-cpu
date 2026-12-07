package smalljson.parts.kinds.dense;

import smalljson.parts.kinds.ModelKind;

/**
 * The dense kind: the model as it comes. All 30 layers run once each, and every weight is used for every token. It
 * adds nothing to the shared transformer (smalljson.parts.model); this class only gives the kind its name.
 */
public final class Dense extends ModelKind {
    @Override
    public String name() {
        return "dense";
    }
}
