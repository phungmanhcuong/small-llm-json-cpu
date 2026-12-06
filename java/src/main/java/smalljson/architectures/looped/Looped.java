package smalljson.architectures.looped;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import smalljson.architectures.common.Backbone;
import smalljson.architectures.common.Blocks.Block;
import smalljson.architectures.common.KVCache;
import smalljson.architectures.common.LanguageModel;
import smalljson.architectures.common.ModelKind;
import smalljson.engine.Module;
import smalljson.engine.ModuleList;
import smalljson.engine.Parameter;
import smalljson.engine.Tensor;

/**
 * The looped kind: keep all 30 layers, then run the top 15 a second time with the same weights (Python:
 * architectures/looped/model.py). Each extra pass is scaled by a learned gate that starts at 0, so the looped model
 * starts with exactly the dense model's answers and learns how much the extra depth should count.
 */
public final class Looped extends ModelKind {
    /**
     * One more pass through an existing layer (the same weights). Its change to the numbers is multiplied by a learned
     * gate that starts at 0, so at first the pass changes nothing. The pass keeps the layer's number and is handed the
     * layer when it runs: if it kept the layer itself, the layer's weights would be saved twice, under two names. It
     * also needs its own entry in the key/value cache, so a layer's second run never overwrites its first run's keys.
     */
    public static final class GatedPass extends Module {
        public final int layerIndex;  // which layer runs again
        public final int cacheEntry;  // its own entry in the key/value cache
        public final Parameter gate;

        public GatedPass(int layerIndex, int cacheEntry) {
            this.layerIndex = layerIndex;
            this.cacheEntry = cacheEntry;
            gate = weight("gate", new Parameter(new float[1]));
        }

        public Tensor forward(Block layer, Tensor x, float[] cos, float[] sin, boolean[][] mask, KVCache cache) {
            KVCache.Entry entry = cache == null ? null : cache.entry(cacheEntry);
            Tensor change = layer.forward(x, cos, sin, mask, entry).sub(x);  // what this pass would add
            // With the gate at 0 the numbers stay exactly as they were. The gate can still learn: the output's
            // gradient with respect to the gate is `change`, which is not 0.
            return x.add(gate.mul(change));
        }
    }

    /**
     * The dense backbone, plus extra gated passes through its top layers. It is made from the dense backbone's own
     * parts, not new ones, so the layers keep their trained weights and their names (model.layers.0...).
     */
    public static final class LoopedBackbone extends Backbone {
        private final ModuleList<GatedPass> extraPasses;

        public LoopedBackbone(Backbone dense, List<GatedPass> passes) {
            super(dense.embedTokens(), dense.layers(), dense.norm(), dense.rotary());
            extraPasses = part("extra_passes", new ModuleList<>(passes));
            train(dense.isTraining());  // new parts start in training mode; take the dense backbone's mode instead
        }

        public ModuleList<GatedPass> extraPasses() {
            return extraPasses;
        }

        @Override
        protected Tensor runLayers(Tensor x, float[] cos, float[] sin, boolean[][] mask, KVCache cache) {
            Tensor y = super.runLayers(x, cos, sin, mask, cache);  // every layer once, as in the dense model
            for (GatedPass extra : extraPasses) {
                y = extra.forward(layers().get(extra.layerIndex), y, cos, sin, mask, cache);
            }
            return y;
        }
    }

    private final int loops;
    private Integer start;
    private final boolean topHalf;

    /**
     * All layers once, then the top layers again. start null means "the top half": apply() works it out for the model
     * it changes (15 for 30 layers), so that the same kind also fits a model of another depth.
     */
    public Looped(int loops, Integer start) {
        if (loops < 2 || (start != null && start < 0)) {
            throw new IllegalArgumentException("a looped model needs loops >= 2 and a start layer of 0 or more");
        }
        this.loops = loops;
        this.start = start;
        this.topHalf = start == null;
    }

    public Looped() {
        this(2, null);
    }

    public Integer start() {
        return start;
    }

    @Override
    public String name() {
        return "loop";
    }

    @Override
    public Map<String, Object> settings() {
        Map<String, Object> settings = new LinkedHashMap<>();
        settings.put("loops", loops);
        settings.put("start", start);  // after apply(), the start layer it worked out
        return settings;
    }

    @Override
    public void apply(LanguageModel model) {
        int count = model.backbone().layers().size();
        if (topHalf) {
            start = count / 2;
        }
        if (loops < 2 || start < 0 || start >= count) {
            throw new IllegalArgumentException("a looped model needs loops >= 2 and a start layer from 0 to "
                                               + (count - 1));
        }
        List<GatedPass> passes = new ArrayList<>();
        int entry = count;  // entries 0..count-1 belong to the first runs
        for (int loop = 0; loop < loops - 1; loop++) {
            for (int index = start; index < count; index++) {
                passes.add(new GatedPass(index, entry++));
            }
        }
        model.setBackbone(new LoopedBackbone(model.backbone(), passes));
    }
}
