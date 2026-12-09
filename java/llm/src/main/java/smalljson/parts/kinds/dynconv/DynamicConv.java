package smalljson.parts.kinds.dynconv;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import smalljson.parts.kinds.ModelKind;
import smalljson.parts.model.Block;
import smalljson.parts.model.FeedForward;
import smalljson.parts.model.LanguageModel;

/**
 * The dynconv kind: turns the chosen linear layers of a dense model into ConvLinear ones. where "qkv": after the
 * query, key and value layers; where "all": after every linear layer (the output layer of attention and the three
 * of the feed-forward part too). The convolutions start at 0, so the model starts with the dense model's answers.
 */
public final class DynamicConv extends ModelKind {
    private static final List<String> QKV = List.of("q_proj", "k_proj", "v_proj");
    private static final List<String> FEED_FORWARD = List.of("gate_proj", "up_proj", "down_proj");
    private final String where;
    private final int rank;
    private final int width;

    public DynamicConv(String where, int rank, int width) {
        if (!("qkv".equals(where) || "all".equals(where)) || rank < 1 || width < 2) {
            throw new IllegalArgumentException("dynconv needs where 'qkv' or 'all', rank >= 1 and width >= 2");
        }
        this.where = where;
        this.rank = rank;
        this.width = width;
    }

    @Override
    public String name() {
        return "dynconv";
    }

    @Override
    public Map<String, Object> settings() {
        Map<String, Object> settings = new LinkedHashMap<>();
        settings.put("where", where);
        settings.put("rank", (long) rank);
        settings.put("width", (long) width);
        return settings;
    }

    @Override
    public void apply(LanguageModel model) {
        TokenPlaces places = new TokenPlaces();
        var body = model.backbone();
        body.setRotary(new PositionTap(body.rotary(), model.config().headDim(), places));
        boolean all = "all".equals(where);
        for (Block layer : body.layers()) {
            for (String name : QKV) {
                layer.selfAttn().setProjection(name,
                    new ConvLinear(layer.selfAttn().projection(name), places, rank, width));
            }
            if (all) {
                layer.selfAttn().setProjection("o_proj",
                    new ConvLinear(layer.selfAttn().projection("o_proj"), places, rank, width));
                if (!(layer.mlp() instanceof FeedForward feedForward)) {
                    throw new IllegalStateException("dynconv 'all' needs a dense feed-forward part in every layer");
                }
                for (String name : FEED_FORWARD) {
                    feedForward.setProjection(name, new ConvLinear(feedForward.projection(name), places, rank, width));
                }
            }
        }
    }
}
