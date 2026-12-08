package smalljson.parts.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/** A config is built by name, checked once, and never changes. */
class ModelConfigTest {
    @Test
    void theBuilderStartsFromSmolLm2AndChangesWhatIsNamed() {
        ModelConfig smol = ModelConfig.smolLM2();
        assertEquals(576, smol.hiddenSize());
        assertEquals(30, smol.numHiddenLayers());
        assertEquals(49152, smol.vocabSize());
        assertTrue(smol.tieWordEmbeddings());
        ModelConfig small = ModelConfig.builder().hiddenSize(32).numAttentionHeads(4).numKeyValueHeads(2).headDim(8).build();
        assertEquals(32, small.hiddenSize());
        assertEquals(30, small.numHiddenLayers(), "a setting that was not named changed");
        assertEquals(smol.toMap(), ModelConfig.fromMap(smol.toMap(), "test").toMap());
    }

    @Test
    void settingsThatCannotBeAreRefusedWhenTheConfigIsBuilt() {
        assertThrows(IllegalArgumentException.class, () -> ModelConfig.builder().hiddenSize(0).build());
        assertThrows(IllegalArgumentException.class, () -> ModelConfig.builder().numHiddenLayers(-1).build());
        assertThrows(IllegalArgumentException.class, () -> ModelConfig.builder().headDim(7).build());  // odd
        // 9 query heads cannot share 2 key/value heads evenly
        assertThrows(IllegalArgumentException.class, () -> ModelConfig.builder().numKeyValueHeads(2).build());
        assertThrows(IllegalArgumentException.class, () -> ModelConfig.builder().ropeTheta(null).build());
        assertThrows(IllegalArgumentException.class, () -> ModelConfig.builder().ropeTheta(0.0).build());
        assertThrows(IllegalArgumentException.class, () -> ModelConfig.builder().rmsNormEps(-1.0).build());
        assertThrows(IllegalArgumentException.class, () -> ModelConfig.builder().rmsNormEps(Double.NaN).build());
        assertThrows(IllegalArgumentException.class,
                     () -> ModelConfig.fromMap(java.util.Map.of("num_attention_heads", 0), "test"));
    }
}
