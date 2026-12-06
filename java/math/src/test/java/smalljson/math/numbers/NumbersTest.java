package smalljson.math.numbers;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

import smalljson.Repo;

/** Number types: 16-bit "brain floats" (bfloat16), checked against PyTorch's own rounding. */
class NumbersTest {
    @Test
    @SuppressWarnings("unchecked")
    void bfloat16RoundsExactlyLikePytorch() {
        Map<String, Object> reference = (Map<String, Object>) Repo.json("tests/fixtures/torch_reference/reference.json");
        Map<String, Object> cases = (Map<String, Object>) reference.get("bfloat16");
        List<Object> floats = (List<Object>) cases.get("float32_bits");
        List<Object> expected = (List<Object>) cases.get("bfloat16_bits");
        assertTrue(floats.size() > 100);
        for (int i = 0; i < floats.size(); i++) {
            float value = Float.intBitsToFloat((int) (long) (Long) floats.get(i));
            int bits = BFloat16.fromFloat(value);
            assertEquals(expected.get(i), (long) bits, "float bits " + floats.get(i));
            assertEquals(bits, BFloat16.fromFloat(BFloat16.toFloat(bits)));  // a bfloat16 number survives the trip
        }
    }
}
