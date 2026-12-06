package smalljson.util;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.math.BigInteger;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

import smalljson.Repo;

/** Json reads and writes exactly like Python's json module (the texts recorded in json_cases.json). */
class JsonTest {

    @Test
    @SuppressWarnings("unchecked")
    void writesTheSameTextAsPython() {
        List<Map<String, Object>> cases = (List<Map<String, Object>>) Repo.json("tests/fixtures/java/json_cases.json");
        assertEquals(8, cases.size());
        for (Map<String, Object> one : cases) {
            Object value = one.get("value");
            assertEquals(one.get("default"), Json.dumps(value));
            assertEquals(one.get("compact"), Json.compact(value));
            assertEquals(one.get("indent1"), Json.indent(value, 1));
            // reading Python's text and writing it again gives the same text
            assertEquals(one.get("default"), Json.dumps(Json.parse((String) one.get("default"))));
            assertEquals(one.get("default"), Json.dumps(Json.parse((String) one.get("indent1"))));
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void floatsAreWrittenLikePythonRepr() {
        Map<String, Object> recorded = (Map<String, Object>) Repo.json("tests/fixtures/java/float_repr.json");
        List<Object> texts = (List<Object>) recorded.get("repr");
        assertTrue(texts.size() > 800);
        for (Object text : texts) {
            double value = Double.parseDouble((String) text);
            assertEquals(text, PythonFloat.repr(value));
        }
    }

    @Test
    void wholeNumbersAndFloatsStayDifferent() {
        assertEquals(1L, Json.parse("1"));
        assertEquals(1.0, Json.parse("1.0"));
        assertEquals(100000.0, Json.parse("1e5"));
        assertEquals(new BigInteger("1000000000000000000000000000000"), Json.parse("1000000000000000000000000000000"));
        assertEquals(Long.MIN_VALUE, Json.parse("-9223372036854775808"));
    }

    @Test
    void repeatedKeysAndSpecialNumbers() {
        // Python keeps the last value of a repeated key; the strict reader refuses it
        assertEquals(Map.of("a", 2L), Json.parse("{\"a\": 1, \"a\": 2}"));
        assertThrows(Json.JsonException.class, () -> Json.parseStrict("{\"a\": 1, \"a\": 2}", false));
        assertTrue(Double.isNaN((Double) Json.parse("NaN")));
        assertThrows(Json.JsonException.class, () -> Json.parseStrict("[NaN]", true));
        assertThrows(Json.JsonException.class, () -> Json.parseStrict("[-Infinity]", true));
    }

    @Test
    void refusesBrokenText() {
        for (String broken : new String[] {"", "{", "[1,]", "{\"a\" 1}", "01", "\"tab\there\"", "[1] 2", "tru", "-",
                                           "\"\\x\"", "\"\\u12\""}) {
            assertThrows(Json.JsonException.class, () -> Json.parse(broken), broken);
        }
    }
}
