package smalljson.text;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

import smalljson.Repo;

/** Numbers shown exactly as Python's f-strings show them (recorded in formats.json). */
class PythonFormatTest {
    @Test
    @SuppressWarnings("unchecked")
    void formatsAreThePythonOnes() {
        List<Object> cases = (List<Object>) Repo.json("tests/fixtures/java/formats.json");
        assertTrue(cases.size() > 400);
        for (Object one : cases) {
            Map<String, Object> c = (Map<String, Object>) one;
            double value = ((Number) c.get("value")).doubleValue();
            String what = PythonFloat.repr(value);
            assertEquals(c.get(".1f"), PythonFormat.fixed(value, 1), what);
            assertEquals(c.get(".2f"), PythonFormat.fixed(value, 2), what);
            assertEquals(c.get(".0%"), PythonFormat.percent(value, 0), what);
            assertEquals(c.get(".1%"), PythonFormat.percent(value, 1), what);
            assertEquals(c.get("g"), PythonFormat.g(value), what);
        }
        assertEquals("1,234,567", PythonFormat.thousands(1234567));
    }
}
