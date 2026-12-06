package smalljson.math.random;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import org.junit.jupiter.api.Test;

import smalljson.Repo;

/** PythonRandom gives exactly the numbers Python's random.Random gave (recorded in python_random.json). */
class PythonRandomTest {

    @Test
    @SuppressWarnings("unchecked")
    void sameNumbersAsPythonForEverySeed() {
        Map<String, Object> recorded = (Map<String, Object>) Repo.json("tests/fixtures/java/python_random.json");
        List<List<Object>> calls = (List<List<Object>>) recorded.get("calls");
        List<Map<String, Object>> cases = (List<Map<String, Object>>) recorded.get("cases");
        assertEquals(6, cases.size());
        for (Map<String, Object> one : cases) {
            String seed = (String) one.get("seed");
            PythonRandom rng = new PythonRandom(new BigInteger(seed));
            List<Object> expected = (List<Object>) one.get("results");
            for (int i = 0; i < calls.size(); i++) {
                List<Object> call = calls.get(i);
                String what = "seed " + seed + ", call " + i + " " + call;
                switch ((String) call.get(0)) {
                    case "random":
                        assertEquals((Double) expected.get(i), rng.random(), 0.0, what);
                        break;
                    case "choice": {
                        List<Integer> items = numbers(((Long) call.get(1)).intValue());
                        assertEquals(((Long) expected.get(i)).intValue(), rng.choice(items), what);
                        break;
                    }
                    default: {
                        List<Integer> order = numbers(((Long) call.get(1)).intValue());
                        rng.shuffle(order);
                        List<Integer> wanted = new ArrayList<>();
                        for (Object item : (List<Object>) expected.get(i)) {
                            wanted.add(((Long) item).intValue());
                        }
                        assertEquals(wanted, order, what);
                    }
                }
            }
        }
    }

    /** 0, 1, ..., n - 1, like Python's list(range(n)). */
    private static List<Integer> numbers(int n) {
        return IntStream.range(0, n).boxed().collect(Collectors.toCollection(ArrayList::new));
    }

    @Test
    void negativeSeedIsTheSameAsPositive() {  // Python uses the size of the seed, not its sign
        PythonRandom plus = new PythonRandom(1206);
        PythonRandom minus = new PythonRandom(-1206);
        for (int i = 0; i < 5; i++) {
            assertEquals(plus.random(), minus.random(), 0.0);
        }
    }
}
