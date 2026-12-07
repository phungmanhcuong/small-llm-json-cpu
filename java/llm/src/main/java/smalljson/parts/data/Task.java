package smalljson.parts.data;

import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * The job: turn a short delivery request into an {@link Answer} with seven fixed fields (Python:
 * parts/data/task.py).
 */
public final class Task {
    private Task() {
    }

    public static final List<String> FIELDS = List.of("action", "item", "quantity", "day", "time", "place", "urgent");
    public static final List<String> ACTIONS = List.of("pickup", "delivery", "return", "cancel");
    public static final List<String> ITEMS = List.of("box", "envelope", "parcel", "bag", "pallet");
    public static final List<String> DAYS = List.of("Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                                                    "Saturday", "Sunday", "today", "tomorrow");
    /** An answer's time is 08:00 to 19:45 ... */
    public static final List<Integer> HOURS = range(8, 20);
    /** ... in steps of 15 minutes. */
    public static final List<Integer> MINUTES = List.of(0, 15, 30, 45);
    /** 1 to 20 items. */
    public static final List<Integer> QUANTITIES = range(1, 21);
    /** About 3 answers in 10 are urgent. */
    public static final double URGENT_SHARE = 0.3;

    /** Python's {@code range(start, stop)}. */
    static List<Integer> range(int start, int stop) {
        return IntStream.range(start, stop).boxed().collect(Collectors.toUnmodifiableList());
    }
}
