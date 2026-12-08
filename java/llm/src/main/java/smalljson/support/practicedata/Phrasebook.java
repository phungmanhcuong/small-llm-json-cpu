package smalljson.support.practicedata;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import smalljson.text.PythonText;

/**
 * How a message can say each part of an answer: the action, the number, the item, the day and the time. The data
 * maker picks from these lists. The Gemini checker uses the time and number lists too (Python: support/phrasing.py).
 */
public final class Phrasebook {
    private Phrasebook() {
    }

    private static final Map<String, List<String>> VERB_CHOICES = Map.of(
        "pickup", List.of("pick up", "collect", "come and get", "grab"),
        "delivery", List.of("deliver", "drop off", "bring", "send over"),
        "return", List.of("return", "send back", "take back"),
        "cancel", List.of("cancel the pickup of", "cancel the delivery of", "call off the order of"));
    private static final Map<String, List<String>> PLACE_WORD_CHOICES = Map.of(
        "pickup", List.of("from", "at"), "delivery", List.of("to", "at"), "return", List.of("to", "from"),
        "cancel", List.of("at", "for"));
    private static final Map<String, String> PLURALS = Map.of(
        "box", "boxes", "envelope", "envelopes", "parcel", "parcels", "bag", "bags", "pallet", "pallets");
    public static final List<String> NUMBER_WORDS = List.of(
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty");

    public static List<String> verbs(String action) {
        return VERB_CHOICES.get(action);
    }

    /** The small word before the place: "from North Gate" for a pickup, "to North Gate" for a delivery. */
    public static List<String> placeWords(String action) {
        return PLACE_WORD_CHOICES.get(action);
    }

    public static String plural(String item) {
        return PLURALS.get(item);
    }

    public static String itemWord(String item, int number) {
        return number == 1 ? item : PLURALS.get(item);
    }

    /** The part of the day a 24-hour hour falls in. */
    public static String period(int hour) {
        return hour < 12 ? "in the morning" : (hour < 17 ? "in the afternoon" : "in the evening");
    }

    /**
     * Whether hour:45 may be said as "quarter to" the next hour. Never for 11:45 or 23:45: "quarter to 12" could
     * mean before noon or before midnight. The data maker, this phrasebook and the Gemini checker all follow it.
     */
    public static boolean quarterToIsClear(int hour) {
        return (hour + 1) % 12 != 0;
    }

    /** {@code hour % 12 or 12}: the hour on a 12-hour clock. */
    public static int twelveHour(int hour) {
        return hour % 12 == 0 ? 12 : hour % 12;
    }

    /** Every way a message may say the 24-hour time hour:minute ("17:30" gives "half past 5 in the evening"). */
    public static List<String> timePhrases(int hour, int minute) {
        int h12 = twelveHour(hour);
        String ampm = hour < 12 ? "am" : "pm";
        String mm = PythonText.twoDigits(minute);
        List<String> out = new ArrayList<>();
        out.add(PythonText.twoDigits(hour) + ":" + mm);
        if (minute == 0) {
            out.add(h12 + " " + ampm);
            out.add(h12 + ampm);
            if (hour == 12) {
                out.add("noon");
                out.add("midday");
            } else {
                out.add(h12 + " o'clock " + period(hour));
            }
        } else {
            out.add(h12 + ":" + mm + " " + ampm);
            out.add(h12 + ":" + mm + ampm);
        }
        if (minute == 15) {
            out.add("quarter past " + h12 + " " + period(hour));
        }
        if (minute == 30) {
            out.add("half past " + h12 + " " + period(hour));
        }
        if (minute == 45 && quarterToIsClear(hour)) {
            out.add("quarter to " + twelveHour(hour + 1) + " " + period(hour + 1));
        }
        return out;
    }

    /** Digits, words, and two special forms: 12 is also "a dozen", 1 is also "a" or "a single". */
    public static List<String> quantityPhrases(int number) {
        List<String> out = new ArrayList<>(List.of(Integer.toString(number), NUMBER_WORDS.get(number)));
        if (number == 12) {
            out.add("a dozen");
        }
        if (number == 1) {
            out.add("a");
            out.add("a single");
        }
        return out;
    }

    public static List<String> dayPhrases(String day) {
        if (day.equals("today")) {
            return List.of("today", "later today");
        }
        if (day.equals("tomorrow")) {
            return List.of("tomorrow", "tmrw");
        }
        return List.of("on " + day, "this " + day, day, "on " + day.substring(0, 3));
    }
}
