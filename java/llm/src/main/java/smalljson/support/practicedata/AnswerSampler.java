package smalljson.support.practicedata;

import java.util.List;
import java.util.stream.Collectors;

import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Answer;
import smalljson.parts.data.Task;
import smalljson.text.PythonText;

/**
 * Step 1 of making data: pick a random answer.
 *
 * <p>{@code varied}: the share of answers with a made-up place name. {@code quarterTo}: the share of answers whose
 * time will be said as "quarter to ...". Both are 0 for the shipped files.
 *
 * <p>The random numbers are drawn in exactly Python's order, including the draws that only happen sometimes
 * (a share of 0 draws nothing), so the same seed gives the same files as the Python version.
 */
public class AnswerSampler {
    /** An answer, and whether its time must be said as "quarter to ..." (step 2 needs to know). */
    public record Sampled(Answer answer, boolean quarterTo) {
    }

    /** All hours but 11: the hours whose :45 may be said as "quarter to" the next hour. */
    public static final List<Integer> QUARTER_TO_HOURS = Task.HOURS.stream().filter(Phrasebook::quarterToIsClear)
        .collect(Collectors.toUnmodifiableList());
    // Parts for made-up place names (training only). The first words never appear in NEW_PLACES; the street words
    // do, as in real addresses, and madeUpPlace() never returns a name that is in NEW_PLACES or TRAIN_PLACES.
    static final List<String> NAME_WORDS = List.of(
        "Copper", "Falcon", "Meadow", "Thistle", "Beacon", "Harvest", "Silver", "Hazel", "Sparrow", "Bramble",
        "Clover", "Primrose", "Raven", "Saffron", "Tinker", "Walnut", "Amber", "Birch", "Crystal", "Daisy", "Ember",
        "Frost", "Granite", "Juniper");
    static final List<String> NAME_STARTS = List.of(
        "Tal", "Mir", "Quen", "Bram", "Cor", "Dun", "Fel", "Gar", "Hol", "Jen", "Kel", "Lor", "Pel", "Ros", "Sal",
        "Tor", "Vel", "Wen", "Yar", "Zan", "Bel", "Cal", "Dor", "Fen");
    static final List<String> NAME_ENDS = List.of(
        "ver", "by", "ton", "wick", "ford", "ley", "mere", "ham", "dale", "worth", "stead", "more", "field", "brook",
        "bury", "well");
    static final List<String> STREET_WORDS = List.of(
        "Road", "Lane", "Street", "Way", "Close", "Rise", "Wharf", "Court", "Avenue", "Square", "Park", "Hill",
        "Gate", "Dock", "Yard", "Terrace", "Drive", "Grove", "Walk", "Point", "View", "Row", "Place", "Crescent");

    private final List<String> places;
    private final double varied;
    private final double quarterTo;

    public AnswerSampler(List<String> places, double varied, double quarterTo) {
        this.places = places;
        this.varied = varied;
        this.quarterTo = quarterTo;
    }

    public AnswerSampler(List<String> places) {
        this(places, 0.0, 0.0);
    }

    /**
     * Returns the answer, and whether its time must be said as "quarter to ...". That choice is made here, in step
     * 1, because a "quarter to" time must end in :45, so it decides the answer's time too.
     */
    public Sampled sample(PythonRandom rng) {
        String action = rng.choice(Task.ACTIONS);
        String item = rng.choice(Task.ITEMS);
        int quantity = rng.choice(Task.QUANTITIES);
        String day = rng.choice(Task.DAYS);
        boolean saidQuarterTo = quarterTo != 0.0 && rng.random() < quarterTo;
        int hour;
        int minute;
        if (saidQuarterTo) {  // "quarter to 5" is 16:45: one hour off was the first model's most common slip
            hour = rng.choice(QUARTER_TO_HOURS);
            minute = 45;
        } else {
            hour = rng.choice(Task.HOURS);
            minute = rng.choice(Task.MINUTES);
        }
        String place = varied != 0.0 && rng.random() < varied ? madeUpPlace(rng) : rng.choice(places);
        boolean urgent = rng.random() < Task.URGENT_SHARE;
        String time = PythonText.twoDigits(hour) + ":" + PythonText.twoDigits(minute);
        return new Sampled(new Answer(action, item, quantity, day, time, place, urgent), saidQuarterTo);
    }

    /** A place name the model has never seen, so it must learn to copy names, not memorise them. */
    String madeUpPlace(PythonRandom rng) {
        while (true) {
            String first = rng.random() < 0.5 ? rng.choice(NAME_WORDS)
                : rng.choice(NAME_STARTS) + rng.choice(NAME_ENDS);
            String name = first + " " + rng.choice(STREET_WORDS);
            if (!PlacesAndPatterns.NEW_PLACES.contains(name) && !PlacesAndPatterns.TRAIN_PLACES.contains(name)) {
                return name;
            }
        }
    }
}
