package smalljson.support.gemini;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import smalljson.parts.data.Answer;
import smalljson.parts.data.Task;
import smalljson.support.practicedata.Phrasebook;
import smalljson.support.practicedata.PlacesAndPatterns;
import smalljson.text.PyRegex;
import smalljson.text.PythonText;

/**
 * Decides whether a message says exactly its answer: every fact present, nothing that contradicts it (Python:
 * MessageChecker in support/gemini.py, rule for rule, with the same regular expressions read with Python's meaning).
 *
 * <p>When in doubt, it drops the message. A good message dropped by mistake costs one example; a wrong message
 * kept by mistake teaches the model a wrong answer.
 */
public class MessageChecker {
    /** Words that show each action, in Python's order: cancel, return, pickup, delivery. */
    static final Map<String, List<String>> ACTION_WORDS = new LinkedHashMap<>();

    static {
        ACTION_WORDS.put("cancel", List.of("cancel", "cancelled", "canceled", "cancelling", "canceling", "call off",
                                           "scrap", "no longer need"));
        ACTION_WORDS.put("return", List.of("return", "returned", "returning", "returns", "send back",
                                           "send them back", "send it back", "sent back", "sending back", "take back",
                                           "taking back", "bring back", "bringing back", "ship back", "shipped back",
                                           "shipping back"));
        ACTION_WORDS.put("pickup", List.of("pick up", "picked up", "picking up", "pick-up", "pickup", "pick them up",
                                           "pick it up", "collect", "collected", "collecting", "collection",
                                           "come get", "come and get", "grab", "fetch"));
        // not a bare "send" ("send a driver to collect")
        ACTION_WORDS.put("delivery", List.of("deliver", "delivered", "delivering", "delivery", "drop off",
                                             "dropped off", "dropping off", "drop-off", "bring", "send over", "ship",
                                             "shipped"));
    }

    /** Up to 8 words, in the same part of the sentence: not across "and" or "then". */
    private static final String WORDS_BETWEEN = "(?:\\s+(?!(?:and|then|or|but)(?![\\w]))[^\\s.,;:!?]+){1,8}?\\s+";
    /** "the back door" is a place, not a return. */
    private static final String NOT_A_PLACE =
        "(?<!\\bthe )(?<!\\ba )(?<!\\ban )(?<!\\bour )(?<!\\byour )(?<!\\btheir )";
    /** A verb and its small word with words between: "send all 3 of these boxes back", "pick them up". */
    private static final Map<String, String> SPLIT_VERBS = Map.of(
        "return", "(?:send|sending|sent|take|taking|bring|bringing|ship|shipping|shipped)" + WORDS_BETWEEN
            + NOT_A_PLACE + "back",
        "pickup", "(?:pick|picking|picked)" + WORDS_BETWEEN + "up",
        "delivery", "(?:drop|dropping|dropped)" + WORDS_BETWEEN + "off");
    static final List<String> URGENT_WORDS = List.of("urgent", "urgently", "asap", "as soon as possible",
                                                     "right away", "immediately", "a.s.a.p");
    /** "not urgent" does not say urgent. */
    private static final Set<String> NEGATIONS = Set.of(
        "not", "no", "non", "never", "nothing", "isn't", "isnt", "aren't", "arent", "don't", "dont", "doesn't",
        "doesnt", "didn't", "didnt", "won't", "wont", "cannot", "can't", "cant", "couldn't", "couldnt", "wouldn't",
        "wouldnt", "shouldn't", "shouldnt");
    /** "no delay", "don't forget", "no rush - deliver ...": these "no" and "don't" negate nothing that follows. */
    private static final Set<String> NOT_NEGATING_AFTER = Set.of(
        "delay", "delays", "later", "time", "waiting", "forget", "worry", "hesitate", "wait", "rush", "hurry");
    /** A part of the sentence ends here (a spaced dash too); a ":" or "." with a digit on both sides does not. */
    private static final Pattern CLAUSE_END = PyRegex.compile(
        "(?<!\\d)[.:]|[.:](?!\\d)|[,;!?/\\u2013\\u2014]|\\s-\\s");
    /** "Pickup? No.", "Urgent? Not really.", "Urgent: no." (nothing more). */
    static final Pattern ANSWERED_NO = PyRegex.compileVerbose(
        "  \\s* \\? \\s* (?: no | not )\\b"
        + "| \\s* [:\\-\\u2013\\u2014] \\s* (?: no | not | none | false ) \\s* (?: [.,;!?] | $ )");
    /** Wider than ANSWERED_NO, which must leave "Delivery - not urgent" a delivery; but "ASAP - no later" is urgent. */
    static final Pattern URGENCY_ANSWERED_NO = PyRegex.compileVerbose(
        "  \\s* \\? \\s* (?: no | not )\\b"
        + "| \\s* [:\\-\\u2013\\u2014] \\s* (?: no | not | none | false )\\b"
        + "  (?! \\s+ (?: later | delay | delays | time | waiting )\\b )");
    /** A greeting, not the time of the delivery. */
    private static final Pattern GREETING = PyRegex.compile("\\bgood morning\\b");
    /** "one" to "twelve": "half past three" is a time too. */
    private static final String HOUR_WORDS = String.join("|", Phrasebook.NUMBER_WORDS.subList(1, 13));
    /** Every way of writing a time. The order matters: at each place the first rule that fits wins. */
    private static final Pattern TIME_WORDS = PyRegex.compileVerbose((
        "  (?<![\\w:]) \\d{1,2} (?: :\\d{2} )? \\s* (?: (?:am|pm)(?![\\w]) | a\\.m\\. | p\\.m\\. )"
        + "| (?<![\\w:]) \\d{1,2} (?: :\\d{2} )? \\s in \\s the \\s (?: morning | afternoon | evening )\\b"
        + "| (?<![\\w:]) \\d{1,2}:\\d{2} (?![\\w:])"
        + "| \\b(?: quarter | half ) \\s (?: past | to ) \\s (?: \\d{1,2} | HOURS | noon | midday | midnight )\\b"
        + "| \\b(?: noon | midday | midnight )\\b"
        + "| \\b(?: \\d{1,2} | HOURS ) \\s o'clock\\b").replace("HOURS", HOUR_WORDS));
    /** A number stands alone: the 15 of "09:15", the 5 of "1.5" and the "a dozen" of "half a dozen" are not. */
    private static final String NUMBER_START = "(?<![\\w:.\\-])(?<!half )";
    /** Number words above twenty, which no answer has. */
    private static final Map<String, Integer> BIG_NUMBERS = new LinkedHashMap<>();

    static {
        String[] words = {"thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};
        for (int i = 0; i < words.length; i++) {
            BIG_NUMBERS.put(words[i], 30 + 10 * i);
        }
        BIG_NUMBERS.put("hundred", 100);
    }

    private static final List<String> ALL_NUMBER_WORDS = new ArrayList<>(Phrasebook.NUMBER_WORDS);

    static {
        ALL_NUMBER_WORDS.addAll(BIG_NUMBERS.keySet());
    }

    private static final String ANY_NUMBER = "(\\d+|" + String.join("|", ALL_NUMBER_WORDS) + ")";
    /** At most two words, which are not numbers, times or the end of a phrase. */
    private static final String GAP = "(?:\\s+(?!\\d|(?:" + String.join("|", ALL_NUMBER_WORDS)
        + "|dozen|am|pm|a\\.m|p\\.m|o'clock)(?![\\w]))[^\\s.,;:!?]+){0,2}?";
    /** A number just before another one: "2 or 3 boxes", "2 to 3", "thirty five". */
    private static final Pattern NUMBER_BEFORE = PyRegex.compile(
        NUMBER_START + ANY_NUMBER + "(?:\\s+(?:or|to|and)\\s+|\\s*[-\\u2013]\\s*|\\s+)$");
    /** Ways people write a number that the data maker does not. */
    private static final Map<Integer, List<String>> MORE_QUANTITY_PHRASES = Map.of(1, List.of("an"),
                                                                                  6, List.of("half a dozen"));
    private static final Pattern AM_PM_DOTS = PyRegex.compile("\\b([ap])\\.m\\.");
    private static final Pattern WORD_RUN = PyRegex.compile("[\\w']+");
    private static final Pattern DASH_BETWEEN_WORDS = PyRegex.compile("(?<=\\w)[-\u2013](?=\\w)");
    /** One word, a clock time or "a.m." (for the words between a cancel word and what it cancels). */
    private static final String ONE_WORD = "(?:\\d{1,2}[:.]\\d{2}|[ap]\\.m\\.|[^\\s.,;:!?]+)";
    /** Numbers above this are kept as this: no answer is near it, and Java's numbers have a size limit. */
    private static final long HUGE = 1_000_000_000L;

    private final Map<String, List<String>> dayWords = new LinkedHashMap<>();

    public MessageChecker() {
        for (String day : Task.DAYS) {
            dayWords.put(day, wordsForDay(day));
        }
    }

    /** A pattern that finds the text only as whole words: "grab" in "grab 3", not in "grabbed". */
    static String asWholeWords(String pattern) {
        return "(?<![\\w])" + pattern + "(?![\\w])";
    }

    /** The facts this message gets wrong or leaves out (an empty list means it says its answer). */
    public List<String> problems(String message, Answer answer) {
        List<String> wrong = new ArrayList<>();
        if (!saysPlace(message, answer)) {
            wrong.add("place");
        }
        if (!saysQuantity(message, answer)) {
            wrong.add("quantity");
        }
        if (!saysTime(message, answer)) {
            wrong.add("time");
        }
        if (!saysDay(message, answer)) {
            wrong.add("day");
        }
        if (!saysAction(message, answer)) {
            wrong.add("action");
        }
        if (!saysUrgency(message, answer)) {
            wrong.add("urgent");
        }
        return wrong;
    }

    /** True if the phrase appears as whole words ("grab" is in "grab 3", not in "grabbed"). */
    static boolean has(String text, String phrase) {
        return PyRegex.search(asWholeWords(PyRegex.escape(PythonText.lower(phrase))), text);
    }

    /**
     * Where the pattern appears with no negation ("not", "don't", ...) among the {@code window} words before it,
     * in the same part of the sentence, and is not answered "no" right after it ("Urgent? No.", "Urgent: no.").
     * "No" before "delay" and "don't" before "forget" are not negations.
     */
    static List<int[]> plainMatches(String text, String pattern, int window, Pattern answeredNo) {
        List<int[]> spans = new ArrayList<>();
        Matcher match = PyRegex.compile(asWholeWords(pattern)).matcher(text);
        while (match.find()) {
            // the dots of "9 a.m." end no sentence
            String before = AM_PM_DOTS.matcher(text.substring(0, match.start())).replaceAll("$1m");
            List<String> words = PyRegex.findAll(WORD_RUN, PyRegex.afterLastMatch(CLAUSE_END, before));
            words = words.subList(Math.max(0, words.size() - window), words.size());
            List<String> following = new ArrayList<>();
            if (!words.isEmpty()) {
                following.addAll(words.subList(1, words.size()));
                following.add(PythonText.split(match.group()).get(0));
            }
            boolean negated = false;
            for (int i = 0; i < words.size(); i++) {
                negated |= NEGATIONS.contains(words.get(i)) && !NOT_NEGATING_AFTER.contains(following.get(i));
            }
            if (!negated && !PyRegex.matchesAt(answeredNo, text, match.end())) {
                spans.add(new int[] {match.start(), match.end()});
            }
        }
        return spans;
    }

    /** The place appears as whole words ("Pine Road" is not in "Alpine Road"), and no other known place does. */
    boolean saysPlace(String message, Answer answer) {
        String text = PythonText.lower(message);
        if (!has(text, answer.place())) {
            return false;
        }
        List<String> known = new ArrayList<>(PlacesAndPatterns.TRAIN_PLACES);
        known.addAll(PlacesAndPatterns.NEW_PLACES);
        for (String place : known) {
            if (!place.equals(answer.place()) && has(text, place)) {
                return false;
            }
        }
        return true;
    }

    /**
     * The answer's number, and no other number, stands right before the item word ("7 big heavy boxes": at most
     * two words between, and they are not numbers or times). This check covers the item too: another item word
     * makes the message unclear ("2 pallets or boxes"). For one item, "an" counts ("an envelope"), and the plural
     * must not appear: "a parcel pickup for 5 parcels" is not one parcel.
     */
    boolean saysQuantity(String message, Answer answer) {
        String text = PythonText.lower(message);
        for (String item : Task.ITEMS) {
            if (!item.equals(answer.item()) && (has(text, item) || has(text, Phrasebook.plural(item)))) {
                return false;
            }
        }
        if (answer.quantity() == 1 && has(text, Phrasebook.plural(answer.item()))) {
            return false;
        }
        return quantitiesSaid(text, answer.item()).equals(Set.of((long) answer.quantity()));
    }

    /**
     * Every number that stands right before the item word, and any number just before that one: "2 or 3 boxes"
     * and "twenty two boxes" each say two numbers, so the count is unclear. The numbers 1 to 20 count in every
     * form of the phrasebook; bigger ones count too ("25 boxes", "thirty boxes"), so they are not missed.
     */
    Set<Long> quantitiesSaid(String message, String item) {
        String text = DASH_BETWEEN_WORDS.matcher(message).replaceAll(" - ");  // "2-3 boxes": two numbers
        String plural = Phrasebook.plural(item);
        Set<Long> said = new HashSet<>();
        for (int number : Task.QUANTITIES) {
            List<String> nouns = number == 1 ? List.of(item) : List.of(item, plural);
            List<String> phrases = new ArrayList<>(Phrasebook.quantityPhrases(number));
            phrases.addAll(MORE_QUANTITY_PHRASES.getOrDefault(number, List.of()));
            for (String phrase : phrases) {
                for (String noun : nouns) {
                    String pattern = NUMBER_START + PyRegex.escape(phrase) + GAP + "\\s+" + noun + "(?![\\w])";
                    Matcher match = PyRegex.compile(pattern).matcher(text);
                    while (match.find()) {
                        said.add((long) number);
                        said.addAll(numberBefore(text, match.start()));
                    }
                }
            }
        }
        for (String noun : List.of(item, plural)) {  // numbers the loop above does not see
            Matcher match = PyRegex.compile(NUMBER_START + ANY_NUMBER + GAP + "\\s+" + noun + "(?![\\w])")
                .matcher(text);
            while (match.find()) {
                long value = numberValue(match.group(1));
                // "25 boxes"; the "one" of "twenty-one boxes"
                if (value < 1 || value > 20 || (value == 1 && !noun.equals(item))) {
                    said.add(value);
                    said.addAll(numberBefore(text, match.start()));
                }
            }
            Matcher dozens = PyRegex.compile(NUMBER_START + ANY_NUMBER + "\\s+dozen" + GAP + "\\s+" + noun
                                             + "(?![\\w])").matcher(text);
            while (dozens.find()) {
                said.add(12 * numberValue(dozens.group(1)));  // "2 dozen boxes" is 24
            }
        }
        return said;
    }

    /** The number just before position {@code start}, if there is one: in "2 or 3 boxes", the 2 before the 3. */
    static Set<Long> numberBefore(String text, int start) {
        Matcher found = NUMBER_BEFORE.matcher(text.substring(0, start));
        return found.find() ? Set.of(numberValue(found.group(1))) : Set.of();
    }

    /** A number written in digits or as a word: "25" gives 25, "five" 5, "thirty" 30. */
    static long numberValue(String word) {
        if (Character.isDigit(word.codePointAt(0))) {  // digits of every script count, as in Python's int()
            long value = 0;
            for (int c : word.codePoints().toArray()) {
                value = Math.min(HUGE, value * 10 + Character.digit(c, 10));
            }
            return value;
        }
        int index = Phrasebook.NUMBER_WORDS.indexOf(word);
        return index >= 0 ? index : BIG_NUMBERS.get(word);
    }

    /**
     * One of the time's forms appears, and no other time does ("at 2 pm or 4 pm" is unclear). A form with its
     * half of the day ("9 am", "half past 9 in the morning") is enough. A bare clock time up to 12:59 ("9:00")
     * could mean either half, so it counts only if the message never names the other half: "9:00 pm" and "this
     * evening at 9:00" do not say 09:00, and "12:00 tonight" is not noon. The greeting "Good morning" is not about
     * the time ("Good morning, at 12:00" is noon), but "Good evening, at 9:00" stays unclear.
     */
    boolean saysTime(String message, Answer answer) {
        String text = GREETING.matcher(PythonText.lower(message)).replaceAll(" ");
        Set<String> forms = timeForms(answer.hour(), answer.minute());
        // A form counts as whole words, and not as part of a longer clock time: "09:15" is not in "14:09:15".
        List<int[]> spans = new ArrayList<>();
        for (String form : forms) {
            spans.addAll(PyRegex.spans(PyRegex.compile("(?<!\\d:)" + asWholeWords(PyRegex.escape(form)) + "(?!:\\d)"),
                                       text));
        }
        if (spans.isEmpty()) {
            return false;
        }
        for (int[] time : PyRegex.spans(TIME_WORDS, text)) {
            boolean inside = false;
            for (int[] span : spans) {
                inside |= span[0] <= time[0] && time[1] <= span[1];
            }
            if (!inside) {
                return false;
            }
        }
        boolean saysItsHalf = false;
        for (String form : forms) {
            saysItsHalf |= form.chars().anyMatch(c -> c >= 'a' && c <= 'z') && has(text, form);
        }
        if (saysItsHalf || answer.hour() > 12) {  // 13:00 and later: one reading
            return true;
        }
        // Not "am" on its own: "I am" is common, and "12:30 am" is already caught above as a second time.
        List<String> otherHalf = answer.hour() < 12
            ? List.of("pm", "p.m.", "afternoon", "evening", "tonight", "night")
            : List.of("a.m.", "morning", "midnight", "tonight", "night", "evening");
        for (String word : otherHalf) {
            if (has(text, word)) {
                return false;
            }
        }
        return true;
    }

    /** Exactly one day is mentioned, and it is the right one. */
    boolean saysDay(String message, Answer answer) {
        return daysSaid(message).equals(Set.of(answer.day()));
    }

    /**
     * The days a message mentions. "sat" and "sun" are also ordinary words ("the boxes sat there"), so they count
     * only as "Sat", "SAT", "Sun" and "SUN", after a word such as "on", "this" or "or", or in a list of days
     * ("mon/sat", "fri, sat").
     */
    Set<String> daysSaid(String message) {
        String text = PythonText.lower(message);
        Set<String> said = new LinkedHashSet<>();
        for (Map.Entry<String, List<String>> day : dayWords.entrySet()) {
            for (String word : day.getValue()) {
                boolean found;
                if (word.equals("sat") || word.equals("sun")) {
                    found = PyRegex.search(asWholeWords(PythonText.capital(word)), message)
                        || PyRegex.search(asWholeWords(word.toUpperCase(Locale.ROOT)), message)
                        || PyRegex.search(asWholeWords("(?:on|this|next|by|until|till|every|from|for|or)\\s+" + word),
                                          text)
                        || PyRegex.search("[/,&]\\s*" + word + "(?![\\w])", text);
                } else {
                    found = has(text, word);
                }
                if (found) {
                    said.add(day.getKey());
                    break;
                }
            }
        }
        return said;
    }

    /**
     * Exactly one action is plainly named. A cancellation may name what it cancels, right after the cancel word
     * ("cancel the pickup of"), and a return may contain a delivery word ("send them back"); any other mix is
     * unclear ("pick up and deliver", "cancel the pickup and deliver 2 boxes"). Negated words do not count, up to
     * 4 words back ("do not cancel", "we don't need a pickup").
     */
    boolean saysAction(String message, Answer answer) {
        String text = PythonText.lower(message);
        Map<String, List<int[]>> found = new LinkedHashMap<>();
        for (String action : ACTION_WORDS.keySet()) {
            List<int[]> spans = new ArrayList<>();
            for (String pattern : actionPatterns(action)) {
                spans.addAll(plainMatches(text, pattern, 4, ANSWERED_NO));
            }
            found.put(action, spans);
        }
        List<int[]> cancels = found.get("cancel");
        if (!cancels.isEmpty()) {
            if (!answer.action().equals("cancel")) {
                return false;
            }
            for (Map.Entry<String, List<int[]>> other : found.entrySet()) {
                if (other.getKey().equals("cancel")) {
                    continue;
                }
                for (int[] span : other.getValue()) {
                    if (!namedByCancel(text, span, cancels)) {
                        return false;
                    }
                }
            }
            return true;
        }
        List<int[]> deliveries = new ArrayList<>();
        for (int[] span : found.get("delivery")) {  // "send them back" holds a delivery word, but is a return
            boolean insideReturn = false;
            for (int[] back : found.get("return")) {
                insideReturn |= back[0] <= span[0] && span[1] <= back[1];
            }
            if (!insideReturn) {
                deliveries.add(span);
            }
        }
        found.put("delivery", deliveries);
        List<String> named = new ArrayList<>();
        for (Map.Entry<String, List<int[]>> action : found.entrySet()) {
            if (!action.getValue().isEmpty()) {
                named.add(action.getKey());
            }
        }
        return named.equals(List.of(answer.action()));
    }

    /**
     * Whether the action word at {@code span} is what a cancel word cancels: right after the cancel word, with at
     * most 3 words between ("cancel the pickup of", "cancel the 9:30 delivery"), or before a "cancelled", with at
     * most 12 words between ("the delivery of 3 boxes is cancelled"). Always in the same part of the sentence,
     * with no "and" or "then" between. A clock time or "a.m." counts as one word.
     */
    static boolean namedByCancel(String text, int[] span, List<int[]> cancels) {
        for (int[] cancel : cancels) {
            if (close(PythonText.slice(text, cancel[1], span[0]), 3)) {
                return true;
            }
            String word = PythonText.slice(text, cancel[0], cancel[1]);
            if ((word.equals("cancelled") || word.equals("canceled"))
                    && close(PythonText.slice(text, span[1], cancel[0]), 12)) {
                return true;
            }
        }
        return false;
    }

    private static boolean close(String gap, int most) {
        return PyRegex.compile("(?:\\s+(?!(?:and|then|or|but)(?![\\w]))" + ONE_WORD + "){0," + most + "}\\s+")
            .matcher(gap).matches();
    }

    static List<String> actionPatterns(String action) {
        List<String> patterns = new ArrayList<>();
        for (String word : ACTION_WORDS.get(action)) {
            patterns.add(PyRegex.escape(word));
        }
        if (SPLIT_VERBS.containsKey(action)) {
            patterns.add(SPLIT_VERBS.get(action));
        }
        return patterns;
    }

    /**
     * An urgency word counts unless it is negated, up to 6 words before it ("not urgent", "not at all urgent",
     * "we do not need this delivered right away"), or answered "no" after it ("Urgent: no rush").
     */
    boolean saysUrgency(String message, Answer answer) {
        String text = PythonText.lower(message);
        boolean urgent = false;
        for (String word : URGENT_WORDS) {
            urgent |= !plainMatches(text, PyRegex.escape(word), 6, URGENCY_ANSWERED_NO).isEmpty();
        }
        return urgent == answer.urgent();
    }

    /** All the ways a person may write this time, in lower case. Wider than the data maker's own list. */
    public Set<String> timeForms(int hour, int minute) {
        Set<String> forms = new LinkedHashSet<>(Phrasebook.timePhrases(hour, minute));
        int h12 = Phrasebook.twelveHour(hour);
        String ampm = hour < 12 ? "am" : "pm";
        String dotted = hour < 12 ? "a.m." : "p.m.";
        String mm = PythonText.twoDigits(minute);
        String period = Phrasebook.period(hour);
        List<String> clocks = new ArrayList<>(List.of(h12 + ":" + mm, PythonText.twoDigits(h12) + ":" + mm));
        if (minute == 0) {
            clocks.add(Integer.toString(h12));
        }
        for (String clock : clocks) {  // "4:00 pm", "04:00 pm" and "4 pm"
            forms.addAll(List.of(clock + " " + ampm, clock + ampm, clock + " " + dotted, clock + dotted,
                                 clock + " " + period));
        }
        forms.add(hour + ":" + mm);
        for (String clock : List.of(hour + ":" + mm, PythonText.twoDigits(hour) + ":" + mm)) {
            forms.add(clock + " " + period);  // 24-hour time with its part of the day: "17:30 in the evening"
        }
        if (minute == 45 && Phrasebook.quarterToIsClear(hour)) {  // 16:45 is "quarter to 5" in the afternoon
            forms.add("quarter to " + Phrasebook.twelveHour(hour + 1) + " " + period);
        }
        if (hour == 11 && minute == 45) {  // "quarter to 12" alone is unclear; these are not
            forms.addAll(List.of("quarter to noon", "quarter to midday", "quarter to 12 in the morning"));
        }
        if (hour == 12 && minute == 0) {
            forms.add("12 o'clock in the afternoon");
        }
        if (hour == 12 && (minute == 15 || minute == 30)) {  // "quarter past noon", "half past midday"
            String part = minute == 15 ? "quarter" : "half";
            forms.addAll(List.of(part + " past noon", part + " past midday"));
        }
        Set<String> lower = new LinkedHashSet<>();
        for (String form : forms) {
            lower.add(PythonText.lower(form));
        }
        return lower;
    }

    static List<String> wordsForDay(String day) {
        if (day.equals("today")) {
            return List.of("today");
        }
        if (day.equals("tomorrow")) {
            return List.of("tomorrow", "tmrw", "tmr");
        }
        List<String> words = new ArrayList<>(List.of(PythonText.lower(day), PythonText.lower(day.substring(0, 3))));
        switch (day) {
            case "Tuesday":
                words.add("tues");
                break;
            case "Wednesday":
                words.add("weds");
                break;
            case "Thursday":
                words.addAll(List.of("thur", "thurs"));
                break;
            default:
                break;
        }
        return words;
    }
}
