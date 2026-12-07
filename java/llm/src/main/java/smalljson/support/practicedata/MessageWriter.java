package smalljson.support.practicedata;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import smalljson.math.random.PythonRandom;
import smalljson.parts.data.Answer;
import smalljson.text.PythonText;

/** Step 2 of making data: write one message that says exactly the given answer, in a random style. */
public class MessageWriter {
    static final List<String> GREETINGS = List.of("", "", "Hi! ", "Hello team. ", "Hey there. ", "Good morning. ");
    static final List<String> URGENT = List.of(" It's urgent.", " ASAP please.", " Please do it as soon as possible.",
                                               " Right away please.", " This is urgent.");
    static final List<String> NOT_URGENT = List.of("", "", "", " No rush.");
    static final List<String> THANKS = List.of("", "", " Thanks!", " Thank you.", " Cheers.");

    private final List<String> patterns;

    public MessageWriter(List<String> patterns) {
        this.patterns = patterns;
    }

    /** One message for the answer. The random draws happen in exactly the Python version's order. */
    public String write(PythonRandom rng, Answer answer, boolean quarterTo) {
        List<String> times = Phrasebook.timePhrases(answer.hour(), answer.minute());
        String quarterToPhrase = times.stream().filter(t -> t.startsWith("quarter to")).findFirst().orElse(null);
        if (quarterTo && quarterToPhrase == null) {
            throw new IllegalArgumentException(answer.time() + " cannot be said as \"quarter to ...\"");
        }
        Map<String, String> words = new LinkedHashMap<>();
        words.put("act", rng.choice(Phrasebook.verbs(answer.action())));
        words.put("qty", rng.choice(Phrasebook.quantityPhrases(answer.quantity())));
        words.put("item", Phrasebook.itemWord(answer.item(), answer.quantity()));
        words.put("place", rng.choice(Phrasebook.placeWords(answer.action())) + " " + answer.place());
        words.put("day", rng.choice(Phrasebook.dayPhrases(answer.day())));
        words.put("time", "at " + (quarterTo ? quarterToPhrase : rng.choice(times)));
        for (Map.Entry<String, String> word : new ArrayList<>(words.entrySet())) {  // {Act}: "Pick up" for "pick up"
            words.put(PythonText.capital(word.getKey()), PythonText.capital(word.getValue()));
        }
        String body = PythonText.format(rng.choice(patterns), words);
        String message = rng.choice(GREETINGS) + body + rng.choice(answer.urgent() ? URGENT : NOT_URGENT)
            + rng.choice(THANKS);
        if (rng.random() < 0.15) {
            message = PythonText.lower(message);  // people often type in lower case
        } else if (rng.random() < 0.1) {
            message = PythonText.rstrip(message, ".");
        }
        return message;
    }
}
