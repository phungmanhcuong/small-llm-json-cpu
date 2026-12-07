package smalljson.support.practicedata;

import java.util.List;

/** The place names and sentence patterns of the practice data (Python: the lists at the top of support/data.py). */
public final class PlacesAndPatterns {
    private PlacesAndPatterns() {
    }

    public static final List<String> TRAIN_PLACES = List.of(
        "North Gate", "Pine Road", "Harbour Street", "Mill Lane", "Station Square", "Lake View", "Oak Avenue",
        "Bridge Road", "Market Hall", "River Park", "Hill Street", "Garden Court", "Kings Yard", "Elm Close",
        "Victoria Dock", "Cedar Point", "Fox Lane", "Rose Terrace", "Maple Drive", "Quarry Road", "Willow Walk",
        "Ash Grove", "Bay Road", "Castle Street");
    public static final List<String> NEW_PLACES = List.of(
        "Kestrel Way", "Lantern Lane", "Marsh Road", "Nettle Street", "Orchard Rise", "Pebble Wharf");

    /** Sentence patterns. {Act} with a capital letter means "start this phrase with a capital". */
    public static final List<String> TRAIN_PATTERNS = List.of(
        "Please {act} {qty} {item} {place} {day} {time}.",
        "Can you {act} {qty} {item} {place} {day} {time}?",
        "Could you {act} {qty} {item} {place} {time} {day}?",
        "{Day} {time}: {act} {qty} {item} {place}.",
        "{Act} {qty} {item} {place} {day} {time}, please.",
        "We'd like you to {act} {qty} {item} {place} {day} {time}.",
        "Need you to {act} {qty} {item} {place} {day} {time}.",
        "Please {act} {qty} {item} {day} {time} {place}.",
        "{Time} {day}, please {act} {qty} {item} {place}.",
        "Can someone {act} {qty} {item} {place}? {Day} {time} is best.",
        "Request: {act} {qty} {item} {place}, {day}, {time}.",
        "I'd like to ask you to {act} {qty} {item} {place} {day} {time}.",
        "Is it possible to {act} {qty} {item} {place} {day} {time}?",
        "Kindly {act} {qty} {item} {place} {time} {day}.",
        "{Day}, {time}. Please {act} {qty} {item} {place}.",
        "Can we get someone to {act} {qty} {item} {place} {day} {time}?",
        "Please arrange to {act} {qty} {item} {place} {day} {time}.",
        "Quick one: {act} {qty} {item} {place} {day} {time}.",
        "Would you {act} {qty} {item} {place} {day} {time}?",
        "We need to {act} {qty} {item} {place} {day} {time}.",
        "Please {act} {qty} {item} {place}. Time: {day} {time}.",
        "{Act} {qty} {item} {place} {time} {day}.",
        "Team, {act} {qty} {item} {place} {day} {time} please.",
        "Our office needs you to {act} {qty} {item} {place} {day} {time}.");
    public static final List<String> NEW_PATTERNS = List.of(
        "Could somebody please {act} {qty} {item} {place}, ideally {day} {time}?",
        "Plan for {day} {time}: {act} {qty} {item} {place}.",
        "Just checking you can {act} {qty} {item} {place} {day} {time}.",
        "Let's {act} {qty} {item} {place} {day} {time}.",
        "Note for the driver: {act} {qty} {item} {place} {time} {day}.",
        "For {day} {time}, we need you to {act} {qty} {item} {place}.",
        "Booking request: {act} {qty} {item} {place}; {day}; {time}.",
        "Any chance you could {act} {qty} {item} {place} {day} {time}?");
}
