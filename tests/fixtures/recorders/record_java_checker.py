"""Record the Gemini checker's verdicts, so the Java version can be checked against the Python one.

    python tests/fixtures/recorders/record_java_checker.py     (from the repo root)

Writes tests/fixtures/java/checker_cases.json. Every verdict is the list of facts the Python checker finds wrong
(MessageChecker.problems), for:
    hand          the cases of tests/test_gemini.py; messages with unusual characters (non-breaking spaces,
                  dashes, curly apostrophes, digits of other scripts), where Python's and Java's regular
                  expressions could disagree; and one message per word of the checker's word lists
    gemini_own    the 600 Gemini messages with their own answers
    gemini_wrong  the same messages with the wrong answers of checker_verdicts.json
    data_own      1,000 code-written messages (test_same, test_new, the first 600 of train) with their answers
    data_wrong    the same messages with their answers shuffled by random.Random(11)
    time_forms    MessageChecker.time_forms for every hour and quarter hour, sorted
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from smalljson import gemini  # after the line above: needs the repo root on the path
from smalljson.parts.data.task import DAYS, Answer
from smalljson.support.data import DatasetBuilder, JsonlFile
from smalljson.support.gemini import MessageChecker

CHECKER = MessageChecker()


def answer(action, quantity, time, item="box", day="today", place="Pine Road", urgent=False):
    return Answer(action, item, quantity, day, time, place, urgent)


PICKUP = Answer("pickup", "parcel", 11, "tomorrow", "13:45", "Castle Street", True)
GOOD = "hey can u grab 11 parcels from Castle Street tmrw at 1:45 pm? it's urgent"
HAND = [  # the cases of tests/test_gemini.py, in its order
    (GOOD, PICKUP),
    ("Please collect eleven big parcels at Castle Street tomorrow, quarter to 2 in the afternoon. ASAP!", PICKUP),
    (GOOD.replace("Castle Street", "Castle Road"), PICKUP),
    (GOOD.replace("11 parcels", "12 parcels"), PICKUP),
    (GOOD.replace("1:45 pm", "1:45 am"), PICKUP),
    (GOOD.replace("tmrw", "on Friday"), PICKUP),
    (GOOD.replace("grab", "deliver").replace("from", "to"), PICKUP),
    (GOOD.replace(" it's urgent", " no rush"), PICKUP),
    (GOOD.replace("tmrw", "tmrw or on Friday"), PICKUP),
    ("deliver 7 boxes to Hill Street on Tue at 4:00pm", answer("delivery", 7, "16:00", day="Tuesday", place="Hill Street")),
    ("cancel 7 boxes at Hill Street on Tuesday at quarter to 5 in the afternoon",
     answer("cancel", 7, "16:45", day="Tuesday", place="Hill Street")),
    ("we need 7 boxes delivered to Hill Street on Tue at 9:00 am",
     answer("delivery", 7, "09:00", day="Tuesday", place="Hill Street")),
    ("7 boxes need picking up at Hill Street on Tuesday at 10:45 am",
     answer("pickup", 7, "10:45", day="Tuesday", place="Hill Street")),
    ("7 boxes need returning from Hill Street on Tue at 1:15 pm",
     answer("return", 7, "13:15", day="Tuesday", place="Hill Street")),
    ("Deliver 2 boxes to North Gate on Monday at 9:00 pm.", answer("delivery", 2, "09:00", day="Monday", place="North Gate")),
    ("Deliver 2 boxes to North Gate on Monday at 9:00 am.", answer("delivery", 2, "09:00", day="Monday", place="North Gate")),
    ("Deliver a dozen boxes to North Gate on Monday at 09:00.", answer("delivery", 1, "09:00", day="Monday", place="North Gate")),
    ("Deliver a big box to North Gate on Monday at 09:00.", answer("delivery", 1, "09:00", day="Monday", place="North Gate")),
    ("Please pick up an envelope from North Gate on Monday at 09:00.",
     answer("pickup", 1, "09:00", item="envelope", day="Monday", place="North Gate")),
    ("Deliver 2 boxes to North Gate on Monday at 09:00. Not urgent.",
     answer("delivery", 2, "09:00", day="Monday", place="North Gate", urgent=True)),
    ("Deliver 2 boxes urgently to North Gate on Monday at 09:00.",
     answer("delivery", 2, "09:00", day="Monday", place="North Gate", urgent=True)),
    ("No, it's urgent: deliver 2 boxes to North Gate on Monday at 09:00.",
     answer("delivery", 2, "09:00", day="Monday", place="North Gate", urgent=True)),
    ("I'm canceling the delivery of 2 boxes at North Gate on Monday at 09:00.",
     answer("cancel", 2, "09:00", day="Monday", place="North Gate")),
    ("Deliver 2 boxes to North Gate on Monday at 09:00, you don't need to knock.",
     answer("delivery", 2, "09:00", day="Monday", place="North Gate")),
    ("Tomorrow at 10 grab 4 boxes from North Gate (10:00 am).", answer("pickup", 10, "10:00", day="tomorrow", place="North Gate")),
    ("Deliver 2 boxes to North Gate tomorrow evening at 9:00.", answer("delivery", 2, "09:00", day="tomorrow", place="North Gate")),
    ("Deliver 2 boxes to North Gate tomorrow at 9:00 tonight.", answer("delivery", 2, "09:00", day="tomorrow", place="North Gate")),
    ("Deliver 2 boxes to North Gate tomorrow at 9am, we close in the evening.",
     answer("delivery", 2, "09:00", day="tomorrow", place="North Gate")),
    ("Pick up 3 boxes that sat at North Gate at 10am.", answer("pickup", 3, "10:00", day="Saturday", place="North Gate")),
    ("pick up 3 boxes from North Gate on sat at 10am", answer("pickup", 3, "10:00", day="Saturday", place="North Gate")),
    ("Pick up 3 boxes at North Gate on Thurs at 10am.", answer("pickup", 3, "10:00", day="Thursday", place="North Gate")),
    ("Deliver 2 boxes to North Gate tomorrow 10am, not at all urgent",
     answer("delivery", 2, "10:00", day="tomorrow", place="North Gate")),
    ("Deliver 2 boxes to North Gate tomorrow 10am, we don't need it asap",
     answer("delivery", 2, "10:00", day="tomorrow", place="North Gate")),
    ("Deliver 2 boxes to North Gate tomorrow 10am with no delay, ASAP",
     answer("delivery", 2, "10:00", day="tomorrow", place="North Gate", urgent=True)),
    ("Pick up 3 boxes from North Gate Monday 10am, do not cancel",
     answer("cancel", 3, "10:00", day="Monday", place="North Gate")),
    ("Deliver 2 boxes to North Gate tomorrow at quarter to noon.",
     answer("delivery", 2, "11:45", day="tomorrow", place="North Gate")),
    ("Deliver 2 boxes to Alpine Road today at 9 am", answer("delivery", 2, "09:00")),
    ("Deliver 2 boxes to Pine Road today at 9 am, near North Gate", answer("delivery", 2, "09:00")),
    ("Please send 3 boxes back to North Gate today at 9 am", answer("return", 3, "09:00", place="North Gate")),
    ("Please send 3 boxes back to North Gate today at 9 am", answer("delivery", 3, "09:00", place="North Gate")),
    ("At 5 pm, box pickup for 3 boxes from North Gate today", answer("pickup", 5, "17:00", place="North Gate")),
    ("Don't forget it's urgent: deliver 2 boxes to North Gate today at 9 am",
     answer("delivery", 2, "09:00", place="North Gate", urgent=True)),
    ("Deliver 2 boxes to North Gate today at 9 am. Urgent? No.", answer("delivery", 2, "09:00", place="North Gate", urgent=True)),
    ("Please send all 3 of these boxes back to North Gate on Monday at 2 pm.",
     answer("delivery", 3, "14:00", day="Monday", place="North Gate")),
    ("Please send all 3 of these boxes back to North Gate on Monday at 2 pm.",
     answer("return", 3, "14:00", day="Monday", place="North Gate")),
    ("Pick up 2 pallets or boxes from North Gate on Monday at 2 pm.", answer("pickup", 2, "14:00", day="Monday", place="North Gate")),
    ("Pick up 2 boxes and 5 pallets from North Gate on Monday at 2 pm.",
     answer("pickup", 2, "14:00", day="Monday", place="North Gate")),
    ("Deliver 3 boxes to North Gate on Monday at 2 pm; we do not need this delivered right away.",
     answer("delivery", 3, "14:00", day="Monday", place="North Gate")),
    ("Deliver 3 boxes to North Gate on Monday at 12:00 tonight.", answer("delivery", 3, "12:00", day="Monday", place="North Gate")),
    ("Deliver 3 boxes to North Gate on Monday at 2 pm or 4 pm.", answer("delivery", 3, "14:00", day="Monday", place="North Gate")),
    ("No rush - deliver 3 boxes to North Gate on Monday at 2 pm.", answer("delivery", 3, "14:00", day="Monday", place="North Gate")),
    ("Deliver 3 boxes to North Gate on Monday at quarter to 9 in the morning.",
     answer("delivery", 3, "09:00", day="Monday", place="North Gate")),
    ("At 09:15 please collect boxes from Pine Road today.", answer("pickup", 15, "09:15")),
    ("Please arrange a parcel pickup for 5 parcels at Pine Road today at 14:00.", answer("pickup", 1, "14:00", item="parcel")),
    ("Deliver 5 boxes or 8 boxes to Pine Road today at 14:00.", answer("delivery", 5, "14:00")),
    ("Please pick up and deliver 3 boxes at Pine Road today at 14:00.", answer("pickup", 3, "14:00")),
    ("Good evening. Please deliver 2 boxes to Pine Road today at 9:00.", answer("delivery", 2, "09:00")),
    ("Please bring 3 boxes to the back door at Pine Road today at 14:00.", answer("delivery", 3, "14:00")),
    ("Please deliver 3 boxes to Pine Road today at 14:00, we don't need them right away.", answer("delivery", 3, "14:00")),
    ("Pick up 5 amazing boxes from Pine Road today at 14:00.", answer("pickup", 5, "14:00")),
    ("Deliver 2 boxes to Pine Road today at 08:30 am.", answer("delivery", 2, "08:30")),
    ("Good morning. Please deliver 2 boxes to Pine Road today at 12:00.", answer("delivery", 2, "12:00")),
    ("Please send a driver to collect 8 boxes from Pine Road today at 14:00.", answer("pickup", 8, "14:00")),
    ("Deliver 2 boxes to Pine Road today at quarter to noon.", answer("delivery", 2, "12:00")),
    ("Deliver 2 boxes to Pine Road today at 9 am or 3 in the afternoon.", answer("delivery", 2, "09:00")),
    ("Deliver 2 or 3 boxes to Pine Road today at 14:00.", answer("delivery", 3, "14:00")),
    ("Deliver twenty two boxes to Pine Road today at 14:00.", answer("delivery", 2, "14:00")),
    ("Bring 3 boxes to Pine Road and call me back today at 14:00.", answer("return", 3, "14:00")),
    ("Deliver 2 boxes to Pine Road today at 14:00. Urgent: no.", answer("delivery", 2, "14:00", urgent=True)),
    ("I am requesting delivery of 2 boxes to Pine Road today at 12:30.", answer("delivery", 2, "12:30")),
    ("Bring 3 boxes to Pine Road and call me back today at 14:00.", answer("delivery", 3, "14:00")),
    ("Deliver 2 boxes to Pine Road today at 14:00. Urgent: no.", answer("delivery", 2, "14:00")),
    ("Deliver 2 boxes to Pine Road today at quarter to noon.", answer("delivery", 2, "11:45")),
    ("Delivery - not urgent: 2 boxes to Pine Road today at 14:00.", answer("delivery", 2, "14:00")),
    ("ASAP - no later than 2 pm: deliver 2 boxes to Pine Road today.", answer("delivery", 2, "14:00", urgent=True)),
    ("Please deliver thirty five boxes to Pine Road today at 14:00.", answer("delivery", 5, "14:00")),
    ("Deliver 5 boxes or 25 boxes to Pine Road today at 14:00.", answer("delivery", 5, "14:00")),
    ("Deliver 2 boxes to Pine Road today at 14:09:15.", answer("delivery", 2, "09:15")),
    ("Deliver 2 boxes to Pine Road today at 9 am or 9:00 in the evening.", answer("delivery", 2, "09:00")),
    ("Please have 3 boxes shipped back to Pine Road today at 14:00.", answer("delivery", 3, "14:00")),
    ("Deliver 2 boxes to Pine Road today at 14:00. Urgent: no rush.", answer("delivery", 2, "14:00", urgent=True)),
    ("Deliver 2 boxes to Pine Road on Friday or SAT at 10am.", answer("delivery", 2, "10:00", day="Friday")),
    ("Cancel the pickup and deliver 2 boxes to Pine Road today at 14:00.", answer("cancel", 2, "14:00")),
    ("Please have 3 boxes shipped back to Pine Road today at 14:00.", answer("return", 3, "14:00")),
    ("We are picking 3 boxes up from Pine Road today at 14:00.", answer("pickup", 3, "14:00")),
    ("Deliver 2 boxes to Pine Road today at 14:00. Urgent: no rush.", answer("delivery", 2, "14:00")),
    ("SAT 10am: deliver 2 boxes to Pine Road.", answer("delivery", 2, "10:00", day="Saturday")),
    ("Please cancel the pickup of 3 boxes at Pine Road today at 14:00.", answer("cancel", 3, "14:00")),
    ("Deliver 2 boxes to Pine Road today at 9 in the morning.", answer("delivery", 2, "09:00")),
    ("We don't need the 9:30 delivery ASAP, bring 3 boxes to Pine Road today at 9:30.",
     answer("delivery", 3, "09:30", urgent=True)),
    ("Deliver 5 boxes, or maybe 2-3 boxes, to Pine Road today at 14:00.", answer("delivery", 5, "14:00")),
    ("Deliver 5 boxes, not twenty-five boxes, to Pine Road today at 14:00.", answer("delivery", 5, "14:00")),
    ("Please deliver half a dozen boxes to Pine Road today at 14:00.", answer("delivery", 12, "14:00")),
    ("We don't need a pickup of 3 boxes at Pine Road today at 14:00.", answer("pickup", 3, "14:00")),
    ("We don't need the 9:30 delivery ASAP, bring 3 boxes to Pine Road today at 9:30.", answer("delivery", 3, "09:30")),
    ("Please deliver half a dozen boxes to Pine Road today at 14:00.", answer("delivery", 6, "14:00")),
    ("We don't need a delivery, please return 3 boxes to Pine Road today at 14:00.", answer("return", 3, "14:00")),
    ("Please cancel the 9:30 delivery of 3 boxes at Pine Road today.", answer("cancel", 3, "09:30")),
    ("Deliver 2 boxes to Pine Road today at 17:30 in the evening.", answer("delivery", 2, "17:30")),
    ("Deliver 2 boxes to Pine Road today at half past noon.", answer("delivery", 2, "12:30")),
    ("Deliver 2 boxes to Pine Road today at 12 o'clock in the afternoon.", answer("delivery", 2, "12:00")),
    ("Thanks for dropping off 3 boxes at Pine Road today at 14:00.", answer("delivery", 3, "14:00")),
    ("We are sending back 3 boxes to Pine Road today at 14:00.", answer("return", 3, "14:00")),
    ("Don't forget to pick up 3 boxes from Pine Road today at 14:00.", answer("pickup", 3, "14:00")),
    ("Deliver 5 boxes or twenty-one boxes to Pine Road on Monday at 9am.", answer("delivery", 5, "09:00", day="Monday")),
    ("We cannot deliver 3 boxes to Pine Road on Monday at 9am.", answer("delivery", 3, "09:00", day="Monday")),
    ("Deliver 3 boxes to Pine Road on Monday at 9am, we can't do urgent.",
     answer("delivery", 3, "09:00", day="Monday", urgent=True)),
    ("Deliver 5 boxes or 2 dozen boxes to Pine Road on Monday at 9am.", answer("delivery", 5, "09:00", day="Monday")),
    ("deliver 5 boxes to pine road mon/sat at 9am", answer("delivery", 5, "09:00", day="Monday")),
    ("Deliver 5 boxes to Pine Road on Monday at 14:00 or half past three.", answer("delivery", 5, "14:00", day="Monday")),
    ("The delivery of 5 boxes to Pine Road on Monday at 9am is cancelled.", answer("cancel", 5, "09:00", day="Monday")),
    ("Deliver one dozen boxes to Pine Road on Monday at 9am.", answer("delivery", 12, "09:00", day="Monday")),
    ("Can't wait: deliver 5 boxes to Pine Road on Monday at 9am, it's urgent.",
     answer("delivery", 5, "09:00", day="Monday", urgent=True)),
]
NBSP, NARROW, EN, EM, CURLY = chr(0xA0), chr(0x202F), chr(0x2013), chr(0x2014), chr(0x2019)
UNUSUAL = [  # characters where Python's and Java's regular expressions could disagree
    ("Deliver 2 boxes to Pine Road today at 9" + NBSP + "am", answer("delivery", 2, "09:00")),
    ("Deliver 2 boxes to Pine Road today at 9" + NARROW + "am", answer("delivery", 2, "09:00")),
    ("Deliver 2" + NBSP + "boxes to Pine" + NBSP + "Road today at 14:00", answer("delivery", 2, "14:00")),
    ("Delivery " + EN + " not urgent: 2 boxes to Pine Road today at 14:00.", answer("delivery", 2, "14:00")),
    ("ASAP" + EM + "no later than 2 pm: deliver 2 boxes to Pine Road today.", answer("delivery", 2, "14:00", urgent=True)),
    ("Deliver 2 boxes to Pine Road today at 14:00, we don" + CURLY + "t need it asap", answer("delivery", 2, "14:00")),
    ("Deliver 5 boxes or twenty" + EN + "one boxes to Pine Road on Monday at 9am.", answer("delivery", 5, "09:00", day="Monday")),
    ("Deliver " + chr(0x663) + " boxes to Pine Road today at 14:00.", answer("delivery", 3, "14:00")),  # Arabic-Indic 3
    ("Deliver " + chr(0xFF13) + " boxes to Pine Road today at 14:00.", answer("delivery", 3, "14:00")),  # full-width 3
    ("Deliver 3 boxes to Pine Road today at " + chr(0x661) + chr(0x664) + ":00.", answer("delivery", 3, "14:00")),
    ("Deliver 3" + chr(0xB2) + " boxes to Pine Road today at 14:00.", answer("delivery", 3, "14:00")),  # 3 squared
    ("Deliver 3 boxes to Pine Road" + chr(0x301) + " today at 14:00.", answer("delivery", 3, "14:00")),  # a mark
    ("Deliver 3 boxes to Pine Road today at 14:00 " + chr(0x1F4E6) + chr(0x200D) + "ok", answer("delivery", 3, "14:00")),
    ("Deliver 3 boxes to Pine Road today at 14:00" + chr(0x1F) + "urgent", answer("delivery", 3, "14:00")),
    ("Deliver 3 boxes to Pine Road today at 14:00 İSTANBUL STRASSE straße", answer("delivery", 3, "14:00")),
    ("Pick up 3 boxes from Pine Road on Sun at 10am under the sun", answer("pickup", 3, "10:00", day="Sunday")),
    ("Pick up 3 boxes from Pine Road on SUN at 10am", answer("pickup", 3, "10:00", day="Sunday")),
    ("Pick up 3 boxes from Pine Road fri, sat at 10am", answer("pickup", 3, "10:00", day="Friday")),
    ("Pick up 3 boxes from Pine Road on café day Tues at 10am", answer("pickup", 3, "10:00", day="Tuesday")),
    ("Pick up 3 boxes from Pine Road on weds at 10 a.m. sharp", answer("pickup", 3, "10:00", day="Wednesday")),
    ("Pick up 3 boxes from Pine Road on Wednesday at 10 a.m., no later", answer("pickup", 3, "10:00", day="Wednesday")),
    ("Cancel 3 boxes at Pine Road tmr at 10:00\tplease", answer("cancel", 3, "10:00", day="tomorrow")),
    ("Return 3 boxes to Pine Road today at 99999999999999999999 pm", answer("return", 3, "14:00")),
    ("Return 99999999999999999999 boxes to Pine Road today at 2 pm", answer("return", 3, "14:00")),
    ("Return 3 dozen boxes to Pine Road today at 2 pm", answer("return", 3, "14:00")),
    ("cancelled: the delivery of 3 boxes at Pine Road today at 2 pm", answer("cancel", 3, "14:00")),
    ("Return 3 boxes to Pine Road today at 2 pm.\n", answer("return", 3, "14:00")),
    ("Deliver 3 boxes" + chr(0xB2) + " to Pine Road today at 14:00.", answer("delivery", 3, "14:00")),
    ("Deliver 3 boxes to Pine Road" + chr(0xBD) + " today at 14:00.", answer("delivery", 3, "14:00")),
    ("Deliver 3 boxes to Pine Road today at 14:00, urgent" + chr(0x2167), answer("delivery", 3, "14:00", urgent=True)),
]


def word_list_cases():
    """One message per word of the checker's word lists, so a word missing in the Java copy changes a verdict."""
    base = "{} 3 boxes at Pine Road today at 14:00"
    cases = [(base.format(word), answer(action, 3, "14:00")) for action, words in gemini.ACTION_WORDS.items()
             for word in words]
    cases += [(base.format("deliver") + f", {word}", answer("delivery", 3, "14:00", urgent=True))
              for word in gemini.URGENT_WORDS]
    cases += [(base.format("deliver") + f", {word} urgent", answer("delivery", 3, "14:00"))  # each negates
              for word in gemini.NEGATIONS]
    cases += [(base.format("deliver") + f", don't {word} urgent", answer("delivery", 3, "14:00", urgent=True))
              for word in gemini.NOT_NEGATING_AFTER]  # "don't" before these negates nothing
    cases += [(f"deliver 3 boxes at Pine Road {word} at 14:00", answer("delivery", 3, "14:00", day=day))
              for day in DAYS for word in CHECKER.words_for_day(day)]
    cases += [(f"deliver {word} boxes at Pine Road today at 14:00", answer("delivery", 3, "14:00"))
              for word in gemini.BIG_NUMBERS]
    return cases


def verdicts(pairs):
    return [CHECKER.problems(message, a) for message, a in pairs]


def main():
    gemini = JsonlFile(ROOT / "gemini" / "gemini_train.jsonl").examples()
    gemini += JsonlFile(ROOT / "gemini" / "gemini_test.jsonl").examples()
    wrong = json.loads((ROOT / "tests" / "fixtures" / "checker_verdicts.json").read_text())["wrong_answers"]
    files = DatasetBuilder(20261206).make_files()
    written = files["test_same"] + files["test_new"] + files["train"][:600]
    shuffled = [e.answer for e in written]
    random.Random(11).shuffle(shuffled)
    pairs = HAND + UNUSUAL + word_list_cases()
    hand = [{"message": m, "answer": a.to_dict(), "problems": p} for (m, a), p in zip(pairs, verdicts(pairs))]
    cases = {
        "hand": hand,
        "gemini_own": verdicts((e.message, e.answer) for e in gemini),
        "gemini_wrong": verdicts((e.message, Answer.from_dict(a)) for e, a in zip(gemini, wrong)),
        "data_own": verdicts((e.message, e.answer) for e in written),
        "data_wrong": verdicts((e.message, a) for e, a in zip(written, shuffled)),
        "time_forms": {f"{h:02d}:{m:02d}": sorted(CHECKER.time_forms(h, m)) for h in range(24) for m in (0, 15, 30, 45)},
    }
    out = ROOT / "tests" / "fixtures" / "java" / "checker_cases.json"
    out.write_text(json.dumps(cases, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(hand)} hand cases; dropped: gemini_own {sum(map(bool, cases['gemini_own']))}, "
          f"gemini_wrong {sum(map(bool, cases['gemini_wrong']))}, data_own {sum(map(bool, cases['data_own']))}, "
          f"data_wrong {sum(map(bool, cases['data_wrong']))}")


if __name__ == "__main__":
    main()
