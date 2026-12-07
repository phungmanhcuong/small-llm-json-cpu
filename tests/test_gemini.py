"""The checker must keep a message that says its answer and drop one that gets any fact wrong."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from smalljson.parts.data.task import Answer
from smalljson.support.data import JsonlFile
from smalljson.support.gemini import GeminiPromptBuilder, GeminiReplies, MessageChecker
from smalljson.support.phrasing import Phrasebook

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
CHECKER = MessageChecker()
ANSWER = Answer("pickup", "parcel", 11, "tomorrow", "13:45", "Castle Street", True)
GOOD = "hey can u grab 11 parcels from Castle Street tmrw at 1:45 pm? it's urgent"


def test_a_right_message_is_kept():
    assert CHECKER.problems(GOOD, ANSWER) == []
    assert CHECKER.problems("Please collect eleven big parcels at Castle Street tomorrow, quarter to 2 in the "
                            "afternoon. ASAP!", ANSWER) == []


def test_each_wrong_fact_is_caught():
    cases = {
        "place": GOOD.replace("Castle Street", "Castle Road"),
        "quantity": GOOD.replace("11 parcels", "12 parcels"),
        "time": GOOD.replace("1:45 pm", "1:45 am"),
        "day": GOOD.replace("tmrw", "on Friday"),
        "action": GOOD.replace("grab", "deliver").replace("from", "to"),
        "urgent": GOOD.replace(" it's urgent", " no rush"),
    }
    for fact, message in cases.items():
        assert CHECKER.problems(message, ANSWER) == [fact], (fact, message)


def test_two_days_is_wrong():
    assert "day" in CHECKER.problems(GOOD.replace("tmrw", "tmrw or on Friday"), ANSWER)


def test_ways_of_writing_that_the_first_checker_wrongly_dropped():
    # Found by reading the 31 messages the first checker dropped: all said their answer.
    base = {"item": "box", "quantity": 7, "day": "Tuesday", "place": "Hill Street", "urgent": False}
    kept = [
        ("deliver 7 boxes to Hill Street on Tue at 4:00pm", {"action": "delivery", "time": "16:00"}),
        ("cancel 7 boxes at Hill Street on Tuesday at quarter to 5 in the afternoon", {"action": "cancel", "time": "16:45"}),
        ("we need 7 boxes delivered to Hill Street on Tue at 9:00 am", {"action": "delivery", "time": "09:00"}),
        ("7 boxes need picking up at Hill Street on Tuesday at 10:45 am", {"action": "pickup", "time": "10:45"}),
        ("7 boxes need returning from Hill Street on Tue at 1:15 pm", {"action": "return", "time": "13:15"}),
    ]
    for message, extra in kept:
        assert CHECKER.problems(message, Answer.from_dict({**base, **extra})) == [], message


def test_still_keeps_every_gemini_message_and_rejects_every_wrong_pair():
    """All 600 Gemini messages with their own answer are kept. Each paired with another message's answer is
    still rejected, for at least the reasons the checker gave before the review rounds. (Round 4 found more
    reasons for 2 pairs: "quarter to 9 in the morning" was taken for 09:00 because it contains "9 in the
    morning". Those pairs were rejected anyway.)"""
    recorded = json.loads((FIXTURES / "checker_verdicts.json").read_text())
    examples = JsonlFile(ROOT / "gemini" / "gemini_train.jsonl").examples()
    examples += JsonlFile(ROOT / "gemini" / "gemini_test.jsonl").examples()
    assert [CHECKER.problems(e.message, e.answer) for e in examples] == recorded["own"]
    wrong = [CHECKER.problems(e.message, Answer.from_dict(a)) for e, a in zip(examples, recorded["wrong_answers"])]
    assert all(set(old) <= set(new) for old, new in zip(recorded["wrong_pair"], wrong))
    assert sum(map(bool, wrong)) == sum(map(bool, recorded["wrong_pair"])) == 599


def test_prompts_are_the_ones_that_were_sent(tmp_path):
    GeminiPromptBuilder().write(tmp_path)
    digest = hashlib.sha256((tmp_path / "answers.jsonl").read_bytes()).hexdigest()
    assert digest == "6f515787cfb2a5958e330c665322f3803ca336d768869cfa72977cfa9265ef5f"
    first = (tmp_path / "prompts" / "slj_r1_data1_u0.md").read_bytes()
    assert hashlib.sha256(first).hexdigest() == "0049a64f7e905d6f0cce4e1a46592b96b955d7969469b61136c2b0afef996294"


def test_replies_are_checked_and_split(tmp_path):
    GeminiPromptBuilder(per_send=2).write(tmp_path, sends=2)
    answers = {row["id"]: Answer.from_dict(row["answer"]) for row in JsonlFile(tmp_path / "answers.jsonl").rows()}

    def say(answer):  # a message that states every fact plainly
        verb = {"pickup": "pick up", "delivery": "deliver", "return": "return", "cancel": "cancel"}[answer.action]
        plural = Phrasebook.item_word(answer.item, answer.quantity)
        return (f"please {verb} {answer.quantity} {plural} at {answer.place} {answer.day} at {answer.time}"
                + (" urgent" if answer.urgent else ""))

    reply = tmp_path / "reply.md"
    reply.write_text("```\n"
                     f"g1_001\t{say(answers['g1_001'])}\n"
                     f"g1_001\tthis second copy is ignored\n"
                     f"g1_002\t{say(answers['g1_002']).replace(answers['g1_002'].place, 'Nowhere Lane')}\n"
                     f"g2_001\t{say(answers['g2_001'])}\n"
                     "```\n")
    kept, report = GeminiReplies(tmp_path / "answers.jsonl").check([reply], train_sends=1)
    assert [e.id for e in kept["train"]] == ["g1_001"] and [e.id for e in kept["test"]] == ["g2_001"]
    assert report["lines"] == 3 and report["kept"] == 2 and report["missing"] == 1
    assert report["dropped"] == 1 and report["failed_checks"] == {"place": 1}


def test_checker_cases_from_the_first_review():
    """Gemini review, round 1: each of these was judged wrongly before."""
    morning = Answer("delivery", "box", 2, "Monday", "09:00", "North Gate", False)
    assert CHECKER.problems("Deliver 2 boxes to North Gate on Monday at 9:00 pm.", morning) == ["time"]
    assert CHECKER.problems("Deliver 2 boxes to North Gate on Monday at 9:00 am.", morning) == []
    one = Answer("delivery", "box", 1, "Monday", "09:00", "North Gate", False)
    assert CHECKER.problems("Deliver a dozen boxes to North Gate on Monday at 09:00.", one) == ["quantity"]
    assert CHECKER.problems("Deliver a big box to North Gate on Monday at 09:00.", one) == []
    envelope = Answer("pickup", "envelope", 1, "Monday", "09:00", "North Gate", False)
    assert CHECKER.problems("Please pick up an envelope from North Gate on Monday at 09:00.", envelope) == []
    urgent = Answer("delivery", "box", 2, "Monday", "09:00", "North Gate", True)
    assert CHECKER.problems("Deliver 2 boxes to North Gate on Monday at 09:00. Not urgent.", urgent) == ["urgent"]
    assert CHECKER.problems("Deliver 2 boxes urgently to North Gate on Monday at 09:00.", urgent) == []
    assert CHECKER.problems("No, it's urgent: deliver 2 boxes to North Gate on Monday at 09:00.", urgent) == []
    cancel = Answer("cancel", "box", 2, "Monday", "09:00", "North Gate", False)
    assert CHECKER.problems("I'm canceling the delivery of 2 boxes at North Gate on Monday at 09:00.", cancel) == []
    assert CHECKER.problems("Deliver 2 boxes to North Gate on Monday at 09:00, you don't need to knock.",
                            morning) == []


def test_a_repeated_reply_message_is_dropped(tmp_path):
    """Gemini review, round 1: two ids with the same words could put one message in both train and test."""
    GeminiPromptBuilder(per_send=2).write(tmp_path, sends=2)
    first = JsonlFile(tmp_path / "answers.jsonl").rows()[0]
    answer = Answer.from_dict(first["answer"])
    verb = {"pickup": "pick up", "delivery": "deliver", "return": "return", "cancel": "cancel"}[answer.action]
    plural = Phrasebook.item_word(answer.item, answer.quantity)
    text = f"please {verb} {answer.quantity} {plural} at {answer.place} {answer.day} at {answer.time}" + \
        (" urgent" if answer.urgent else "")
    reply = tmp_path / "reply.md"
    reply.write_text(f"g1_001\t{text}\ng2_001\t{text.upper()}.\n")
    kept, report = GeminiReplies(tmp_path / "answers.jsonl").check([reply], train_sends=1)
    assert report["failed_checks"].get("repeated") == 1 and report["dropped"] == 1  # the second copy is dropped
    assert len(kept["train"]) + len(kept["test"]) == 1


def test_checker_cases_from_the_second_review():
    """Gemini review, round 2: each of these was judged wrongly before."""
    ten = Answer("pickup", "box", 10, "tomorrow", "10:00", "North Gate", False)
    assert CHECKER.problems("Tomorrow at 10 grab 4 boxes from North Gate (10:00 am).", ten) == ["quantity"]
    nine = Answer("delivery", "box", 2, "tomorrow", "09:00", "North Gate", False)
    assert CHECKER.problems("Deliver 2 boxes to North Gate tomorrow evening at 9:00.", nine) == ["time"]
    assert CHECKER.problems("Deliver 2 boxes to North Gate tomorrow at 9:00 tonight.", nine) == ["time"]
    assert CHECKER.problems("Deliver 2 boxes to North Gate tomorrow at 9am, we close in the evening.", nine) == []
    saturday = Answer("pickup", "box", 3, "Saturday", "10:00", "North Gate", False)
    assert CHECKER.problems("Pick up 3 boxes that sat at North Gate at 10am.", saturday) == ["day"]
    assert CHECKER.problems("pick up 3 boxes from North Gate on sat at 10am", saturday) == []
    thursday = Answer("pickup", "box", 3, "Thursday", "10:00", "North Gate", False)
    assert CHECKER.problems("Pick up 3 boxes at North Gate on Thurs at 10am.", thursday) == []
    calm = Answer("delivery", "box", 2, "tomorrow", "10:00", "North Gate", False)
    assert CHECKER.problems("Deliver 2 boxes to North Gate tomorrow 10am, not at all urgent", calm) == []
    assert CHECKER.problems("Deliver 2 boxes to North Gate tomorrow 10am, we don't need it asap", calm) == []
    rushed = Answer("delivery", "box", 2, "tomorrow", "10:00", "North Gate", True)
    assert CHECKER.problems("Deliver 2 boxes to North Gate tomorrow 10am with no delay, ASAP", rushed) == []
    cancel = Answer("cancel", "box", 3, "Monday", "10:00", "North Gate", False)
    assert CHECKER.problems("Pick up 3 boxes from North Gate Monday 10am, do not cancel", cancel) == ["action"]
    quarter = Answer("delivery", "box", 2, "tomorrow", "11:45", "North Gate", False)
    assert CHECKER.problems("Deliver 2 boxes to North Gate tomorrow at quarter to noon.", quarter) == []


def test_a_dropped_message_does_not_block_a_later_one(tmp_path):
    """Gemini review, round 2: a message dropped for a wrong fact still counted as "seen", so the same words under
    a later id with the right answer were dropped as a repeat. Messages in `avoid` are dropped too."""
    GeminiPromptBuilder(per_send=2).write(tmp_path, sends=1)
    rows = JsonlFile(tmp_path / "answers.jsonl").rows()
    right = Answer.from_dict(rows[1]["answer"])
    verb = {"pickup": "pick up", "delivery": "deliver", "return": "return", "cancel": "cancel"}[right.action]
    text = (f"please {verb} {right.quantity} {Phrasebook.item_word(right.item, right.quantity)} at {right.place} "
            f"{right.day} at {right.time}" + (" urgent" if right.urgent else ""))
    reply = tmp_path / "reply.md"
    reply.write_text(f"g1_001\t{text}\ng1_002\t{text}\n")  # wrong for g1_001's answer, right for g1_002's
    kept, report = GeminiReplies(tmp_path / "answers.jsonl").check([reply], train_sends=1)
    assert [e.id for e in kept["train"]] == ["g1_002"] and report["dropped"] == 1
    kept, report = GeminiReplies(tmp_path / "answers.jsonl", avoid=[text.upper()]).check([reply], train_sends=1)
    assert kept["train"] == [] and report["failed_checks"].get("repeated") == 2  # both lines repeat it


def test_checker_cases_from_the_third_review():
    """Gemini review, round 3: each of these was judged wrongly before."""
    pine = Answer("delivery", "box", 2, "today", "09:00", "Pine Road", False)
    assert CHECKER.problems("Deliver 2 boxes to Alpine Road today at 9 am", pine) == ["place"]
    assert CHECKER.problems("Deliver 2 boxes to Pine Road today at 9 am, near North Gate", pine) == ["place"]
    back = "Please send 3 boxes back to North Gate today at 9 am"
    assert CHECKER.problems(back, Answer("return", "box", 3, "today", "09:00", "North Gate", False)) == []
    assert CHECKER.problems(back, Answer("delivery", "box", 3, "today", "09:00", "North Gate", False)) == ["action"]
    five = Answer("pickup", "box", 5, "today", "17:00", "North Gate", False)
    assert CHECKER.problems("At 5 pm, box pickup for 3 boxes from North Gate today", five) == ["quantity"]
    urgent = Answer("delivery", "box", 2, "today", "09:00", "North Gate", True)
    assert CHECKER.problems("Don't forget it's urgent: deliver 2 boxes to North Gate today at 9 am", urgent) == []
    assert CHECKER.problems("Deliver 2 boxes to North Gate today at 9 am. Urgent? No.", urgent) == ["urgent"]


def test_checker_cases_from_the_fourth_review():
    """Gemini review, round 4: each of these was judged wrongly before."""
    delivery = Answer("delivery", "box", 3, "Monday", "14:00", "North Gate", False)
    back = "Please send all 3 of these boxes back to North Gate on Monday at 2 pm."
    assert CHECKER.problems(back, delivery) == ["action"]
    assert CHECKER.problems(back, Answer("return", "box", 3, "Monday", "14:00", "North Gate", False)) == []
    two = Answer("pickup", "box", 2, "Monday", "14:00", "North Gate", False)
    assert CHECKER.problems("Pick up 2 pallets or boxes from North Gate on Monday at 2 pm.", two) == ["quantity"]
    assert CHECKER.problems("Pick up 2 boxes and 5 pallets from North Gate on Monday at 2 pm.", two) == ["quantity"]
    slow = "Deliver 3 boxes to North Gate on Monday at 2 pm; we do not need this delivered right away."
    assert CHECKER.problems(slow, delivery) == []
    noon = Answer("delivery", "box", 3, "Monday", "12:00", "North Gate", False)
    assert CHECKER.problems("Deliver 3 boxes to North Gate on Monday at 12:00 tonight.", noon) == ["time"]
    assert CHECKER.problems("Deliver 3 boxes to North Gate on Monday at 2 pm or 4 pm.", delivery) == ["time"]
    assert CHECKER.problems("No rush - deliver 3 boxes to North Gate on Monday at 2 pm.", delivery) == []
    nine = Answer("delivery", "box", 3, "Monday", "09:00", "North Gate", False)
    assert CHECKER.problems("Deliver 3 boxes to North Gate on Monday at quarter to 9 in the morning.", nine) == ["time"]


def test_reply_ids_may_have_four_digits():
    assert GeminiReplies.LINE.match("g1_1000\tPick up 3 boxes").group(1) == "g1_1000"


def test_checker_cases_from_the_fifth_review():
    """Round 5 of the Gemini review: each case got the wrong verdict before."""
    def answer(action, quantity, time, item="box"):
        return Answer(action, item, quantity, "today", time, "Pine Road", False)
    unclear = [  # must be dropped
        ("At 09:15 please collect boxes from Pine Road today.", answer("pickup", 15, "09:15")),  # 15 is the minutes
        ("Please arrange a parcel pickup for 5 parcels at Pine Road today at 14:00.", answer("pickup", 1, "14:00", "parcel")),
        ("Deliver 5 boxes or 8 boxes to Pine Road today at 14:00.", answer("delivery", 5, "14:00")),
        ("Please pick up and deliver 3 boxes at Pine Road today at 14:00.", answer("pickup", 3, "14:00")),
        ("Good evening. Please deliver 2 boxes to Pine Road today at 9:00.", answer("delivery", 2, "09:00")),
    ]
    clear = [  # must be kept
        ("Please bring 3 boxes to the back door at Pine Road today at 14:00.", answer("delivery", 3, "14:00")),
        ("Please deliver 3 boxes to Pine Road today at 14:00, we don't need them right away.",
         answer("delivery", 3, "14:00")),
        ("Pick up 5 amazing boxes from Pine Road today at 14:00.", answer("pickup", 5, "14:00")),
        ("Deliver 2 boxes to Pine Road today at 08:30 am.", answer("delivery", 2, "08:30")),
        ("Good morning. Please deliver 2 boxes to Pine Road today at 12:00.", answer("delivery", 2, "12:00")),
        ("Please send a driver to collect 8 boxes from Pine Road today at 14:00.", answer("pickup", 8, "14:00")),
    ]
    assert all(CHECKER.problems(message, a) for message, a in unclear)
    assert [CHECKER.problems(message, a) for message, a in clear] == [[]] * len(clear)


def test_checker_cases_from_the_sixth_review():
    """Round 6 of the Gemini review: each case got the wrong verdict before, except the last three kept ones,
    which show that the new rules leave similar right messages alone."""
    def answer(action, quantity, time, urgent=False):
        return Answer(action, "box", quantity, "today", time, "Pine Road", urgent)
    unclear = [  # must be dropped
        ("Deliver 2 boxes to Pine Road today at quarter to noon.", answer("delivery", 2, "12:00")),  # 11:45
        ("Deliver 2 boxes to Pine Road today at 9 am or 3 in the afternoon.", answer("delivery", 2, "09:00")),
        ("Deliver 2 or 3 boxes to Pine Road today at 14:00.", answer("delivery", 3, "14:00")),
        ("Deliver twenty two boxes to Pine Road today at 14:00.", answer("delivery", 2, "14:00")),
        ("Bring 3 boxes to Pine Road and call me back today at 14:00.", answer("return", 3, "14:00")),
        ("Deliver 2 boxes to Pine Road today at 14:00. Urgent: no.", answer("delivery", 2, "14:00", urgent=True)),
    ]
    clear = [  # must be kept
        ("I am requesting delivery of 2 boxes to Pine Road today at 12:30.", answer("delivery", 2, "12:30")),
        ("Bring 3 boxes to Pine Road and call me back today at 14:00.", answer("delivery", 3, "14:00")),
        ("Deliver 2 boxes to Pine Road today at 14:00. Urgent: no.", answer("delivery", 2, "14:00")),
        ("Deliver 2 boxes to Pine Road today at quarter to noon.", answer("delivery", 2, "11:45")),
        ("Delivery - not urgent: 2 boxes to Pine Road today at 14:00.", answer("delivery", 2, "14:00")),
        ("ASAP - no later than 2 pm: deliver 2 boxes to Pine Road today.", answer("delivery", 2, "14:00", True)),
    ]
    assert [bool(CHECKER.problems(message, a)) for message, a in unclear] == [True] * len(unclear)
    assert [CHECKER.problems(message, a) for message, a in clear] == [[]] * len(clear)


def test_checker_cases_from_the_seventh_review():
    """Round 7 of the Gemini review: each case got the wrong verdict before, except the last two kept ones,
    which show that the new rules leave similar right messages alone."""
    def answer(action, quantity, time, urgent=False, day="today"):
        return Answer(action, "box", quantity, day, time, "Pine Road", urgent)
    unclear = [  # must be dropped
        ("Please deliver thirty five boxes to Pine Road today at 14:00.", answer("delivery", 5, "14:00")),
        ("Deliver 5 boxes or 25 boxes to Pine Road today at 14:00.", answer("delivery", 5, "14:00")),
        ("Deliver 2 boxes to Pine Road today at 14:09:15.", answer("delivery", 2, "09:15")),
        ("Deliver 2 boxes to Pine Road today at 9 am or 9:00 in the evening.", answer("delivery", 2, "09:00")),
        ("Please have 3 boxes shipped back to Pine Road today at 14:00.", answer("delivery", 3, "14:00")),
        ("Deliver 2 boxes to Pine Road today at 14:00. Urgent: no rush.", answer("delivery", 2, "14:00", True)),
        ("Deliver 2 boxes to Pine Road on Friday or SAT at 10am.", answer("delivery", 2, "10:00", day="Friday")),
        ("Cancel the pickup and deliver 2 boxes to Pine Road today at 14:00.", answer("cancel", 2, "14:00")),
    ]
    clear = [  # must be kept
        ("Please have 3 boxes shipped back to Pine Road today at 14:00.", answer("return", 3, "14:00")),
        ("We are picking 3 boxes up from Pine Road today at 14:00.", answer("pickup", 3, "14:00")),
        ("Deliver 2 boxes to Pine Road today at 14:00. Urgent: no rush.", answer("delivery", 2, "14:00")),
        ("SAT 10am: deliver 2 boxes to Pine Road.", answer("delivery", 2, "10:00", day="Saturday")),
        ("Please cancel the pickup of 3 boxes at Pine Road today at 14:00.", answer("cancel", 3, "14:00")),
        ("Deliver 2 boxes to Pine Road today at 9 in the morning.", answer("delivery", 2, "09:00")),
    ]
    assert [bool(CHECKER.problems(message, a)) for message, a in unclear] == [True] * len(unclear)
    assert [CHECKER.problems(message, a) for message, a in clear] == [[]] * len(clear)


def test_checker_cases_from_the_eighth_review():
    """Round 8 of the Gemini review: each case got the wrong verdict before, except the last kept one, which
    shows that the wider negation window leaves "don't forget to pick up" a pickup."""
    def answer(action, quantity, time, urgent=False):
        return Answer(action, "box", quantity, "today", time, "Pine Road", urgent)
    no_rush = "We don't need the 9:30 delivery ASAP, bring 3 boxes to Pine Road today at 9:30."
    half = "Please deliver half a dozen boxes to Pine Road today at 14:00."
    unclear = [  # must be dropped
        (no_rush, answer("delivery", 3, "09:30", urgent=True)),  # the "9:30" hid the "don't" before "ASAP"
        ("Deliver 5 boxes, or maybe 2-3 boxes, to Pine Road today at 14:00.", answer("delivery", 5, "14:00")),
        ("Deliver 5 boxes, not twenty-five boxes, to Pine Road today at 14:00.", answer("delivery", 5, "14:00")),
        (half, answer("delivery", 12, "14:00")),
        ("We don't need a pickup of 3 boxes at Pine Road today at 14:00.", answer("pickup", 3, "14:00")),
    ]
    clear = [  # must be kept
        (no_rush, answer("delivery", 3, "09:30")),
        (half, answer("delivery", 6, "14:00")),
        ("We don't need a delivery, please return 3 boxes to Pine Road today at 14:00.", answer("return", 3, "14:00")),
        ("Please cancel the 9:30 delivery of 3 boxes at Pine Road today.", answer("cancel", 3, "09:30")),
        ("Deliver 2 boxes to Pine Road today at 17:30 in the evening.", answer("delivery", 2, "17:30")),
        ("Deliver 2 boxes to Pine Road today at half past noon.", answer("delivery", 2, "12:30")),
        ("Deliver 2 boxes to Pine Road today at 12 o'clock in the afternoon.", answer("delivery", 2, "12:00")),
        ("Thanks for dropping off 3 boxes at Pine Road today at 14:00.", answer("delivery", 3, "14:00")),
        ("We are sending back 3 boxes to Pine Road today at 14:00.", answer("return", 3, "14:00")),
        ("Don't forget to pick up 3 boxes from Pine Road today at 14:00.", answer("pickup", 3, "14:00")),
    ]
    assert [bool(CHECKER.problems(message, a)) for message, a in unclear] == [True] * len(unclear)
    assert [CHECKER.problems(message, a) for message, a in clear] == [[]] * len(clear)


def test_checker_cases_from_the_ninth_review():
    """Round 9 of the Gemini review: each case got the wrong verdict before, except the last kept one, which
    shows that the new negations leave "Can't wait" alone."""
    def answer(action, quantity, time, urgent=False, day="Monday"):
        return Answer(action, "box", quantity, day, time, "Pine Road", urgent)
    unclear = [  # must be dropped
        ("Deliver 5 boxes or twenty-one boxes to Pine Road on Monday at 9am.", answer("delivery", 5, "09:00")),
        ("We cannot deliver 3 boxes to Pine Road on Monday at 9am.", answer("delivery", 3, "09:00")),
        ("Deliver 3 boxes to Pine Road on Monday at 9am, we can't do urgent.", answer("delivery", 3, "09:00", True)),
        ("Deliver 5 boxes or 2 dozen boxes to Pine Road on Monday at 9am.", answer("delivery", 5, "09:00")),
        ("deliver 5 boxes to pine road mon/sat at 9am", answer("delivery", 5, "09:00")),
        ("Deliver 5 boxes to Pine Road on Monday at 14:00 or half past three.", answer("delivery", 5, "14:00")),
    ]
    clear = [  # must be kept
        ("The delivery of 5 boxes to Pine Road on Monday at 9am is cancelled.", answer("cancel", 5, "09:00")),
        ("Deliver one dozen boxes to Pine Road on Monday at 9am.", answer("delivery", 12, "09:00")),
        ("Can't wait: deliver 5 boxes to Pine Road on Monday at 9am, it's urgent.", answer("delivery", 5, "09:00", True)),
    ]
    assert [bool(CHECKER.problems(message, a)) for message, a in unclear] == [True] * len(unclear)
    assert [CHECKER.problems(message, a) for message, a in clear] == [[]] * len(clear)


def test_text_files_are_read_and_written_as_utf_8(tmp_path):
    """Gemini review, round 9: the prompt files, the reply files and the score summary were read and written in
    the computer's default text encoding, which on Windows is not UTF-8 (a reply with a dash could not be read).
    Python can warn about every such place (-X warn_default_encoding); here a warning is an error."""
    code = (f"from pathlib import Path\n"
            f"from smalljson.parts.evaluation.evaluation import StrictScorer\n"
            f"from smalljson.support.gemini import GeminiPromptBuilder, GeminiReplies\n"
            f"out = Path({str(tmp_path)!r})\n"
            f"GeminiPromptBuilder(per_send=1).write(out, sends=1)\n"
            f"(out / 'reply.md').write_text('g1_001\\treply \\u2014 thanks\\n', encoding='utf-8')\n"
            f"print(list(GeminiReplies(out / 'answers.jsonl').lines([out / 'reply.md'])))\n"
            f"StrictScorer().rescore(out)\n")
    done = subprocess.run([sys.executable, "-X", "warn_default_encoding", "-W", "error::EncodingWarning", "-c", code],
                          capture_output=True, text=True, cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr[-500:]
    assert "g1_001" in done.stdout
