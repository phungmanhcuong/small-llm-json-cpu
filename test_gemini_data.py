"""The checker must keep a message that says its answer and drop one that gets any fact wrong."""
from gemini_data import problems

ANSWER = {"action": "pickup", "item": "parcel", "quantity": 11, "day": "tomorrow", "time": "13:45",
          "place": "Castle Street", "urgent": True}
GOOD = "hey can u grab 11 parcels from Castle Street tmrw at 1:45 pm? it's urgent"


def test_a_right_message_is_kept():
    assert problems(GOOD, ANSWER) == []
    assert problems("Please collect eleven big parcels at Castle Street tomorrow, quarter to 2 in the afternoon. "
                    "ASAP!", ANSWER) == []


def test_each_wrong_fact_is_caught():
    cases = {
        "place": GOOD.replace("Castle Street", "Castle Road"),
        "quantity": GOOD.replace("11 parcels", "12 parcels"),
        "time": GOOD.replace("1:45 pm", "1:45 am"),
        "day": GOOD.replace("tmrw", "on Friday"),
        "action": GOOD.replace("grab", "deliver").replace("from", "to"),
        "urgent": GOOD.replace(" it's urgent", " no rush"),
    }
    for reason, message in cases.items():
        assert reason in problems(message, ANSWER), (reason, message)


def test_two_days_is_wrong():
    assert "day" in problems(GOOD.replace("tmrw", "tmrw or on Friday"), ANSWER)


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
        assert problems(message, {**base, **extra}) == [], message
