"""The docs must not drift from the repo: every link works, every number comes from its own source, and every
Python example (a line starting with >>>) gives the output the doc shows.

A number in the hand-written docs carries an invisible tag that names its source, for example
`75.5%<!--r1/test_new-->`. Tags:

    <run>/<test>             share of fully right answers in runs/<run>/summary_strict.json (percent)
    <run>/<test>/<field>     share of right values for one field (percent)
    <run>/loss@<step>        the training loss at that step, from runs/<run>/run.json
    <run>/sec_per_step       training seconds / steps done
    <run>/minutes            training seconds / 60
    <run>/seconds            training seconds
    <run>/last_lr            the learning rate at the last step, as a share of its peak (percent)
    <run>/weights            the model's weights, as recorded in run.json
    <run>/examples           examples seen in training
    speed_c1/<kind>/speed    seconds per step in runs/speed_tests_c1.txt
    speed_c1/<kind>/weights  weights in runs/speed_tests_c1.txt
"""
import doctest
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "gemini" / "README.md", ROOT / "tests" / "fixtures" / "README.md",
        *sorted((ROOT / "docs").rglob("*.md"))]
LINK = re.compile(r"\]\(([^)\s]+)\)")
TAGGED = re.compile(r"(\d[\d,]*(?:\.\d+)?)(%?)<!--([\w./@-]+)-->")
UNTAGGED_PERCENT = re.compile(r"(?<![\d.,])(\d+\.\d)%(?!<!--)")


PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def hand_written(doc):
    """The text of a doc without the blocks that make_results.py builds from runs/ (the table and the charts)."""
    return re.sub(r"<!-- (results|charts):start -->.*?<!-- (results|charts):end -->", "", doc.read_text(),
                  flags=re.DOTALL)


def source_value(tag):
    """The number a tag names, written the way the docs write it."""
    parts = tag.split("/")
    if parts[0] == "speed_c1":
        text = (ROOT / "runs" / "speed_tests_c1.txt").read_text()
        blocks = re.findall(r"as (\w+): ([\d,]+) weights.*?\nSPEED ([\d.]+) s", text)
        found = {kind: {"weights": weights, "speed": speed} for kind, weights, speed in blocks}
        return found[parts[1]][parts[2]]
    run_dir = ROOT / "runs" / parts[0]
    if len(parts) == 2 and parts[1].startswith("loss@"):
        step = int(parts[1].removeprefix("loss@"))
        log = json.loads((run_dir / "run.json").read_text())["log"]
        return f"{next(row['loss'] for row in log if row['step'] == step):.4f}"
    if len(parts) == 2 and parts[1] in ("sec_per_step", "minutes", "examples", "seconds", "last_lr", "weights"):
        run = json.loads((run_dir / "run.json").read_text())
        if parts[1] == "last_lr":  # the learning rate at the last step, as a share of its peak
            return f"{100 * run['log'][-1]['lr'] / run['settings']['lr']:.1f}"
        if parts[1] == "weights":
            return run["weights"].split()[0]
        return {"sec_per_step": f"{run['training_seconds'] / run['steps_done']:.2f}",
                "seconds": f"{run['training_seconds']:.1f}",
                "minutes": f"{run['training_seconds'] / 60:.1f}",
                "examples": f"{run['examples_seen']:,}"}[parts[1]]
    result = json.loads((run_dir / "summary_strict.json").read_text())[parts[1]]
    value = result["exact"] if len(parts) == 2 else result["fields"][parts[2]]
    return f"{100 * value:.1f}"


def test_every_relative_link_points_to_a_file_in_the_repo():
    broken = []
    for doc in DOCS:
        for target in LINK.findall(doc.read_text()):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (doc.parent / target.split("#")[0]).exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {target}")
    assert not broken, broken


def test_every_tagged_number_equals_its_source():
    wrong = []
    for doc in DOCS:
        for number, _, tag in TAGGED.findall(hand_written(doc)):
            expected = source_value(tag)
            if number != expected:
                wrong.append(f"{doc.relative_to(ROOT)}: {number} tagged {tag}, but the source says {expected}")
    assert not wrong, wrong


def test_no_percentage_without_a_source_tag():
    untagged = [f"{doc.relative_to(ROOT)}: {p}%" for doc in DOCS for p in UNTAGGED_PERCENT.findall(hand_written(doc))]
    assert not untagged, untagged


def test_the_glossary_is_in_alphabetical_order():
    """Gemini review, round 6: "logits" stood before "load-balancing loss"."""
    words = re.findall(r"^\| \*\*(.+?)\*\* \|", (ROOT / "docs" / "glossary.md").read_text(), flags=re.MULTILINE)
    assert len(words) > 50 and words == sorted(words, key=str.lower)


def test_every_python_example_in_the_docs_runs(monkeypatch):
    """The >>> examples of each doc run in order, sharing one namespace, from the repo folder."""
    monkeypatch.chdir(ROOT)
    failed = []
    for doc in DOCS:
        examples = "\n".join(block for block in PYTHON_BLOCK.findall(doc.read_text()) if ">>>" in block)
        if not examples:
            continue
        test = doctest.DocTestParser().get_doctest(examples, {}, doc.name, str(doc), 0)
        runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
        runner.run(test, out=failed.append)
    assert not failed, "".join(failed)
