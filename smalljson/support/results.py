"""The README results table, built from the files in runs/, so the table cannot drift from the evidence.

runs/<name>/ holds, for each model: run.json (settings, the loss at every step, the training time; missing for the
untrained model), predictions_*.jsonl (every answer to every test message) and summary_strict.json (the scores,
from `evaluate.py --rescore runs/<name>`).
"""
import json
from pathlib import Path

TESTS = ("test_same", "test_new", "gemini_test")
# Plain descriptions of the runs, in the order the table shows them. Text only: every number comes from runs/.
NOTES = {
    "before": "the untrained model, with instructions and 2 worked examples in the prompt",
    "r1": "first training run: code-written data",
    "r2": "run 1 plus 400 messages written by Gemini",
    "r3": "code data v2: made-up place names and more \"quarter to\" times",
    "r4": "both fixes: code data v2 plus the Gemini messages",
    "dense_c1": "comparison 1: dense",
    "loop_v1": "comparison 1: first looped design (it failed)",
    "moe_c1": "comparison 1: mixture of experts",
    "dense_c2": "comparison 2 (fixed code): dense",
    "loop_v2": "comparison 2 (fixed code): gated looped design",
    "moe_c2": "comparison 2 (fixed code): mixture of experts",
    "dense_c3": "comparison 3 (NumPy, no PyTorch): dense",
    "loop_c3": "comparison 3 (NumPy, no PyTorch): gated looped design",
    "moe_c3": "comparison 3 (NumPy, no PyTorch): mixture of experts",
    "dense_java": "comparison 3 in Java (the java/ folder): dense",
    "loop_java": "comparison 3 in Java (the java/ folder): gated looped design",
    "moe_java": "comparison 3 in Java (the java/ folder): mixture of experts",
    "check_same_steps": "check: NumPy with exactly the 139 steps and learning rates of dense_c2",
    "check_same_steps_pytorch": "check: PyTorch with the same 139 steps (version 0.2 before NumPy)",
    "check_nudge_1": "check: NumPy, same steps, start weights changed by 1 part in 10,000",
    "check_nudge_2": "check: as above, with other random changes",
    "check_nudge_pytorch": "check: PyTorch, same steps, start weights changed by 1 part in 10,000",
    "check_exact_math": "check: NumPy, same steps, every number in 64 bits (the exact math)",
}


class RunRecord:
    """One folder of runs/: what was trained, how long, and the scores."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.name = self.folder.name
        self.scores = json.loads((self.folder / "summary_strict.json").read_text(encoding="utf-8"))
        run_file = self.folder / "run.json"
        self.run = json.loads(run_file.read_text(encoding="utf-8")) if run_file.exists() else None

    def kind(self):
        if self.run is None:
            return "dense"
        kind = self.run["settings"].get("arch", "dense")
        if kind == "loop":  # two designs: v1 kept every second layer; v2 adds gated passes
            return "loop v2 (gated)" if "start" in self.run.get("arch", {}) else "loop v1 (half the layers x 2)"
        return kind

    def training_data(self):
        if self.run is None:
            return "nothing"
        settings = self.run["settings"]
        names = {"data": "3,000 code-written", "data_v2": "3,000 code-written v2 (made-up places, more \"quarter to\")"}
        text = names.get(Path(settings["data"]).name, settings["data"])
        return text + " + 400 Gemini-written" if settings.get("extra") else text

    def cells(self):
        trained = [f"{self.run['examples_seen']:,}", f"{self.run['training_seconds'] / 60:.1f} min"] if self.run else \
            ["-", "-"]
        scores = [f"{100 * self.scores[t]['exact']:.1f}%" if t in self.scores else "-" for t in TESTS]
        return [self.name, NOTES.get(self.name, ""), self.kind(), self.training_data(), *trained, *scores]


class GeneratedBlock:
    """Text between two markers in a Markdown file, built from runs/ by a subclass's markdown()."""

    START = END = ""

    def __init__(self, runs, document):
        self.runs, self.document = Path(runs), Path(document)

    def markdown(self):
        raise NotImplementedError

    def updated(self):
        text = self.document.read_text(encoding="utf-8")
        head, rest = text.split(self.START, 1)
        _, tail = rest.split(self.END, 1)
        return f"{head}{self.START}\n{self.markdown()}\n{self.END}{tail}"

    def is_current(self):
        return self.updated() == self.document.read_text(encoding="utf-8")

    def write(self):
        self.document.write_text(self.updated(), encoding="utf-8")


class ResultsTable(GeneratedBlock):
    """The results table of the README and lesson 8. The checks (runs named check_..., which test an explanation
    rather than train a model to use) are listed only where checks=True: in lesson 8."""

    def __init__(self, runs, document, checks=False):
        super().__init__(runs, document)
        self.checks = checks

    START, END = "<!-- results:start -->", "<!-- results:end -->"
    HEADER = ("Run", "What it is", "Kind", "Trained on", "Examples seen", "Training time", "Same patterns",
              "New patterns and places", "Gemini-written")

    def records(self):
        order = list(NOTES)
        folders = [p for p in self.runs.iterdir() if p.is_dir()  # runs/environment.txt is not a run
                   and (self.checks or not p.name.startswith("check_"))]
        folders.sort(key=lambda p: (order.index(p.name) if p.name in order else len(order), p.name))
        return [RunRecord(folder) for folder in folders]

    def markdown(self):
        lines = ["| " + " | ".join(self.HEADER) + " |", "|" + "---|" * len(self.HEADER)]
        lines += ["| " + " | ".join(str(cell) for cell in record.cells()) + " |" for record in self.records()]
        return "\n".join(lines)


class TrainingCharts(GeneratedBlock):
    """Line charts of comparison 2 (the same 8.5 minutes for each kind): the answer loss at every step, and the
    learning rate. Mermaid draws them from the numbers in each run.json."""

    START, END = "<!-- charts:start -->", "<!-- charts:end -->"
    RUN_LABELS = (("dense_c2", "dense"), ("loop_v2", "gated looped"), ("moe_c2", "mixture of experts"))
    LINE_COLOUR = '%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1f6feb"}}}}%%'  # readable when dark

    def chart(self, title, y_name, values, top):
        return "\n".join(["```mermaid", self.LINE_COLOUR, "xychart-beta", f'    title "{title}"',
                          f'    x-axis "training step" 1 --> {len(values)}', f'    y-axis "{y_name}" 0 --> {top}',
                          "    line [" + ", ".join(f"{v:g}" for v in values) + "]", "```"])

    def markdown(self):
        parts = []
        for name, label in self.RUN_LABELS:
            log = RunRecord(self.runs / name).run["log"]
            parts.append(self.chart(f"{label} ({name}): answer loss at each step", "loss",
                                    [row["loss"] for row in log], 2))
        run = RunRecord(self.runs / "dense_c2").run
        peak = run["settings"]["lr"]
        parts.append(self.chart("dense (dense_c2): learning rate as a share of its peak", "share of peak",
                                [round(row["lr"] / peak, 3) for row in run["log"]], 1))
        return "\n\n".join(parts)
