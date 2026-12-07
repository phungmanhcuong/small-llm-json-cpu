"""The levels of the code: core (two pages), parts (one file per idea), support (files and jobs), math.

    the core and the parts never use support, and never read or write files
    the parts never use the core
    inside the parts: layers, then the model, then the kinds (never the other way round)
    math uses nothing of the rest
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE_MODULES = {"pathlib", "os.path", "shutil", "tempfile", "io", "glob", "urllib", "zipfile", "tarfile", "sqlite3", "subprocess"}
RULES = [  # (files under, may not import a module that starts with, why)
    ("smalljson/core/", "smalljson.support", "the core never uses support"),
    ("smalljson/parts/", "smalljson.support", "the parts never use support"),
    ("smalljson/parts/", "smalljson.core", "the parts never use the core"),
    ("smalljson/parts/layers/", "smalljson.parts.model", "the layers never use the model"),
    ("smalljson/parts/layers/", "smalljson.parts.kinds", "the layers never use the kinds"),
    ("smalljson/parts/model/", "smalljson.parts.kinds", "the model never uses the kinds"),
    ("smalljson/math/", "smalljson.parts", "math uses nothing of the rest"),
    ("smalljson/math/", "smalljson.core", "math uses nothing of the rest"),
    ("smalljson/math/", "smalljson.support", "math uses nothing of the rest"),
]
NO_FILES = ("smalljson/core/", "smalljson/parts/", "smalljson/math/")


def imported(tree):
    """Every module the code imports, also inside functions."""
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
            names += ["RENAMED" for alias in node.names if alias.asname and alias.name.split(".")[0] == "os"]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # a relative import could hide where it leads
                names.append("RELATIVE")
            else:
                names += [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
    return names


def broken(path, text):
    """The rules that the file at `path` (from the repo root) with this text breaks."""
    tree = ast.parse(text)
    modules = imported(tree)
    found = [why for under, banned, why in RULES if path.startswith(under)
             and any(m == banned or m.startswith(banned + ".") for m in modules)]
    if path.startswith(NO_FILES):
        if any(m.split(".")[0] in FILE_MODULES or m.startswith("os.") for m in modules):
            found.append("no reading or writing of files here")
        if any(isinstance(node, ast.Name) and node.id in ("open", "__import__", "exec", "eval") for node in ast.walk(tree)):
            found.append("no reading or writing of files here")
        # `import os` is allowed for the number of CPU cores only (os.cpu_count, os.environ)
        if any(isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os"
               and node.attr not in ("environ", "cpu_count") for node in ast.walk(tree)):
            found.append("no reading or writing of files here")
        if "RENAMED" in modules:  # `import os as o` would slip past the check above
            found.append("no reading or writing of files here")
        if "RELATIVE" in modules:
            found.append("imports are written in full here, so that the rules can be checked")
    return found


def test_the_levels_hold():
    files = sorted((ROOT / "smalljson").rglob("*.py"))
    assert len(files) > 40
    problems = {str(path.relative_to(ROOT)): broken(path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8"))
                for path in files}
    assert {path: found for path, found in problems.items() if found} == {}


def test_the_check_catches_what_it_should():
    assert broken("smalljson/core/model.py", "import numpy as np\nfrom smalljson.parts.model import KVCache\n") == []
    assert broken("smalljson/support/x.py", "from pathlib import Path\nfrom smalljson.core.training import answers\n") == []
    assert len(broken("smalljson/parts/model/x.py", "from smalljson.core.model import block\n")) == 1
    assert len(broken("smalljson/parts/model/x.py", "from smalljson.core import model\n")) == 1
    assert len(broken("smalljson/core/x.py", "def f():\n    from smalljson.support.data import JsonlFile\n")) == 1
    assert len(broken("smalljson/parts/layers/x.py", "import smalljson.parts.kinds\n")) == 1
    assert len(broken("smalljson/parts/model/x.py", "from smalljson.parts.kinds.kind import ModelKind\n")) == 1
    assert len(broken("smalljson/parts/data/x.py", "from pathlib import Path\n")) == 1
    assert len(broken("smalljson/core/x.py", "text = open('a.txt').read()\n")) == 1
    assert len(broken("smalljson/parts/data/x.py", "import os.path\n")) == 1
    assert len(broken("smalljson/parts/data/x.py", "import os\nos.remove('a')\n")) == 1
    assert len(broken("smalljson/parts/data/x.py", "from os import remove\n")) == 1
    assert len(broken("smalljson/core/x.py", "import os as o\no.remove('a')\n")) == 1
    assert broken("smalljson/parts/training/x.py", "import os\nn = os.cpu_count()\n") == []
    assert len(broken("smalljson/parts/kinds/x.py", "from ..model import Block\n")) == 1
    assert len(broken("smalljson/math/x.py", "from smalljson.parts.layers import Linear\n")) == 1
