import ast
import subprocess
from importlib.util import resolve_name
from pathlib import Path
from xml.etree import ElementTree

import pytest


def imports(path):
    package = ".".join(path.parent.parts)
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield f"{base}.{alias.name}"


@pytest.mark.parametrize("package, forbidden", [("agent", {"eval"}), ("data", {"eval", "baselines"})])
def test_layer_imports(package, forbidden):
    for path in Path("src", package).rglob("*.py"):
        for name in imports(path):
            parts = name.split(".")
            if parts[0] == "src" and len(parts) > 1:
                assert parts[1] not in forbidden, (path, name)
            if package == "agent":
                assert name != "src.data.paths.HIDDEN", path


def test_architecture_figure():
    assert ElementTree.parse("docs/rsi-architecture.svg").getroot().tag == "{http://www.w3.org/2000/svg}svg"


def test_public_files():
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "data", "results"], text=True)
    for name in paths.split("\0"):
        if not name:
            continue
        path = Path(name)
        assert path.parts[0] == "results" and not path.is_symlink(), path
        if len(path.parts) == 4 and path.match("results/*/figures/*.svg"):
            assert ElementTree.parse(path).getroot().tag == "{http://www.w3.org/2000/svg}svg", path
        else:
            assert len(path.parts) == 3 and path.match("results/*/summary.html"), path
            page = path.read_text().lower()
            assert page.count("<h1>") == 1 and "<title>" in page, path


def test_shared_project_instructions():
    assert Path("AGENTS.md").readlink() == Path("CLAUDE.md")
    instructions = Path("CLAUDE.md").read_text()
    assert len(instructions.splitlines()) < 50
    assert len(instructions.split()) < 500
