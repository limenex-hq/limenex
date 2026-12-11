"""Check the Python and YAML examples in the stateful user guide."""

import ast
import re
from pathlib import Path

import yaml


def test_stateful_guide_snippets_parse():
    guide = Path(__file__).resolve().parents[1] / "docs" / "stateful.md"
    blocks = re.findall(
        r"^```(python|yaml)[ \t]*\n(.*?)^```[ \t]*$",
        guide.read_text(encoding="utf-8"),
        flags=re.MULTILINE | re.DOTALL,
    )
    assert any(language == "python" for language, _ in blocks)
    for language, source in blocks:
        if language == "python":
            ast.parse(source, filename=str(guide))
        else:
            yaml.safe_load(source)
