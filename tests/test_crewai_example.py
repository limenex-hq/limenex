"""Tests for examples/crewai_example.ipynb.

Executes the notebook's code cells (skipping the optional CrewAI wiring cell)
so the example stays in sync with the library. No crewai or jupyter
dependency is required.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import json
from pathlib import Path

import pytest

from limenex.__main__ import main as limenex_cli

NOTEBOOK_PATH = (
    Path(__file__).resolve().parent.parent / "examples" / "crewai_example.ipynb"
)

STATE_DIMENSION = "crew_cumulative_spend_usd"

EXPECTED_VERDICTS = [
    ("researcher-agent", 30.0, "ALLOW"),
    ("researcher-agent", 25.0, "ESCALATE"),
    ("researcher-agent", 600.0, "BLOCK"),
    ("procurement-agent", 80.0, "ALLOW"),
    ("procurement-agent", 60.0, "ALLOW"),
    ("procurement-agent", 80.0, "ESCALATE"),
    ("procurement-agent", 600.0, "BLOCK"),
]


def _load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _code_cells(nb: dict) -> list[str]:
    return [
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    ]


def _is_optional(source: str) -> bool:
    return source.lstrip().startswith("# Optional:")


async def _run_cell(source: str, namespace: dict) -> None:
    code = compile(
        source, str(NOTEBOOK_PATH), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
    )
    result = eval(code, namespace)
    if code.co_flags & inspect.CO_COROUTINE:
        await result


class TestNotebookStructure:
    def test_nbformat_and_clean_outputs(self) -> None:
        nb = _load_notebook()
        assert nb["nbformat"] == 4
        assert nb["metadata"]["kernelspec"]["language"] == "python"
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert code_cells
        for cell in code_cells:
            assert cell["outputs"] == []
            assert cell["execution_count"] is None

    def test_all_code_cells_parse(self) -> None:
        sources = _code_cells(_load_notebook())
        assert any(_is_optional(s) for s in sources)
        for source in sources:
            compile(
                source,
                str(NOTEBOOK_PATH),
                "exec",
                flags=ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
            )

    def test_optional_cell_wires_crewai(self) -> None:
        optional = [s for s in _code_cells(_load_notebook()) if _is_optional(s)]
        assert len(optional) == 1
        source = optional[0]
        assert "from crewai import Agent, Crew, Process, Task" in source
        assert "from crewai.tools import tool" in source
        assert "async def researcher_top_up_openai" in source
        assert "async def procurement_top_up_openai" in source


class TestNotebookExecution:
    @pytest.mark.parametrize(
        ("answer", "expected_state"),
        [
            ("n", {"researcher-agent": 30.0, "procurement-agent": 140.0}),
            ("y", {"researcher-agent": 55.0, "procurement-agent": 220.0}),
        ],
    )
    async def test_governed_crew_scenario(
        self,
        answer: str,
        expected_state: dict[str, float],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        prompts: list[str] = []

        def fake_input(prompt: str = "") -> str:
            prompts.append(prompt)
            return answer

        monkeypatch.setattr(builtins, "input", fake_input)

        sources = [s for s in _code_cells(_load_notebook()) if not _is_optional(s)]
        *body, reset_cell = sources
        assert 'write_text("{}"' in reset_cell

        namespace: dict = {"__name__": "__main__"}
        for source in body:
            await _run_cell(source, namespace)

        # Generated policy files are valid
        limenex_dir = tmp_path / ".limenex"
        for name in (
            "policies_crewai_base.yaml",
            "policies_crewai_researcher.yaml",
            "policies_crewai_procurement.yaml",
        ):
            assert limenex_cli(["validate", str(limenex_dir / name)]) == 0

        # Per-agent verdicts
        assert namespace["scenario_results"] == EXPECTED_VERDICTS
        assert len(prompts) == 2
        assert "researcher-agent" in prompts[0]
        assert "procurement-agent" in prompts[1]

        # State tracked independently per agent_id on the shared dimension
        state_path = limenex_dir / "state_crewai.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        assert state == {STATE_DIMENSION: expected_state}

        # Final reset cell clears state
        await _run_cell(reset_cell, namespace)
        assert json.loads(state_path.read_text(encoding="utf-8")) == {}
