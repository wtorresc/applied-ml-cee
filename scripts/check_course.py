"""Check the published lecture sets and reproduce notebook exports without writes to them."""

from __future__ import annotations

import ast
import json
import tempfile
from pathlib import Path

import export_notebooks
import nbformat

ROOT = Path(__file__).resolve().parents[1]


def sources(root: Path) -> list[Path]:
    """Find one source and a complete set of published materials per scheduled lecture."""
    notebooks = sorted((root / "notebooks").glob("cee_*.py"))
    numbers = [file.stem.split("_")[1] for file in notebooks]
    if numbers != [f"l{i:02d}" for i in range(1, 29)]:
        raise ValueError(f"expected one notebook per lecture, got {numbers}")
    expected = {file.stem for file in notebooks}
    for pattern in (
        "ipynb/cee_*.ipynb",
        "lectures/cee_*.md",
        "lectures/figures/cee_*.py",
        "lectures/build/cee_*.pdf",
        "lectures/build/cee_*.pptx",
    ):
        actual = {file.stem for file in root.glob(pattern) if file.stat().st_size}
        if actual != expected:
            raise ValueError(
                f"{pattern} differs from notebook sources for {sorted(actual ^ expected)}"
            )
    results = {p.parent.name: p for p in root.glob("lectures/build/fig/cee_*/numbers.json")}
    if results.keys() != expected:
        raise ValueError(f"missing or extra result tables for {sorted(results.keys() ^ expected)}")
    for path in results.values():
        table = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(table, dict) or not table:
            raise ValueError(f"{path} needs a nonempty result object")
    return notebooks


def notebook_content(path: Path) -> dict:
    """Validate a Jupyter export and ignore generated cell identifiers when comparing it."""
    notebook = nbformat.read(path, as_version=nbformat.NO_CONVERT)
    nbformat.validate(notebook)
    for number, cell in enumerate(notebook.cells, start=1):
        cell.pop("id", None)
        if cell.cell_type == "code":
            compile(
                cell.source, f"{path} cell {number}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
            )
    return notebook


def main() -> None:
    """Fail on missing publications, invalid cells or stale notebook exports."""
    with tempfile.TemporaryDirectory() as directory:
        for source in sources(ROOT):
            name = source.with_suffix(".ipynb").name
            fresh = Path(directory) / name
            if not export_notebooks.export_one(source, fresh):
                raise SystemExit(f"Could not export {source}")
            published = ROOT / "ipynb" / name
            if notebook_content(fresh) != notebook_content(published):
                raise SystemExit(f"Stale {published}. Run scripts/export_notebooks.py.")


if __name__ == "__main__":
    main()
