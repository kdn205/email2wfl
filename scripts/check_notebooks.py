"""Validate notebook structure and Python cell syntax without downloading models."""
import ast
import json
from pathlib import Path

count = 0
for path in sorted(Path("training").rglob("*.ipynb")):
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4, path
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=str(path))
            assert cell["outputs"] == [], f"Unexpected saved output: {path}"
    count += 1
print(f"Validated {count} notebooks (JSON and Python syntax; training not executed)")
