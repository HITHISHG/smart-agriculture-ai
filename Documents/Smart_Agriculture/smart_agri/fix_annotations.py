"""Prepend 'from __future__ import annotations' to all src .py files that need it."""
from pathlib import Path

root = Path(__file__).parent / "src"
fixed = []

for py in root.rglob("*.py"):
    if "__pycache__" in str(py):
        continue
    text = py.read_text(encoding="utf-8")
    if "from __future__ import annotations" in text:
        continue
    lines = text.splitlines(keepends=True)
    insert_at = 0
    for i, line in enumerate(lines[:3]):
        if line.startswith("#"):
            insert_at = i + 1
        else:
            break
    lines.insert(insert_at, "from __future__ import annotations\n\n")
    py.write_text("".join(lines), encoding="utf-8")
    fixed.append(py.name)

print(f"Fixed {len(fixed)} files: {fixed}")
