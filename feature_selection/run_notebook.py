"""Execute a COPY of the workbook top to bottom; report errors and runtime. Never touches the master file.

Usage:  python run_notebook.py [notebook.ipynb]
Writes the executed copy to _executed/<name>.executed.ipynb (git-ignored).
"""
import sys, time, pathlib
import nbformat
from nbclient import NotebookClient

src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "feature_selection_workbook.ipynb")
nb = nbformat.read(src, as_version=4)
t = time.time()
NotebookClient(nb, timeout=900, kernel_name="python3", allow_errors=True,
               resources={"metadata": {"path": str(src.parent.resolve())}}).execute()
out = src.parent / "_executed" / f"{src.stem}.executed.ipynb"
out.parent.mkdir(exist_ok=True)
nbformat.write(nb, out)

errors = [(i, o.ename, o.evalue) for i, c in enumerate(nb.cells) if c.cell_type == "code"
          for o in c.get("outputs", []) if o.output_type == "error"]
print(f"ran {sum(c.cell_type == 'code' for c in nb.cells)} code cells in {time.time() - t:.0f}s -> {out}")
for i, name, val in errors:
    print(f"  ERROR in cell {i}: {name}: {val[:300]}")
print("no errors" if not errors else f"{len(errors)} error(s)")
sys.exit(1 if errors else 0)
