"""Run the original notebooks of the book outside Jupyter.

    python oracle/run_reference.py <folder with the unzipped JLee.4.50.software.zip>

`run(name, patch=...)` executes the code cells of a notebook in one namespace. IPython magics are dropped,
plots are not shown and `%run pivot_tools.ipynb` executes the cells of that notebook in the same namespace.
"""

import contextlib
import io
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")


def cells(path):
    notebook = json.loads(Path(path).read_text())
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def clean(code):
    code = re.sub(r"^(\s*)[%!].*$", r"\1pass", code, flags=re.M)
    code = code.replace("plt.show()", "plt.close('all')").replace("fig.show()", "pass")
    return re.sub(r"^sym\.init_printing.*$", "", code, flags=re.M)


def run(folder, name, patch=lambda code: code, stop=None, namespace=None):
    """Execute notebook `name`; `patch` edits the source of each cell, `stop` limits the number of cells."""
    ns = {"display": lambda *a: None, "__name__": "notebook"} if namespace is None else namespace
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for code in cells(Path(folder) / f"{name}.ipynb")[:stop]:
            if "%run pivot_tools.ipynb" in code:
                run(folder, "pivot_tools", namespace=ns)
                continue
            if code.startswith("%reset"):
                continue
            exec(compile(patch(clean(code)), name, "exec"), ns)
    ns["_stdout"] = out.getvalue()
    return ns
