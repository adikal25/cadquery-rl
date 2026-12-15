# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "ipykernel==6.29.5",
#   "nbconvert==7.16.6",
#   "numpy==1.26.4",
#   "matplotlib==3.10.3",
# ]
# ///
"""Execute the results notebook in an isolated environment and export it to HTML."""

import os
import sys
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent


def main() -> None:
    # Prefer the locked ipykernel over any user-installed python3 kernelspec.
    os.environ["JUPYTER_PATH"] = str(Path(sys.prefix) / "share/jupyter")
    notebook = nbformat.read(ROOT / "notebooks/experiments.ipynb", as_version=4)
    ExecutePreprocessor(timeout=120, kernel_name="python3").preprocess(
        notebook, {"metadata": {"path": str(ROOT)}}
    )
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            if output.output_type == "stream" and output.name == "stdout":
                print(output.text, end="")
    html, _ = HTMLExporter(exclude_input=True).from_notebook_node(notebook)
    target = ROOT / "results.html"
    target.write_text(html, encoding="utf-8")
    print(f"Verified dev results. Open {target.as_uri()}")


if __name__ == "__main__":
    main()
