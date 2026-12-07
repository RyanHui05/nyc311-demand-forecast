"""Tiny helper: assemble a notebook from markdown/code strings, execute it top to bottom, save it.
Executing on every build guarantees that every number shown in the notebook came from a real run."""
import os, asyncio, sys
import nbformat as nbf
from nbclient import NotebookClient

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class NB:
    def __init__(self):
        self.nb = nbf.v4.new_notebook()
        self.nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}

    def md(self, s):
        self.nb.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s):
        self.nb.cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    def run_and_save(self, path, timeout=3600):
        d = os.path.dirname(path)
        os.makedirs(d, exist_ok=True)
        NotebookClient(self.nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": d}}).execute()
        nbf.write(self.nb, path)
        print("executed and saved", path)
