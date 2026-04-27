from pathlib import Path
import unittest

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


class TestPretrain19ReferenceNotebook(unittest.TestCase):
    def test_executes_without_errors(self):
        notebook_path = (
            Path(__file__).resolve().parents[1] / "pretrain19_reference_notebook.ipynb"
        )
        self.assertTrue(notebook_path.exists(), "Notebook file is missing")

        with notebook_path.open("r", encoding="utf-8") as handle:
            notebook = nbformat.read(handle, as_version=4)

        executor = ExecutePreprocessor(timeout=600, kernel_name="python3")
        executor.preprocess(
            notebook,
            {"metadata": {"path": str(notebook_path.parent)}},
        )


if __name__ == "__main__":
    unittest.main()
