"""Regression tests for course publication and number checks."""

import contextlib
import io
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import check_course
import check_estimators
import diff_numbers
import export_notebooks
import nbformat
import postprocess_pptx
import review_numbers

import common
import math_fallback


class NumberTest(unittest.TestCase):
    """Protect reported counts and the data used to estimate energy."""

    def test_numeric_types(self) -> None:
        """A count must survive comparisons above the float64 precision limit."""
        for old, new in ((2**53, 2**53 + 1), (1, 1.0), (True, 1)):
            self.assertTrue(diff_numbers.diff_leaf(old, new, "count"))
        self.assertFalse(diff_numbers.diff_leaf(1.0, 1.0 + 1e-14, "loss"))

    def test_data_times(self) -> None:
        """Ignore elapsed time while retaining physical durations and ledger entries."""
        self.assertTrue(diff_numbers.ignored("run_end_unix_seconds", "run_end_unix_seconds"))
        self.assertFalse(diff_numbers.ignored("fourier.seconds", "seconds"))
        self.assertFalse(diff_numbers.ignored("ledger.a.minutes", "minutes"))

    def test_key_collision(self) -> None:
        """An integer and its label must not overwrite one another."""
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            common.jsonable({1: 2, "1": 3})


class BuildTest(unittest.TestCase):
    """Catch errors before students open an exported notebook or slide."""

    def test_alias(self) -> None:
        """Use the estimator's canonical name for a renamed import."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.py"
            path.write_text(
                "from sklearn.linear_model import LogisticRegression as LR\nLR()\nLR(C=5)\n"
            )
            self.assertEqual(
                check_estimators.findings(path), [f"{path}:2: LogisticRegression(...) without C"]
            )

    def test_estimator_configuration_before_fit(self) -> None:
        """Accept an explicit setting on a fresh estimator and flag late or missing settings."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.py"
            name = "HistGradientBoostingRegressor"
            path.write_text(
                f"{name}().set_params(early_stopping=False).fit(x, y)\n"
                f"{name}().fit(x, y).set_params(early_stopping=False)\n"
                f"{name}().set_params(max_iter=30)\n"
            )
            self.assertCountEqual(
                check_estimators.findings(path),
                [f"{path}:{line}: {name}(...) without early_stopping" for line in (2, 3)],
            )

    def test_fraction(self) -> None:
        """Keep all of a compound denominator under the fraction bar."""
        fraction = ET.fromstring(
            f'<m:f xmlns:m="{math_fallback.NS["m"]}">'
            '<m:fPr><m:type m:val="lin"/></m:fPr>'
            "<m:num><m:r><m:t>1</m:t></m:r></m:num>"
            "<m:den><m:r><m:t>n+1</m:t></m:r></m:den></m:f>"
        )
        self.assertEqual(math_fallback.omml_latex(fraction), r"\tfrac{1}{n+1}")

    def test_math_characters(self) -> None:
        """A missing value takes a default, while an empty delimiter stays empty."""
        for tag, props, expected in (
            ("d", '<m:begChr m:val=""/><m:endChr/>', "x)"),
            ("acc", "<m:chr/>", "x̂"),
            ("nary", "<m:chr/>", "∫ x"),
        ):
            with self.subTest(tag=tag):
                element = ET.fromstring(
                    f'<m:{tag} xmlns:m="{math_fallback.NS["m"]}">'
                    f"<m:{tag}Pr>{props}</m:{tag}Pr><m:e><m:t>x</m:t></m:e></m:{tag}>"
                )
                self.assertEqual(postprocess_pptx.linear(element), expected)

    def test_incomplete_math_box(self) -> None:
        """Identify the offending slide if the equation has no alternate content."""
        xml = "<mc:AlternateContent><a14:m></a14:m></mc:AlternateContent>"
        with self.assertRaisesRegex(ValueError, "slide 3.*choice"):
            postprocess_pptx.math_boxes(xml, "slide3.xml", "", "", "slide 3")

    def test_missing_file(self) -> None:
        """Give the download and Python derivation in execution order."""
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError) as error:
            common.require(Path(tmp) / "features.npy", "scripts/fetch.sh", "derive.py")
        message = str(error.exception)
        self.assertLess(
            message.index("bash scripts/fetch.sh"), message.index("python scripts/derive.py")
        )

    def test_invalid_export_keeps_last_good_copy(self) -> None:
        """Even a successful process can leave unusable notebook JSON."""
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "lecture.ipynb"
            dest.write_text("previous export")
            for invalid in ("{", "[]", '{"metadata": null}', '{"nbformat":4,"nbformat_minor":5}'):

                def export(
                    cmd: list[str], output: str = invalid, **_kwargs: object
                ) -> subprocess.CompletedProcess:
                    Path(cmd[-1]).write_text(output)
                    return subprocess.CompletedProcess(cmd, 0)

                with (
                    self.subTest(output=invalid),
                    mock.patch.object(export_notebooks, "check_one", return_value=True),
                    mock.patch.object(export_notebooks.subprocess, "run", side_effect=export),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    self.assertFalse(export_notebooks.export_one(dest.with_suffix(".py"), dest))
                    self.assertEqual(dest.read_text(), "previous export")
                    self.assertEqual(list(dest.parent.iterdir()), [dest])


class CourseTest(unittest.TestCase):
    """Distinguish conversion noise from changes to an exercise."""

    def test_export_comparison(self) -> None:
        """Ignore new cell IDs but compare content and reject Python syntax errors."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lecture.ipynb"

            def export(source: str) -> dict:
                cell = nbformat.v4.new_code_cell(source)
                nbformat.write(nbformat.v4.new_notebook(cells=[cell]), path)
                return check_course.notebook_content(path)

            self.assertEqual(export("x = 1"), export("x = 1"))
            self.assertNotEqual(export("x = 1"), export("x = 2"))
            with self.assertRaises(SyntaxError):
                export("x =")


class ReviewTest(unittest.TestCase):
    """Protect the distinction between missing numbers and reviewed evidence."""

    def test_signed_and_repeated(self) -> None:
        """A new minus sign or a missing repetition changes the findings."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            deck = root / "cee_l03_example.md"
            deck.write_text("Loss was 17.32, 17.32 and −17.32.\n", encoding="utf-8")
            table = root / "build" / "fig" / deck.stem / "numbers.json"
            table.parent.mkdir(parents=True)
            table.write_text("{}")
            inventory = root / "number_sources.tsv"
            inventory.write_text(
                "lecture\tlines\tmentions\tkind\tbasis\n"
                "03\t1\t17.32 17.32 −17.32\tExample\tExercise inputs\n",
                encoding="utf-8",
            )
            expected = review_numbers.reviewed(inventory)
            self.assertEqual(expected.total(), 3)
            self.assertEqual(expected, review_numbers.current(root))
            deck.write_text("Loss was 17.32 and 17.32.\n")
            self.assertNotEqual(expected, review_numbers.current(root))
