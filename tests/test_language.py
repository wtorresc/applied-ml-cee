"""Exercise report selection, vocabulary filtering and empty prompts without downloads."""

import unittest
from unittest import mock

import cee_l17_transformers as attention
import cee_l19_language_models as language
import numpy as np
import pandas as pd
import torch


class LanguageTest(unittest.TestCase):
    """Check input boundaries shared by the text examples."""

    def test_skipgram_vocabulary(self) -> None:
        """An out-of-vocabulary report must not change the valid word pairs."""
        docs = [["deck", "crack"]]
        index = {"deck": 0, "crack": 1}

        def pairs(reports: list[list[str]]) -> torch.Tensor:
            return attention.skipgram_pairs(reports, index, np.ones(2), np.random.default_rng(1))

        expected = pairs(docs)
        self.assertEqual(expected.dtype, torch.long)
        self.assertEqual(tuple(expected.shape), (2, 2))
        self.assertTrue(torch.equal(pairs([["unknown"], *docs]), expected))

    def test_report_boundary(self) -> None:
        """Use the same word boundary for sampling and extracting a prefix."""
        prefix = "A worker on the upper floor of the building"
        reports = pd.DataFrame({"naics": ["23"], "event": ["43"], "text": [prefix + "—fell."]})
        self.assertEqual(language.attempt_report(reports)["prefix"], prefix + "—")
        with self.assertRaisesRegex(ValueError, "prefix length"):
            language.attempt_report(reports.assign(text="fell"))

    def test_empty_prompt(self) -> None:
        """An empty prompt has no final token and must fail before any model call."""
        with self.assertRaisesRegex(ValueError, "nonempty"):
            language.prefill(mock.Mock(), torch.empty((1, 0), dtype=torch.long))
