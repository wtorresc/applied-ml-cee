"""Exercise report selection, vocabulary filtering and empty prompts without downloads."""

import unittest
from unittest import mock

import cee_l17_transformers as attention
import cee_l19_language_models as language
import generation
import numpy as np
import pandas as pd
import torch
import transformers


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

    def test_invalid_scoring_batch(self) -> None:
        """A skipped scoring loop must never be reported as zero loss."""
        for batch in (-1, 0, True, 1.5):
            with self.subTest(batch=batch), self.assertRaisesRegex(ValueError, "batch size"):
                language.nll_nats(mock.Mock(), mock.Mock(), ["one report"], batch)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            language.nll_nats(mock.Mock(), mock.Mock(), [])

    def test_missing_prompt_cache(self) -> None:
        """A decoder that discards context must stop before the next chunk."""
        model = mock.Mock()
        model.return_value.past_key_values = None
        with (
            mock.patch.object(language, "PREFILL", 1),
            self.assertRaisesRegex(RuntimeError, "cache"),
        ):
            language.prefill(model, torch.tensor([[3, 5]]))
        model.assert_called_once()
        with self.assertRaisesRegex(TypeError, "integer"):
            language.prefill(model, torch.tensor([[3.2]]))

    def test_prompt_alignment(self) -> None:
        """Reports sharing a cached prefix must have identical instructions."""
        a, b = ("system" + language.USER_TURN + report for report in ("a", "b"))
        head, tails = language.head_and_tails([a, b])
        self.assertEqual([head + tail for tail in tails], [a, b])
        for prompts in ([], [a, "other" + b], ["no user turn"]):
            with self.subTest(prompts=prompts), self.assertRaises(ValueError):
                language.head_and_tails(prompts)


class TransformerInputTest(unittest.TestCase):
    """Protect the one-to-one matches in the image and text experiments."""

    def test_mask_per_report(self) -> None:
        """Two masks in one report cannot stand in for another report's missing mask."""
        ids = torch.tensor([[2, 3, 3], [2, 1, 0]])
        with self.assertRaisesRegex(ValueError, "each tokenized report"):
            attention.mask_positions(ids, 3)
        ids = torch.tensor([[2, 3, 0], [3, 1, 0]])
        self.assertEqual(attention.mask_positions(ids, 3).tolist(), [[0, 1], [1, 0]])
        with self.assertRaisesRegex(ValueError, "token IDs"):
            attention.mask_positions(ids.float(), 3)

    def test_invalid_blocks(self) -> None:
        """Repeated or negative indices silently reuse the same block in torch."""
        image = torch.arange(48).reshape(3, 4, 4)
        for perm in ([0, 1, 1, 3], [0, 1, 2, -1], [0.0, 1, 2, 3], [[0, 1], [2, 3]]):
            with self.subTest(perm=perm), self.assertRaisesRegex(ValueError, "permutation"):
                attention.shuffle_blocks(image, np.array(perm), 2)
        with self.assertRaisesRegex(ValueError, "divide"):
            attention.shuffle_blocks(image, np.array([0]), 3)

    def test_shuffle_round_trip(self) -> None:
        """Moving whole blocks and undoing the permutation restores every channel."""
        x = torch.arange(48).reshape(3, 4, 4)
        perm = np.array([3, 2, 0, 1], dtype=np.uint8)
        y = attention.shuffle_blocks(x, perm, 2)
        self.assertTrue(torch.equal(y[:, :2, :2], x[:, 2:, 2:]))
        self.assertTrue(torch.equal(x, attention.shuffle_blocks(y, np.argsort(perm), 2)))
        reverse = np.arange(4)[::-1]
        y = attention.shuffle_blocks(x, reverse, 2)
        self.assertTrue(torch.equal(x, attention.shuffle_blocks(y, reverse, 2)))


class RetrievalTest(unittest.TestCase):
    """Check section recall using a fixed ranking, including score ties."""

    def test_tied_sections_fill_only_k_places(self) -> None:
        """Exclude the citing section first, then break ties in document order."""
        scores = np.array([[1, 3, 1, 1], [1, 1, 3, 1], [1, 1, 1, 3]])
        targets = np.array([0, 1, 2])
        citing = np.array([1, 2, 3])
        actual = language.recall_at(scores, targets, citing, range(1, 4))
        np.testing.assert_allclose(actual, [1 / 3, 2 / 3, 1])

    def test_invalid_references(self) -> None:
        """Negative indices, self-citations and non-finite scores cannot count as hits."""
        scores = np.array([[0.2, 0.9]])
        citing = np.array([1])
        for target in ([-1], [2], [0.0], [1], []):
            with self.subTest(target=target), self.assertRaises(ValueError):
                language.recall_at(scores, np.array(target), citing, range(1, 2))
        with self.assertRaisesRegex(ValueError, "finite"):
            language.recall_at(scores * np.nan, np.array([0]), citing, range(1, 2))


class GenerationTest(unittest.TestCase):
    """Verify the decoder shared by Lectures 19 and 25 on CPU."""

    def setUp(self) -> None:
        """Encode a single two-token prompt with no external vocabulary."""
        self.inputs = transformers.BatchEncoding({"input_ids": torch.tensor([[3, 4]])})

    def test_greedy_decoder(self) -> None:
        """A tiny random decoder emits only the requested continuation."""
        config = transformers.GPT2Config(
            vocab_size=8,
            n_embd=8,
            n_layer=1,
            n_head=1,
            n_positions=8,
            bos_token_id=1,
            eos_token_id=None,
            pad_token_id=0,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = generation.prepare_decoder(
                transformers.GPT2LMHeadModel(config), torch.device("cpu")
            )
            self.assertFalse(model.training)
            tokens = generation.generate_tokens(model, self.inputs, max_new_tokens=2)
            self.assertEqual(len(tokens), 2)
            self.assertEqual(
                tokens, generation.generate_tokens(model, self.inputs, max_new_tokens=2)
            )

    def test_invalid_output(self) -> None:
        """Reject the wrong batch, a mismatched prompt and an empty continuation."""
        for out in (
            torch.tensor([[3, 4]]),
            torch.tensor([[3, 5, 6]]),
            torch.ones(2, 3),
            torch.tensor([[3.0, 4.0, 1.2]]),
        ):
            model = mock.Mock(generate=mock.Mock(return_value=out))
            with self.subTest(out=out), self.assertRaises(RuntimeError):
                generation.generate_tokens(model, self.inputs)
