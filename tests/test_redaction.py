"""Tests that need PyTorch: window stitching, batching, and the saved model.

The standard-library tests are in tests/test_core.py. Tests that load
models/pii-deberta are skipped when it is absent.
"""

import os
import sys
import unittest
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "NO"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pii_demo.model_redactor import (
    INFERENCE_BATCH_SIZE,
    LABEL2ID,
    MAX_LENGTH,
    WINDOW_OVERLAP,
    ModelRedactor,
    window_starts,
)
from pii_demo.spans import combine_spans, redact_text

class ModelWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model_dir = ROOT / "models" / "pii-deberta"
        if not (model_dir / "model.safetensors").exists():
            raise unittest.SkipTest("saved model is not present")
        from pii_demo.model_redactor import ModelRedactor

        cls.redactor = ModelRedactor(model_dir, device="cpu")

    def test_name_after_the_first_window_is_found(self):
        prefix = "Please review the attached notes before the meeting. " * 90
        name = "Mira Solano"
        email = "mira.solano@example.com"
        text = prefix + f"Contact {name} at {email}."
        token_ids, _offsets = self.redactor._content_encoding(text)
        self.assertGreater(len(token_ids), MAX_LENGTH)
        tail = len(prefix)
        name_at = text.find(name, tail)
        self.assertGreaterEqual(name_at, tail)
        spans = self.redactor.find_spans(text)
        covered = [False] * len(name)
        for span in spans:
            if span["label"] != "NAME" or span["start"] < tail:
                continue
            left = max(span["start"], name_at)
            right = min(span["end"], name_at + len(name))
            for index in range(left, right):
                covered[index - name_at] = True
        self.assertTrue(
            all(covered),
            [(span["label"], text[span["start"] : span["end"]]) for span in spans],
        )

    def test_short_text_still_finds_a_name_and_email(self):
        text = "Please email Jane Doe at jane.doe@example.com tomorrow."
        spans = self.redactor.find_spans(text)
        labels = {span["label"] for span in spans}
        self.assertIn("EMAIL", labels)
        redacted = redact_text(text, combine_spans(text, spans))
        self.assertNotIn("jane.doe@example.com", redacted)


class _FakeTokenizer:
    cls_token_id = 10000
    sep_token_id = 10001
    pad_token_id = 10002

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(
        self,
        text,
        return_offsets_mapping=False,
        truncation=False,
        add_special_tokens=False,
    ):
        ids = []
        offsets = []
        cursor = 0
        for index, part in enumerate(text.split(" ")):
            ids.append(index)
            offsets.append((cursor, cursor + len(part)))
            cursor += len(part) + 1
        return {"input_ids": ids, "offset_mapping": offsets}


class _Logits:
    def __init__(self, logits):
        self.logits = logits


class _FakeModel:
    """Logits keyed by content-token id, so every window agrees on a token."""

    def __init__(self, pred_ids):
        self.pred_ids = list(pred_ids)
        self.config = type("Config", (), {"num_labels": len(LABEL2ID)})()

    def __call__(self, input_ids=None, attention_mask=None):
        import torch

        batch, width = input_ids.shape
        logits = torch.full((batch, width, self.config.num_labels), -8.0)
        for row in range(batch):
            for column in range(width):
                token_id = int(input_ids[row, column])
                if 0 <= token_id < len(self.pred_ids):
                    logits[row, column, self.pred_ids[token_id]] = 8.0
        return _Logits(logits)


def _char_span(start_token, end_token, label):
    """Map a half-open token range onto 'x x x' character offsets."""
    return {
        "start": start_token * 2,
        "end": (end_token - 1) * 2 + 1,
        "label": label,
    }


class StubbedWindowTests(unittest.TestCase):
    def _check(self, pred_ids, expected_spans):
        text = " ".join("x" for _ in pred_ids)
        redactor = ModelRedactor.__new__(ModelRedactor)
        redactor.device = "cpu"
        redactor.tokenizer = _FakeTokenizer()
        redactor.model = _FakeModel(pred_ids)
        stitched = redactor._predict_content(list(range(len(pred_ids))))
        self.assertEqual(stitched, list(pred_ids))
        spans = [
            {"start": span["start"], "end": span["end"], "label": span["label"]}
            for span in redactor.find_spans(text)
        ]
        self.assertEqual(spans, expected_spans)
        for span in spans:
            piece = text[span["start"] : span["end"]]
            self.assertTrue(piece)
            self.assertFalse(piece[0].isspace())
            self.assertFalse(piece[-1].isspace())

    def test_windows_stitch_without_a_saved_model(self):
        window_size = MAX_LENGTH - 2
        name_b = LABEL2ID["B-NAME"]
        name_i = LABEL2ID["I-NAME"]

        with self.subTest("shorter than one window"):
            self._check([0, 0, name_b, name_i, 0], [_char_span(2, 4, "NAME")])

        with self.subTest("exactly one window"):
            exact = [0] * window_size
            exact[-2] = name_b
            exact[-1] = name_i
            self._check(exact, [_char_span(window_size - 2, window_size, "NAME")])

        with self.subTest("one token past a window"):
            plus = [0] * (window_size + 1)
            plus[0] = name_b
            plus[-1] = name_b
            starts = window_starts(len(plus), window_size, WINDOW_OVERLAP)
            self.assertGreater(len(starts), 1)
            self.assertNotIn(window_size, range(starts[0], starts[0] + window_size))
            self._check(
                plus,
                [
                    _char_span(0, 1, "NAME"),
                    _char_span(window_size, window_size + 1, "NAME"),
                ],
            )

        with self.subTest("entity in the last window and one across a boundary"):
            # Enough windows to cross the scorer's batch of 4.
            stride = window_size - WINDOW_OVERLAP
            count = window_size + stride * 4
            multi = [0] * count
            boundary = window_size
            multi[boundary - 2] = name_b
            multi[boundary - 1] = name_i
            multi[boundary] = name_i
            multi[boundary + 1] = name_i
            multi[count - 3] = name_b
            multi[count - 2] = name_i
            starts = window_starts(count, window_size, WINDOW_OVERLAP)
            self.assertGreaterEqual(len(starts), 5)
            self.assertIn(boundary - 2, range(starts[0], starts[0] + window_size))
            self.assertNotIn(boundary + 1, range(starts[0], starts[0] + window_size))
            self.assertNotIn(count - 2, range(starts[0], starts[0] + window_size))
            self.assertIn(count - 2, range(starts[-1], starts[-1] + window_size))
            self._check(
                multi,
                [
                    _char_span(boundary - 2, boundary + 2, "NAME"),
                    _char_span(count - 3, count - 1, "NAME"),
                ],
            )


class StubbedBatchTests(unittest.TestCase):
    def test_batch_matches_one_text_at_a_time(self):
        window_size = MAX_LENGTH - 2
        name_b = LABEL2ID["B-NAME"]
        name_i = LABEL2ID["I-NAME"]
        # Logits are keyed by token id, so mark a name every 37 tokens.
        longest = window_size * 3 + 5
        pred_ids = [0] * longest
        for index in range(0, longest - 1, 37):
            pred_ids[index] = name_b
            pred_ids[index + 1] = name_i
        lengths = [3, 1, window_size, window_size + 1, 40, longest, 2, 0, 12]
        lengths += [5 + index for index in range(INFERENCE_BATCH_SIZE)]
        texts = [" ".join("x" for _ in range(length)) for length in lengths]

        redactor = ModelRedactor.__new__(ModelRedactor)
        redactor.device = "cpu"
        redactor.tokenizer = _FakeTokenizer()
        redactor.model = _FakeModel(pred_ids)

        batched = redactor.find_spans_batch(texts)
        single = [redactor.find_spans(text) for text in texts]
        self.assertEqual(batched, single)
        self.assertEqual(batched[lengths.index(0)], [])
        for length, spans in zip(lengths, batched):
            expected = [
                _char_span(index, min(index + 2, length), "NAME")
                for index in range(0, length, 37)
            ]
            got = [
                {"start": span["start"], "end": span["end"], "label": span["label"]}
                for span in spans
            ]
            self.assertEqual(got, expected, length)


class BatchMemoryTests(unittest.TestCase):
    def test_batches_are_released_and_match_one_at_a_time(self):
        import weakref

        window_size = MAX_LENGTH - 2
        stride = window_size - WINDOW_OVERLAP
        n_windows = 5
        token_count = window_size + stride * (n_windows - 1)
        pred_ids = [0] * token_count
        pred_ids[0] = LABEL2ID["B-NAME"]
        pred_ids[-1] = LABEL2ID["B-EMAIL"]

        class PoisonModel(_FakeModel):
            def __init__(self, ids):
                super().__init__(ids)
                self.calls = 0
                self.batch_shapes = []
                self.previous = None
                self.release_checks = []

            def __call__(self, input_ids=None, attention_mask=None):
                if self.previous is not None:
                    self.previous.zero_()
                    released = weakref.ref(self.previous)
                    self.previous = None
                    self.release_checks.append(released() is None)
                self.batch_shapes.append(tuple(input_ids.shape))
                self.calls += 1
                output = super().__call__(input_ids, attention_mask)
                self.previous = output.logits
                return output

        redactor = ModelRedactor.__new__(ModelRedactor)
        redactor.device = "cpu"
        redactor.tokenizer = _FakeTokenizer()
        redactor.batch_size = 2
        redactor.model = PoisonModel(pred_ids)
        token_ids = list(range(token_count))
        self.assertEqual(redactor._predict_content(token_ids), pred_ids)
        self.assertEqual(redactor.model.calls, 3)
        self.assertEqual(
            [shape[0] for shape in redactor.model.batch_shapes], [2, 2, 1]
        )
        self.assertEqual(redactor.model.release_checks, [True, True])

        redactor.model.previous = None
        alone = ModelRedactor.__new__(ModelRedactor)
        alone.device = "cpu"
        alone.tokenizer = _FakeTokenizer()
        alone.batch_size = 1
        alone.model = _FakeModel(pred_ids)
        self.assertEqual(
            redactor._predict_content(token_ids),
            alone._predict_content(token_ids),
        )

    def test_batch_size_must_be_positive(self):
        with self.assertRaises(ValueError):
            ModelRedactor(batch_size=0)
        with self.assertRaises(ValueError):
            ModelRedactor(batch_size=-4)


class ModelRedactorTextTests(unittest.TestCase):
    def test_redact_uses_the_shared_redaction(self):
        text = "abcdefghij"
        spans = [
            {"start": 0, "end": 5, "label": "A"},
            {"start": 3, "end": 9, "label": "B"},
        ]
        redactor = ModelRedactor.__new__(ModelRedactor)
        self.assertEqual(redactor.redact(text, spans), redact_text(text, spans))
        self.assertEqual(redactor.redact(text, spans), "[A][B]j")

    def test_model_redactor_does_not_memoize_its_arguments(self):
        module = __import__("pii_demo.model_redactor", fromlist=["model_redactor"])
        for name, obj in vars(module).items():
            if hasattr(obj, "cache_info") and hasattr(obj, "cache_clear"):
                self.fail(f"{module.__name__}.{name} memoizes its arguments")


if __name__ == "__main__":
    unittest.main()
