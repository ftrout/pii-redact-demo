"""Load a local token-classification model and return character spans."""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from pii_demo.spans import expand_spans, redact_text

# Re-exported so scripts/train.py and existing imports keep working.
from pii_demo.tagging import (  # noqa: F401
    ID2LABEL,
    LABEL2ID,
    MAX_LENGTH,
    WINDOW_OVERLAP,
    align_labels,
    spans_from_predictions,
    window_starts,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "pii-deberta"
# Windows scored per forward pass. 16 windows of 384 tokens are a small batch
# beside a 4090, but that size was not run on the saved model or on a GPU.
# ModelRedactor(..., batch_size=N) and scripts/evaluate.py --batch-size override it.
INFERENCE_BATCH_SIZE = 16


def _checked_batch_size(batch_size):
    if batch_size is None:
        return INFERENCE_BATCH_SIZE
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1 (got {batch_size})")
    return batch_size


class ModelRedactor:
    def __init__(self, model_dir=None, device=None, batch_size=None):
        self.batch_size = _checked_batch_size(batch_size)
        model_dir = str(model_dir or DEFAULT_MODEL)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, local_files_only=True, use_fast=True
        )
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_dir, local_files_only=True
        )
        self.model.float()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        self.model.eval()

    def _content_encoding(self, text):
        encoded = self.tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=False,
            add_special_tokens=False,
        )
        return encoded["input_ids"], encoded["offset_mapping"]

    def _window_inputs(self, token_ids):
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        return [cls_id, *token_ids, sep_id]

    def _window_size(self):
        return MAX_LENGTH - self.tokenizer.num_special_tokens_to_add(pair=False)

    def _score_windows(self, chunks, owners, sums, counts):
        """Add each window's class scores into sums and counts.

        Chunks are sorted by length and scored batch_size at a time, so a batch
        holds windows of similar length and pads little. Each window is added
        before the next batch is built. A row slice is a view of that whole
        batch tensor, so the slice is not stored.
        """
        if not chunks:
            return
        batch_size = _checked_batch_size(getattr(self, "batch_size", None))
        order = sorted(range(len(chunks)), key=lambda index: len(chunks[index]))
        pad_id = self.tokenizer.pad_token_id
        for batch_start in range(0, len(order), batch_size):
            batch = order[batch_start : batch_start + batch_size]
            sequences = [self._window_inputs(chunks[index]) for index in batch]
            width = max(len(sequence) for sequence in sequences)
            input_ids = []
            attention = []
            for sequence in sequences:
                pad = width - len(sequence)
                input_ids.append(sequence + [pad_id] * pad)
                attention.append([1] * len(sequence) + [0] * pad)
            inputs = {
                "input_ids": torch.tensor(input_ids, device=self.device),
                "attention_mask": torch.tensor(attention, device=self.device),
            }
            with torch.inference_mode():
                logits = self.model(**inputs).logits.float().cpu()
                for row, index in enumerate(batch):
                    # Position 0 is [CLS]; content tokens follow it.
                    length = len(chunks[index])
                    piece = logits[row, 1 : 1 + length]
                    text_index, start = owners[index]
                    sums[text_index][start : start + length] += piece
                    counts[text_index][start : start + length] += 1
                # The loop variable would keep a view of this batch alive.
                del piece
            del logits

    def _predict_many(self, token_id_lists):
        """Predicted label ids per text. Windows from all texts share batches."""
        window_size = self._window_size()
        label_count = self.model.config.num_labels
        owners = []
        chunks = []
        for text_index, token_ids in enumerate(token_id_lists):
            for start in window_starts(len(token_ids), window_size, WINDOW_OVERLAP):
                owners.append((text_index, start))
                chunks.append(token_ids[start : start + window_size])
        sums = [
            torch.zeros(len(token_ids), label_count, dtype=torch.float32)
            for token_ids in token_id_lists
        ]
        counts = [
            torch.zeros(len(token_ids), dtype=torch.float32)
            for token_ids in token_id_lists
        ]
        self._score_windows(chunks, owners, sums, counts)
        predictions = []
        for total, count in zip(sums, counts):
            count = count.clamp(min=1).unsqueeze(1)
            predictions.append((total / count).argmax(dim=-1).tolist())
        return predictions

    def _predict_content(self, token_ids):
        return self._predict_many([token_ids])[0]

    def find_spans_batch(self, texts):
        """Spans for each text. Faster than calling find_spans once per text."""
        encodings = [
            self._content_encoding(text) if text else ([], []) for text in texts
        ]
        predictions = self._predict_many([token_ids for token_ids, _ in encodings])
        results = []
        for text, (_token_ids, offsets), pred_ids in zip(texts, encodings, predictions):
            if not pred_ids:
                results.append([])
                continue
            spans = spans_from_predictions(text, offsets, pred_ids)
            results.append(expand_spans(text, spans))
        return results

    def find_spans(self, text):
        return self.find_spans_batch([text])[0]

    def redact(self, text, spans=None):
        if spans is None:
            spans = self.find_spans(text)
        return redact_text(text, spans)
