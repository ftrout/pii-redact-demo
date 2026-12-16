"""Load a local token-classification model and return character spans."""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from pii_demo import LABELS
from pii_demo.spans import expand_spans, redact_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "pii-deberta"
MAX_LENGTH = 384
WINDOW_OVERLAP = 64
# Windows scored per forward pass. 16 windows of 384 tokens fit easily on a 4090.
INFERENCE_BATCH_SIZE = 16

ID2LABEL = {0: "O"}
LABEL2ID = {"O": 0}
for label in LABELS:
    for prefix in ("B", "I"):
        name = f"{prefix}-{label}"
        LABEL2ID[name] = len(LABEL2ID)
        ID2LABEL[LABEL2ID[name]] = name


def align_labels(text, spans, offsets):
    labels = []
    previous_span = None
    for start, end in offsets:
        if start == end:
            labels.append(-100)
            previous_span = None
            continue
        chosen = None
        best_overlap = 0
        for index, span in enumerate(spans):
            overlap = min(end, span["end"]) - max(start, span["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                chosen = index
        if chosen is None or best_overlap <= 0:
            labels.append(LABEL2ID["O"])
            previous_span = None
            continue
        prefix = "I" if previous_span == chosen else "B"
        labels.append(LABEL2ID[f"{prefix}-{spans[chosen]['label']}"])
        previous_span = chosen
    return labels


def spans_from_predictions(text, offsets, pred_ids):
    spans = []
    current = None
    for (start, end), pred_id in zip(offsets, pred_ids):
        if start == end:
            continue
        label = ID2LABEL.get(int(pred_id), "O")
        if label == "O":
            if current is not None:
                spans.append(current)
                current = None
            continue
        prefix, entity = label.split("-", 1)
        if (
            current is not None
            and current["label"] == entity
            and prefix == "I"
            and start <= current["end"] + 1
        ):
            current["end"] = end
            continue
        if current is not None:
            spans.append(current)
        current = {"start": start, "end": end, "label": entity}
    if current is not None:
        spans.append(current)

    cleaned = []
    for span in spans:
        start, end = span["start"], span["end"]
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            cleaned.append({"start": start, "end": end, "label": span["label"]})
    return cleaned


def window_starts(token_count, window_size, overlap):
    """Start indexes that cover every token, including the final token."""
    if overlap >= window_size:
        raise ValueError(
            f"overlap must be smaller than window_size "
            f"(overlap={overlap}, window_size={window_size})"
        )
    if token_count <= 0:
        return []
    if token_count <= window_size:
        return [0]
    stride = max(1, window_size - overlap)
    starts = list(range(0, token_count - window_size + 1, stride))
    last = token_count - window_size
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


class ModelRedactor:
    def __init__(self, model_dir=None, device=None):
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

    def _score_windows(self, chunks):
        """Logits for each chunk of content token ids, one CPU tensor per chunk.

        Chunks are scored in batches of INFERENCE_BATCH_SIZE. They are sorted by
        length first so a batch holds windows of similar length and pads little.
        """
        results = [None] * len(chunks)
        order = sorted(range(len(chunks)), key=lambda index: len(chunks[index]))
        pad_id = self.tokenizer.pad_token_id
        for batch_start in range(0, len(order), INFERENCE_BATCH_SIZE):
            batch = order[batch_start : batch_start + INFERENCE_BATCH_SIZE]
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
                results[index] = logits[row, 1 : 1 + len(chunks[index])]
        return results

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
        for (text_index, start), chunk, piece in zip(
            owners, chunks, self._score_windows(chunks)
        ):
            sums[text_index][start : start + len(chunk)] += piece
            counts[text_index][start : start + len(chunk)] += 1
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
