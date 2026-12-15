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

    def _predict_content(self, token_ids):
        special = self.tokenizer.num_special_tokens_to_add(pair=False)
        window_size = MAX_LENGTH - special
        starts = window_starts(len(token_ids), window_size, WINDOW_OVERLAP)
        label_count = self.model.config.num_labels
        sums = torch.zeros(len(token_ids), label_count, dtype=torch.float32)
        counts = torch.zeros(len(token_ids), dtype=torch.float32)

        windows = []
        for start in starts:
            chunk = token_ids[start : start + window_size]
            windows.append((start, chunk))

        batch_size = 4
        pad_id = self.tokenizer.pad_token_id
        for batch_start in range(0, len(windows), batch_size):
            batch = windows[batch_start : batch_start + batch_size]
            sequences = [self._window_inputs(chunk) for _start, chunk in batch]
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
            with torch.no_grad():
                logits = self.model(**inputs).logits.detach().float().cpu()
            for row, (start, chunk) in enumerate(batch):
                # Position 0 is [CLS]; content tokens follow it.
                piece = logits[row, 1 : 1 + len(chunk)]
                sums[start : start + len(chunk)] += piece
                counts[start : start + len(chunk)] += 1

        counts = counts.clamp(min=1).unsqueeze(1)
        return (sums / counts).argmax(dim=-1).tolist()

    def find_spans(self, text):
        if not text:
            return []
        token_ids, offsets = self._content_encoding(text)
        if not token_ids:
            return []
        pred_ids = self._predict_content(token_ids)
        spans = spans_from_predictions(text, offsets, pred_ids)
        return expand_spans(text, spans)

    def redact(self, text, spans=None):
        if spans is None:
            spans = self.find_spans(text)
        return redact_text(text, spans)
