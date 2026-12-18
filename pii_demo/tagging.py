"""BIO tags, window positions, and character spans, without PyTorch.

These helpers turn per-token predictions into character spans and choose
the overlapping windows that long text is scored in. They use only the
standard library, so they can be tested without the model stack.
"""

from pii_demo import LABELS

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
