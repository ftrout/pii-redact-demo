"""Score a redactor with entity-level precision, recall, and F1."""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pii_demo import LABELS


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def iou(a, b):
    inter_start = max(a["start"], b["start"])
    inter_end = min(a["end"], b["end"])
    inter = max(0, inter_end - inter_start)
    if inter == 0:
        return 0.0
    union = (a["end"] - a["start"]) + (b["end"] - b["start"]) - inter
    return inter / union if union else 0.0


def covers(pred, gold):
    return pred["start"] <= gold["start"] and pred["end"] >= gold["end"]


def is_match(pred, gold, exact=False):
    if pred["label"] != gold["label"]:
        return False
    if exact:
        return pred["start"] == gold["start"] and pred["end"] == gold["end"]
    return covers(pred, gold) or iou(pred, gold) >= 0.5


def overlaps_ignored(pred, ignored):
    for span in ignored or []:
        if pred["start"] < span["end"] and span["start"] < pred["end"]:
            return True
    return False


def match_entities(preds, golds, exact=False):
    candidates = []
    for pred_index, pred in enumerate(preds):
        for gold_index, gold in enumerate(golds):
            if is_match(pred, gold, exact=exact):
                candidates.append((iou(pred, gold), pred_index, gold_index))
    candidates.sort(reverse=True)
    used_pred = set()
    used_gold = set()
    pairs = []
    for score, pred_index, gold_index in candidates:
        if pred_index in used_pred or gold_index in used_gold:
            continue
        used_pred.add(pred_index)
        used_gold.add(gold_index)
        pairs.append((pred_index, gold_index, score))
    return pairs, used_pred, used_gold


def empty_counts():
    return {"tp": 0, "fp": 0, "fn": 0}


def prf(counts):
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
    }


def score_rows(rows, predict_fn, exact=False, predictions=None):
    """Score rows. Pass predictions (one span list per row) to skip predict_fn."""
    if predictions is None:
        predictions = [predict_fn(row["text"]) for row in rows]
    if len(predictions) != len(rows):
        raise ValueError(f"{len(predictions)} predictions for {len(rows)} rows")
    per_class = {label: empty_counts() for label in LABELS}
    details = []
    for row, preds in zip(rows, predictions):
        golds = row.get("spans", [])
        pairs, used_pred, used_gold = match_entities(preds, golds, exact=exact)
        for pred_index, gold_index, _score in pairs:
            per_class[golds[gold_index]["label"]]["tp"] += 1
        for gold_index, gold in enumerate(golds):
            if gold_index not in used_gold and gold["label"] in per_class:
                per_class[gold["label"]]["fn"] += 1
        for pred_index, pred in enumerate(preds):
            if pred_index in used_pred:
                continue
            if overlaps_ignored(pred, row.get("ignored_spans")):
                matched_scored = any(
                    pred["start"] < gold["end"] and gold["start"] < pred["end"]
                    for gold in golds
                )
                if not matched_scored:
                    continue
            if pred["label"] in per_class:
                per_class[pred["label"]]["fp"] += 1
        details.append(
            {
                "id": row.get("id"),
                "text": row["text"],
                "gold": golds,
                "pred": preds,
                "missed": [golds[i] for i in range(len(golds)) if i not in used_gold],
            }
        )
    report = {label: prf(per_class[label]) for label in LABELS}
    micro = empty_counts()
    for label in LABELS:
        for key in micro:
            micro[key] += per_class[label][key]
    supported = [label for label in LABELS if report[label]["support"] > 0]
    macro = {
        "precision": round(
            sum(report[label]["precision"] for label in supported) / len(supported), 4
        )
        if supported
        else 0.0,
        "recall": round(
            sum(report[label]["recall"] for label in supported) / len(supported), 4
        )
        if supported
        else 0.0,
        "f1": round(
            sum(report[label]["f1"] for label in supported) / len(supported), 4
        )
        if supported
        else 0.0,
    }
    return {
        "examples": len(rows),
        "match": "exact" if exact else "cover_or_iou_0.5",
        "headline_recall": prf(micro)["recall"],
        "micro": prf(micro),
        "macro": macro,
        "per_class": report,
        "details": details,
    }


def predict_regex(text):
    from pii_demo.regex_redactor import find_spans

    return find_spans(text)


def predict_model_factory(model_dir, batch_size=None):
    """Return a function that maps a list of texts to a list of span lists."""
    from pii_demo.model_redactor import ModelRedactor

    redactor = ModelRedactor(model_dir, batch_size=batch_size)
    return redactor.find_spans_batch


def predict_regex_batch(texts):
    return [predict_regex(text) for text in texts]


def print_report(report, title):
    print(title)
    print(
        f"examples={report['examples']} headline_recall={report['headline_recall']:.4f} "
        f"micro_p={report['micro']['precision']:.4f} micro_f1={report['micro']['f1']:.4f} "
        f"macro_recall={report['macro']['recall']:.4f}"
    )
    print(f"{'class':<12} {'prec':>8} {'recall':>8} {'f1':>8} {'support':>8}")
    for label in LABELS:
        row = report["per_class"][label]
        print(
            f"{label:<12} {row['precision']:8.4f} {row['recall']:8.4f} "
            f"{row['f1']:8.4f} {row['support']:8d}"
        )


def strip_details(report):
    copied = dict(report)
    copied.pop("details", None)
    return copied


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=str(ROOT / "data" / "test.jsonl"))
    parser.add_argument("--redactor", choices=["regex", "model"], default="regex")
    parser.add_argument("--model", default=str(ROOT / "models" / "pii-deberta"))
    parser.add_argument("--out", default=str(ROOT / "results" / "baseline_test.json"))
    parser.add_argument("--hard-out", default="")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Windows per model forward pass. "
            "Defaults to 16. Not verified on the saved model or on GPU."
        ),
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.redactor == "regex":
        predict_batch = predict_regex_batch
    else:
        predict_batch = predict_model_factory(args.model, batch_size=args.batch_size)

    rows = load_jsonl(args.split)
    # Predict once and score the same spans with both match rules.
    predictions = predict_batch([row["text"] for row in rows])
    report = score_rows(rows, None, exact=False, predictions=predictions)
    exact = score_rows(rows, None, exact=True, predictions=predictions)
    print_report(report, f"{args.redactor} on {args.split}")
    print(
        f"exact_match micro recall={exact['micro']['recall']:.4f} "
        f"precision={exact['micro']['precision']:.4f} f1={exact['micro']['f1']:.4f}"
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = strip_details(report)
    payload["exact"] = strip_details(exact)
    payload["split"] = str(args.split)
    payload["redactor"] = args.redactor
    if args.redactor == "model":
        payload["model"] = args.model
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    misses_path = out.with_suffix(".misses.json")
    misses = [
        {"id": item["id"], "text": item["text"], "missed": item["missed"], "pred": item["pred"]}
        for item in report["details"]
        if item["missed"]
    ]
    misses_path.write_text(json.dumps(misses, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
