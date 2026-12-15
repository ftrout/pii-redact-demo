"""Build training, validation, and test JSONL files."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from generate_synthetic import TEMPLATES, generate_synthetic
from pii_demo.labels import SOURCE_TO_CLASS, collapse_privacy_mask

DATA = ROOT / "data"
RAW = DATA / "raw"


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_mask(value):
    if isinstance(value, str):
        return json.loads(value)
    return value


def convert_row(row, split_name, index):
    text = row["source_text"]
    spans, ignored, unknown = collapse_privacy_mask(text, parse_mask(row["privacy_mask"]))
    return {
        "id": f"a4p-{split_name}-{row.get('id', index)}",
        "text": text,
        "spans": spans,
        "ignored_spans": ignored,
        "source": "ai4privacy",
        "unknown_labels": unknown,
    }, unknown


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        "ai4privacy/pii-masking-300k",
        cache_dir=str(RAW / "hf"),
    )
    english = []
    unknown_counts = Counter()
    source_labels = Counter()
    for split in dataset.values():
        for row in split:
            if str(row.get("language", "")).lower() not in {"english", "en"}:
                continue
            for item in parse_mask(row["privacy_mask"]):
                source_labels[item["label"]] += 1
            english.append(row)

    rng = random.Random(42)
    rng.shuffle(english)
    needed = 5000 + 1000 + 1000
    if len(english) < needed:
        raise RuntimeError(f"only {len(english)} English rows")

    train_raw = english[:5000]
    val_raw = english[5000:6000]
    test_raw = english[6000:7000]

    def convert_split(rows, split_name):
        converted = []
        for index, row in enumerate(rows):
            item, unknown = convert_row(row, split_name, index)
            unknown_counts.update(unknown)
            item.pop("unknown_labels", None)
            converted.append(item)
        return converted

    train_ai4 = convert_split(train_raw, "train")
    val_rows = convert_split(val_raw, "val")
    test_rows = convert_split(test_raw, "test")
    synthetic = generate_synthetic(3000, seed=42)
    train_rows = list(train_ai4) + synthetic
    rng.shuffle(train_rows)

    write_jsonl(DATA / "train_ai4privacy.jsonl", train_ai4)
    write_jsonl(DATA / "train_synthetic.jsonl", synthetic)
    write_jsonl(DATA / "train.jsonl", train_rows)
    write_jsonl(DATA / "val.jsonl", val_rows)
    write_jsonl(DATA / "test.jsonl", test_rows)

    label_map = {
        "classes": [
            "NAME",
            "EMAIL",
            "PHONE",
            "ADDRESS",
            "DATE",
            "ID_NUMBER",
            "FINANCIAL",
            "USERNAME",
        ],
        "source_to_class": SOURCE_TO_CLASS,
        "ignored": ["PASS", "PASSWORD", "SEX", "GENDER", "IP", "IPV4", "IPV6"],
        "observed_english_source_labels": dict(source_labels),
    }
    (DATA / "label_map.json").write_text(json.dumps(label_map, indent=2) + "\n", encoding="utf-8")

    def span_counts(rows):
        counts = Counter()
        for row in rows:
            for span in row["spans"]:
                counts[span["label"]] += 1
        return dict(counts)

    summary = {
        "english_available": len(english),
        "templates": len(TEMPLATES),
        "train": len(train_rows),
        "train_ai4privacy": len(train_ai4),
        "train_synthetic": len(synthetic),
        "val": len(val_rows),
        "test": len(test_rows),
        "train_span_counts": span_counts(train_rows),
        "val_span_counts": span_counts(val_rows),
        "test_span_counts": span_counts(test_rows),
        "unknown_source_labels": dict(unknown_counts),
        "val_sources": sorted({row["source"] for row in val_rows}),
        "test_sources": sorted({row["source"] for row in test_rows}),
    }
    (DATA / "split_counts.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
