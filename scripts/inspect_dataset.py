"""Download ai4privacy/pii-masking-300k and print English label counts."""

import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("ai4privacy/pii-masking-300k", cache_dir=str(RAW / "hf"))
    print("splits", list(dataset.keys()))
    labels = Counter()
    languages = Counter()
    n = 0
    english = 0
    for split_name, split in dataset.items():
        print(split_name, "rows", len(split), "columns", split.column_names)
        for row in split:
            n += 1
            languages[row.get("language")] += 1
            if str(row.get("language", "")).lower() not in {"english", "en"}:
                continue
            english += 1
            mask = row["privacy_mask"]
            if isinstance(mask, str):
                mask = json.loads(mask)
            for item in mask:
                labels[item["label"]] += 1
    print("rows", n, "english", english)
    print("languages", languages)
    print("labels")
    for label, count in labels.most_common():
        print(f"  {label}\t{count}")


if __name__ == "__main__":
    main()
