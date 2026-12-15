"""Save test recall against training size as a PNG."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    points = []
    for size, name in ((1000, "mix-1000"), (3000, "mix-3000"), (8000, "mix-8000")):
        result = json.loads((ROOT / "results" / f"{name}_test.json").read_text())
        points.append((size, result["headline_recall"], result["micro"]["f1"]))

    sizes = [item[0] for item in points]
    recalls = [item[1] for item in points]
    f1s = [item[2] for item in points]

    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(sizes, recalls, marker="o", label="Test recall")
    axis.plot(sizes, f1s, marker="s", label="Test F1")
    axis.set_xlabel("Training examples")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1)
    axis.set_xticks(sizes)
    axis.set_title("Test score against training size")
    axis.legend()
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    out = ROOT / "results" / "learning_curve.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")
    for size, recall, f1 in points:
        print(f"{size}: recall={recall:.4f} f1={f1:.4f}")


if __name__ == "__main__":
    main()
