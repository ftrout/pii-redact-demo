"""Run the four training jobs one at a time, then score them."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train import write_subsets


def run(command):
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=str(ROOT))


def main():
    write_subsets()
    python = str(ROOT / ".venv" / "bin" / "python")
    jobs = [
        ("mix-1000", str(ROOT / "data" / "train_1000.jsonl")),
        ("mix-3000", str(ROOT / "data" / "train_3000.jsonl")),
        ("mix-8000", str(ROOT / "data" / "train_8000.jsonl")),
        ("ai4-5000", str(ROOT / "data" / "train_ai4privacy.jsonl")),
    ]
    for name, train_file in jobs:
        log_path = ROOT / "logs" / f"{name}.log"
        print(f"starting {name}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run(
                [
                    python,
                    str(ROOT / "scripts" / "train.py"),
                    "--run-name",
                    name,
                    "--train-file",
                    train_file,
                ],
                check=True,
                cwd=str(ROOT),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        model_dir = ROOT / "models" / "runs" / name / "best"
        run(
            [
                python,
                str(ROOT / "scripts" / "evaluate.py"),
                "--split",
                str(ROOT / "data" / "test.jsonl"),
                "--redactor",
                "model",
                "--model",
                str(model_dir),
                "--out",
                str(ROOT / "results" / f"{name}_test.json"),
            ]
        )
        run(
            [
                python,
                str(ROOT / "scripts" / "evaluate.py"),
                "--split",
                str(ROOT / "data" / "hard_cases.jsonl"),
                "--redactor",
                "model",
                "--model",
                str(model_dir),
                "--out",
                str(ROOT / "results" / f"{name}_hard.json"),
            ]
        )

    summaries = {}
    for name, _train_file in jobs:
        summary = json.loads(
            (ROOT / "models" / "runs" / name / "train_summary.json").read_text()
        )
        test = json.loads((ROOT / "results" / f"{name}_test.json").read_text())
        summaries[name] = {
            "best_val_recall": summary["best_val_recall"],
            "test_recall": test["headline_recall"],
            "test_precision": test["micro"]["precision"],
            "test_f1": test["micro"]["f1"],
            "train_examples": summary["train_examples"],
        }

    mixed = ["mix-1000", "mix-3000", "mix-8000"]
    chosen = max(mixed, key=lambda name: summaries[name]["best_val_recall"])
    destination = ROOT / "models" / "pii-deberta"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(ROOT / "models" / "runs" / chosen / "best", destination)
    summaries["chosen_final"] = chosen
    (ROOT / "results" / "training_summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
