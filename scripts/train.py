"""Fine-tune DeBERTa-v3-base for PII token classification."""

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pii_demo.model_redactor import ID2LABEL, LABEL2ID, align_labels, spans_from_predictions
from scripts.evaluate import load_jsonl, score_rows

BASE_MODEL = ROOT / "models" / "deberta-v3-base"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PiiDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=384):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        encoded = self.tokenizer(
            row["text"],
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
        )
        offsets = encoded.pop("offset_mapping")
        encoded["labels"] = align_labels(row["text"], row["spans"], offsets)
        return encoded


class PadCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        labels = [feature.pop("labels") for feature in features]
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        max_len = batch["input_ids"].shape[1]
        padded = []
        for label in labels:
            padded.append(label + [-100] * (max_len - len(label)))
        batch["labels"] = torch.tensor(padded, dtype=torch.long)
        return batch


def predict_with_model(model, tokenizer, device):
    def predict(text):
        encoded = tokenizer(
            text,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=384,
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()
        encoded = {key: value.to(device) for key, value in encoded.items()}
        model.eval()
        with torch.no_grad():
            logits = model(**encoded).logits[0]
        pred_ids = logits.argmax(dim=-1).tolist()
        return spans_from_predictions(text, offsets, pred_ids)

    return predict


class RecallCheckpoint(TrainerCallback):
    def __init__(self, val_rows, tokenizer, output_dir):
        self.val_rows = val_rows
        self.tokenizer = tokenizer
        self.output_dir = Path(output_dir)
        self.best_recall = -1.0
        self.history = []

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        device = next(model.parameters()).device
        report = score_rows(
            self.val_rows,
            predict_with_model(model, self.tokenizer, device),
            exact=False,
        )
        recall = report["headline_recall"]
        self.history.append(
            {
                "epoch": state.epoch,
                "val_recall": recall,
                "val_precision": report["micro"]["precision"],
                "val_f1": report["micro"]["f1"],
            }
        )
        print(
            f"epoch {state.epoch:.0f} val_recall={recall:.4f} "
            f"val_f1={report['micro']['f1']:.4f}",
            flush=True,
        )
        if recall > self.best_recall:
            self.best_recall = recall
            best_dir = self.output_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            stale = best_dir / "model.safetensors"
            if stale.exists():
                stale.unlink()
            cpu_state = {
                key: value.detach().cpu().contiguous().clone().float()
                for key, value in model.state_dict().items()
            }
            model.config.save_pretrained(best_dir)
            from safetensors.torch import save_file

            save_file(cpu_state, str(best_dir / "model.safetensors"))
            self.tokenizer.save_pretrained(best_dir)
            (best_dir / "val_metrics.json").write_text(
                json.dumps(
                    {
                        "val_recall": recall,
                        "val_precision": report["micro"]["precision"],
                        "val_f1": report["micro"]["f1"],
                        "epoch": state.epoch,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        model.train()
        return control


def write_subsets():
    rows = load_jsonl(ROOT / "data" / "train.jsonl")
    rng = random.Random(42)
    order = list(range(len(rows)))
    rng.shuffle(order)
    shuffled = [rows[index] for index in order]
    for size in (1000, 3000, 8000):
        path = ROOT / "data" / f"train_{size}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in shuffled[:size]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        1000: ROOT / "data" / "train_1000.jsonl",
        3000: ROOT / "data" / "train_3000.jsonl",
        8000: ROOT / "data" / "train_8000.jsonl",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--epochs", type=float, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; stopping before training.")

    set_seed(args.seed)
    output_dir = ROOT / "models" / "runs" / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        str(BASE_MODEL),
        local_files_only=True,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    model.float()

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(ROOT / "data" / "val.jsonl")
    print(f"run {args.run_name} train_examples={len(train_rows)}", flush=True)

    callback = RecallCheckpoint(val_rows, tokenizer, output_dir)
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        num_train_epochs=args.epochs,
        learning_rate=8e-6,
        weight_decay=0.01,
        warmup_steps=100,
        max_grad_norm=1.0,
        adam_epsilon=1e-6,
        optim="adamw_torch",
        bf16=False,
        fp16=False,
        logging_steps=20,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=PiiDataset(train_rows, tokenizer),
        data_collator=PadCollator(tokenizer),
        callbacks=[callback],
    )
    trainer.train()

    summary = {
        "run_name": args.run_name,
        "train_file": args.train_file,
        "train_examples": len(train_rows),
        "best_val_recall": callback.best_recall,
        "history": callback.history,
        "base_model": str(BASE_MODEL),
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
