# AGENTS.md

Project rules for the offline PII redaction demo. A new session should read this file first and continue from the status section.

## Environment

- Project root: `~/pii-redact-demo`
- Use the virtual environment at `.venv`. Do not install packages into the system Python.
- Activate or call the interpreter directly:

```bash
cd ~/pii-redact-demo
source .venv/bin/activate
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

- Install or refresh dependencies with:

```bash
cd ~/pii-redact-demo
.venv/bin/python -m pip install -r requirements.txt
```

- PyTorch is installed from the CUDA wheel index recorded in `requirements.txt`. After any reinstall, confirm CUDA is visible before training or evaluation.

## GPU jobs

- Run only one GPU job at a time. Training and model evaluation both use the RTX 4090.
- Do not hand training or evaluation runs to parallel subagents. They would compete for the same card.
- Before starting a GPU job, check that no other training or evaluation process from this project is running.
- Long jobs run inside tmux and log to a file so they survive a dropped SSH connection. Example:

```bash
mkdir -p logs
tmux new-session -d -s pii-train 'cd ~/pii-redact-demo && .venv/bin/python scripts/train.py --run-name mix-8000 >> logs/mix-8000.log 2>&1'
```

- There is no requirement to use a display. Save every plot as a PNG file. Use the matplotlib Agg backend.

## Data rules

- Training may use English rows from `ai4privacy/pii-masking-300k` plus synthetic examples generated in this project.
- Validation and test splits come from ai4privacy English only. Synthetic examples must not appear in validation or test.
- Do not put real personal data in any split. Synthetic values come from Faker. Hard cases use invented values only.
- The 25 hard cases in `data/hard_cases.jsonl` are written and committed before any training. Do not edit them after that commit, and do not reuse synthetic templates in them.
- Keep the raw ai4privacy download local. Do not republish the dataset. License terms are recorded in the README.

## Offline requirement

- After the initial downloads (packages, dataset, base model), the demo must run with the server cut off from the internet.
- Load models from local files only (`local_files_only=True`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- The Gradio app binds to localhost only. Do not use Gradio's share option. Turn Gradio analytics off.
- The final model is saved in standard Hugging Face format under `models/pii-deberta` so it can be copied to another machine.

## Status

- Virtual environment is at `.venv`. PyTorch 2.13.0+cu130 sees the RTX 4090.
- Data splits are in `data/`. Validation and test are ai4privacy English only.
- Hard cases were committed in `9f31ba7` before training. SHA-256 of `data/hard_cases.jsonl` is `dd4a56c39311bf22a82a7708543ad526213569a5ff56aaff0e03f48dc22381f8`. Do not edit that file.
- Regex baseline test recall is 0.3334. Hard-case recall is 0.7500.
- Fine-tuning used DeBERTa-v3-base in float32. The base checkpoint loads as float16, so training and inference cast the model to float32.
- Mixed-data test recall: 1,000 = 0.9329, 3,000 = 0.9538, 8,000 = 0.9653.
- ai4privacy-only test recall is 0.9675. Hard-case recall is 0.3571 without synthetic data and 0.8571 with the saved mixed model.
- The saved model is `models/pii-deberta`, copied from the 8,000-example mixed run.
- The demo listens on `127.0.0.1:7861` because port 7860 was already in use. Start it with `PYTHONPATH=. .venv/bin/python app.py`.
- Tunnel command: `ssh -L 7861:127.0.0.1:7861 <user>@<host>`.
- Results and reproduction commands are in `README.md`.
- Inference scores long text in overlapping 384-token windows, widens spans that cut through a word, and the demo shows regex output beside the combined model-and-regex redaction.
- Span widening is idempotent: `expand_span` repeats until the bounds stop changing, and NAME growth stops at `MAX_NAME_WORDS` (4) words in total. Before this, each of the three widening passes on the demo path could add more words to a name.
- `scripts/evaluate.py` predicts once per split (batched across texts for the model) and scores both match rules from those predictions. Span widening looks up spaced phone and SSN values from one scan per call and does not keep the text. Model window batches default to 16 and can be overridden with `--batch-size`; that default is not verified on GPU.
- Run the redaction tests with `PYTHONPATH=. .venv/bin/python -m unittest tests.test_core tests.test_redaction -v`. `tests/test_core.py` is standard-library only and runs in CI (`.github/workflows/stdlib-tests.yml`); keep `pii_demo/regex_redactor.py`, `pii_demo/spans.py`, `pii_demo/tagging.py` and `scripts/evaluate.py` free of torch, transformers and numpy imports. `tests/test_redaction.py` needs PyTorch.
- Reproduce data with `PYTHONPATH=. .venv/bin/python scripts/prepare_data.py`.
- Reproduce the baseline with `PYTHONPATH=. .venv/bin/python scripts/evaluate.py --split data/test.jsonl --redactor regex --out results/baseline_test.json`.
