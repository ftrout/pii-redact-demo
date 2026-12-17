# Offline PII redaction demo

A small fine-tuned model finds and redacts personal data in text, and runs from local files. The comparison is against a hand-written regex redactor for the same eight classes.

The model is `microsoft/deberta-v3-base`, fine-tuned for token classification. DeBERTa-v3-base was chosen because published token-classification and PII results are stronger than ModernBERT-base on this kind of labeling task. ModernBERT's main advantage is speed and long context, which this demo does not need.

## Quick start

The fastest way to see redaction needs only a Python 3 interpreter. The regex redactor uses only the Python standard library, so it needs no virtual environment, no installed packages, no GPU, no trained model, and no dataset:

```bash
python3 -m pii_demo.regex_redactor
```

It prints the spans it finds in a built-in sample sentence, then the redacted text with class tags.

Scoring the regex redactor on the 25 committed hard cases (`data/hard_cases.jsonl`) is also standard-library only and needs no ai4privacy download:

```bash
PYTHONPATH=. python3 scripts/evaluate.py --split data/hard_cases.jsonl --redactor regex --out /tmp/baseline_hard.json
```

The tests in `tests/test_core.py` cover the regex redactor, span widening and merging, window positions, and scoring. They are also standard-library only:

```bash
PYTHONPATH=. python3 -m unittest tests.test_core -v
```

For the remaining tests, the fine-tuned model, or the Gradio demo, install the pinned dependencies in a virtual environment as described in [Setup](#setup).

`tests/test_redaction.py` needs PyTorch. It covers window stitching and batching with a stub model, and needs neither the dataset nor the saved model; the two tests that load `models/pii-deberta` are skipped when it is absent. Run both files with:

```bash
PYTHONPATH=. .venv/bin/python -m unittest tests.test_core tests.test_redaction -v
```

The fine-tuned model and the Gradio demo need the saved model in `models/pii-deberta`, which is not in this repository. You get it by training (see Reproduce), which needs the ai4privacy data. That dataset is built locally under its own license and is not included (see License). The Gradio app loads the model on the first request, and without it every output panel shows a model-load error, including the regex panel.

## Requirements

- Python 3.14. `requirements.txt` pins the PyTorch CUDA 13.0 wheel for Python 3.14.
- A virtual environment at `.venv`. Do not install packages into the system Python (see Setup).
- An NVIDIA GPU with CUDA 13 for training. The recorded runs used an RTX 4090. `scripts/train.py` stops if CUDA is not available.
- The regex-only path at the start of Quick start needs none of these beyond a Python 3 interpreter.
- Model evaluation and inference use the GPU when CUDA is available and fall back to the CPU when it is not (`pii_demo/model_redactor.py`). They run faster on a GPU.

## License

The code in this repository is released under the MIT License. See [LICENSE](LICENSE).

Training and evaluation use the English portion of [ai4privacy/pii-masking-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k).

The dataset uses the AI4Privacy custom license. Access is granted for academic research and non-commercial purposes, and AI4Privacy should be acknowledged in scholarly output that uses it. Redistribution, uploading to databases, sharing, and the creation or dissemination of derivative works require a written license from AI4Privacy. Commercial use requires contacting licensing@ai4privacy.com. The dataset is provided as is, without warranty.

The raw download stays local in `data/raw/`, which is gitignored. The prepared splits that contain ai4privacy rows (`data/train.jsonl`, `data/train_1000.jsonl`, `data/train_3000.jsonl`, `data/train_8000.jsonl`, `data/train_ai4privacy.jsonl`, `data/val.jsonl`, and `data/test.jsonl`) are gitignored as well. Download the dataset and build those splits locally under the AI4Privacy license. Do not commit them. `.gitignore` also lists `results/*_test.misses.json`, which repeat test-split texts. A fine-tuned model trained on the dataset may count as a derivative work under those terms.

## Labels

Source labels are collapsed into eight classes:

| Class | Source labels |
| --- | --- |
| NAME | GIVENNAME1, GIVENNAME2, LASTNAME1, LASTNAME2, LASTNAME3, TITLE |
| EMAIL | EMAIL |
| PHONE | TEL |
| ADDRESS | STREET, CITY, STATE, COUNTRY, POSTCODE, BUILDING, SECADDRESS, GEOCOORD |
| DATE | DATE, BOD, TIME |
| ID_NUMBER | IDCARD, PASSPORT, DRIVERLICENSE, SOCIALNUMBER |
| FINANCIAL | card, account, IBAN, and similar labels when present; otherwise taught by synthetic examples |
| USERNAME | USERNAME |

PASS, SEX, and IP are left unlabeled. Adjacent spans of the same class separated only by whitespace are merged.

## Data

- Training: 5,000 English ai4privacy rows plus 3,000 synthetic rows, 8,000 total.
- Validation: 1,000 English ai4privacy rows.
- Test: 1,000 English ai4privacy rows.
- Validation and test contain no synthetic examples.
- Synthetic examples are filled from 249 templates with Faker values, and spans are recorded at insertion time.
- `data/train_1000.jsonl`, `data/train_3000.jsonl` and `data/train_8000.jsonl` are nested subsets of `data/train.jsonl`, written by `scripts/train.py` for the learning curve. `data/train_8000.jsonl` holds the same rows as `data/train.jsonl` in a different order.
- 25 hard cases are in `data/hard_cases.jsonl`. They were committed before training.

## Results

Entity match requires the same class, and either coverage of the gold span or intersection-over-union of at least 0.5. Recall is the headline number.

### Test split, regex baseline versus the saved 8,000-example model

| Class | Regex precision | Regex recall | Regex F1 | Model precision | Model recall | Model F1 | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NAME | 0.0550 | 0.1644 | 0.0824 | 0.9270 | 0.9561 | 0.9413 | 797 |
| EMAIL | 0.9277 | 0.9704 | 0.9486 | 0.9498 | 0.9967 | 0.9727 | 304 |
| PHONE | 0.2542 | 0.8468 | 0.3910 | 0.9113 | 0.9617 | 0.9358 | 235 |
| ADDRESS | 0.6531 | 0.1028 | 0.1776 | 0.9610 | 0.9814 | 0.9711 | 1557 |
| DATE | 0.8049 | 0.6755 | 0.7346 | 0.9703 | 0.9703 | 0.9703 | 977 |
| ID_NUMBER | 0.9645 | 0.2508 | 0.3980 | 0.9721 | 0.9638 | 0.9679 | 1300 |
| FINANCIAL | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 |
| USERNAME | 0.6625 | 0.1761 | 0.2782 | 0.9062 | 0.8671 | 0.8862 | 301 |
| Micro | 0.3628 | 0.3334 | 0.3475 | 0.9545 | 0.9653 | 0.9598 | 5471 |

The test split has no FINANCIAL gold spans, so that row has zero support.

### Learning curve

![Test score against training size](results/learning_curve.png)

| Training examples | Test recall | Test F1 | Validation recall |
| ---: | ---: | ---: | ---: |
| 1,000 mixed | 0.9329 | 0.8980 | 0.9481 |
| 3,000 mixed | 0.9538 | 0.9404 | 0.9645 |
| 8,000 mixed | 0.9653 | 0.9598 | 0.9719 |

The curve flattens after 3,000 examples: recall rises by 0.0209 from 1,000 to 3,000, then by 0.0115 from 3,000 to 8,000. 3,000 is the smallest size where the curve flattens. The saved model is the 8,000-example mixed run, because it had the highest validation recall among the mixed runs.

### Synthetic data

| Training set | Test recall | Test F1 | Hard-case recall |
| --- | ---: | ---: | ---: |
| 8,000 mixed, with synthetic examples | 0.9653 | 0.9598 | 0.8571 |
| 5,000 ai4privacy only, without synthetic examples | 0.9675 | 0.9575 | 0.3571 |

On the ai4privacy test split, the synthetic examples did not raise recall. On the hard cases, they did. The ai4privacy-only model misses informal addresses, spelled-out phone numbers, and financial values that the public English labels barely cover.

### Hard cases

Regex hard-case recall is 0.7500. It misses lowercase names and all five informal addresses.

The saved model hard-case recall is 0.8571. It still gets these wrong:

- `hard-02`: lowercase name `omar el-sayed` is labeled USERNAME.
- `hard-04`: lowercase name `chen wei` is labeled USERNAME.
- `hard-08`: the informal address is split into `behind the church hall` and `Rose Cottage`, so the full span is not covered.
- `hard-19`: `219-04-7781` is labeled PHONE rather than ID_NUMBER.

## Setup

```bash
cd ~/pii-redact-demo
python3 -m venv --without-pip .venv
curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
.venv/bin/python /tmp/get-pip.py
.venv/bin/python -m pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Reproduce

These steps assume the setup above and need the dataset download. Training needs an NVIDIA GPU with CUDA 13 (the recorded runs used an RTX 4090). Model evaluation can run on CPU, more slowly. The tests need neither the ai4privacy download nor the saved model. Run them as shown in Quick start.

GitHub Actions runs two jobs on every pull request and on every push to `master`: a gitleaks secret scan (`.github/workflows/gitleaks.yml`), and the standard-library tests plus the two regex Quick start commands on the runner's own `python3` with no packages installed (`.github/workflows/stdlib-tests.yml`). The tests in `tests/test_redaction.py` need PyTorch and are not run in CI.

```bash
cd ~/pii-redact-demo
PYTHONPATH=. .venv/bin/python scripts/prepare_data.py
PYTHONPATH=. .venv/bin/python scripts/evaluate.py --split data/test.jsonl --redactor regex --out results/baseline_test.json
PYTHONPATH=. .venv/bin/python scripts/evaluate.py --split data/hard_cases.jsonl --redactor regex --out results/baseline_hard.json
```

Re-running `prepare_data.py` rebuilds the training, validation and test splits only if the upstream dataset and the library versions are unchanged. It does not touch `data/hard_cases.jsonl`.

Download the base model once:

```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/deberta-v3-base', local_dir='models/deberta-v3-base')"
```

Train one run at a time, inside tmux:

```bash
mkdir -p logs
tmux new-session -d -s pii-train 'cd ~/pii-redact-demo && USE_HUB_KERNELS=NO PYTHONPATH=. .venv/bin/python scripts/run_training.py >> logs/run_training.log 2>&1'
```

`scripts/run_training.py` writes the nested subsets, trains 1,000, 3,000, 8,000, and the ai4privacy-only set, evaluates each run, and copies the mixed run with the best validation recall to `models/pii-deberta`.

```bash
.venv/bin/python scripts/plot_learning_curve.py
```

To score the saved model again:

```bash
PYTHONPATH=. .venv/bin/python scripts/evaluate.py --split data/test.jsonl --redactor model --model models/pii-deberta --out results/mix-8000_test.json
PYTHONPATH=. .venv/bin/python scripts/evaluate.py --split data/hard_cases.jsonl --redactor model --model models/pii-deberta --out results/mix-8000_hard.json
```

Each evaluation also writes a `.misses.json` file next to its output, listing every example with at least one missed gold span, including the full text.

## Inference

The model reads long text in overlapping windows of 384 tokens, so the end of a long paste is still scored. Predicted spans that cut through a word are widened to the word boundary. A NAME span also grows across adjacent name words, such as a missed surname or a lowercase given name, up to four words in total (`MAX_NAME_WORDS` in `pii_demo/spans.py`). Widening repeats until the span stops changing, so widening a span again, as `combine_spans` does after merging, leaves it as it was. The combined redactor keeps the model spans and adds high-precision regex matches for email addresses, card numbers that pass the Luhn check, and identifiers written as `###-##-####`. Overlapping spans are merged, and the redacted text replaces each kept span with its class tag.

`ModelRedactor.find_spans_batch` scores windows from many texts in shared batches. The default batch is 16 windows. It was not measured on the saved model or on a GPU; `scripts/evaluate.py --batch-size` overrides it, and `ModelRedactor(..., batch_size=N)` does the same. Evaluation runs the redactor once per split and scores those predictions under both the lenient and the exact match rule.

## Demo

The app uses port 7861 by default.

```bash
cd ~/pii-redact-demo
GRADIO_ANALYTICS_ENABLED=False HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONPATH=. .venv/bin/python app.py
```

From a laptop:

```bash
ssh -L 7861:127.0.0.1:7861 <user>@<host>
```

Then open http://127.0.0.1:7861.

The app binds to localhost, does not use Gradio sharing, and turns analytics off. After the model is saved, it loads local files only. The app shows each detected span highlighted in place, with its label, and prints the regex redacted text beside the combined model-and-regex redacted text (see Inference). Input longer than 20,000 characters is refused.
