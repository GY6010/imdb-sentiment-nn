"""Upload trained artefacts to the Hugging Face Hub.

Runs inside GitHub Actions (see .github/workflows/train-and-upload.yml) and can
also be invoked locally once HF_TOKEN is exported.

What it does
------------
1. Reads every artefact produced by train.py from `--model-dir`.
2. Makes sure the target model repo exists (created on first run only).
3. Uploads the artefacts plus a generated model card (README.md) in a single
   commit, so the Hub history stays clean and readable.

Usage
-----
    export HF_TOKEN=hf_xxx
    python upload_to_hf.py --repo-id GY6010/imdb-sentiment-nn
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, create_repo

ARTEFACTS = ["model.pt", "vectorizer.pkl", "config.json", "metrics.json"]


def build_model_card(repo_id: str, config: dict, metrics: dict) -> str:
    hist = metrics.get("history", {})
    last_epoch = hist.get("epoch", [])[-1] if hist.get("epoch") else "n/a"

    rows = "\n".join(
        f"| {name} | {metrics[key]} |"
        for name, key in [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1 score", "f1"),
            ("ROC-AUC", "roc_auc"),
        ]
    )

    cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
    cm_table = (
        "| | Predicted negative | Predicted positive |\n"
        "|---|---:|---:|\n"
        f"| **Actual negative** | {cm[0][0]} | {cm[0][1]} |\n"
        f"| **Actual positive** | {cm[1][0]} | {cm[1][1]} |"
    )

    return f"""---
tags:
  - sentiment-analysis
  - text-classification
  - imdb
  - tfidf
  - pytorch
library_name: pytorch
---

# IMDB Sentiment Classifier (TF-IDF + MLP)

Binary sentiment classifier trained on a balanced 10,000-review IMDB subset.

This repository is **generated automatically** by GitHub Actions from
[github.com/{repo_id.split('/')[0]}/imdb-sentiment-nn](https://github.com/{repo_id.split('/')[0]}/imdb-sentiment-nn).
No files here are edited by hand — every push to `main` retrains the model and
publishes a new commit.

## Model details

| Field | Value |
|---|---|
| Task | Binary sentiment classification |
| Architecture | TF-IDF (1-2 grams, {config.get("max_features")} features) → MLP {config.get("hidden_dim")} → {config.get("hidden_dim", 0) // 2} → 1 |
| Framework | PyTorch {config.get("torch_version")} |
| Dataset | `{config.get("dataset")}` ({config.get("dataset_rows")} rows) |
| Train / Val / Test | {metrics.get("n_train")} / {metrics.get("n_val")} / {metrics.get("n_test")} |
| Best epoch | {metrics.get("best_epoch")} of {metrics.get("epochs_run")} (last seen {last_epoch}) |
| Seed | {config.get("seed")} |

## Test metrics

| Metric | Value |
|---|---:|
{rows}

### Confusion matrix

{cm_table}

## Files

| File | Description |
|---|---|
| `model.pt` | PyTorch `state_dict` plus architecture description |
| `vectorizer.pkl` | Fitted scikit-learn `TfidfVectorizer` |
| `config.json` | Hyper-parameters, label mapping, dataset fingerprint |
| `metrics.json` | Full evaluation report and per-epoch training history |

## Usage

```python
import json, joblib, torch, torch.nn as nn

vectorizer = joblib.load("vectorizer.pkl")
ckpt = torch.load("model.pt", map_location="cpu")
# rebuild the network described in ckpt["architecture"] ...
```

Or simply clone the GitHub repository and run:

```bash
pip install -r requirements.txt
python train.py        # regenerates the artefacts
python predict.py "A gripping film from start to finish."
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Push artefacts to Hugging Face Hub")
    parser.add_argument("--repo-id", required=True, help="e.g. GY6010/imdb-sentiment-nn")
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="validate artefacts without uploading")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    missing = [f for f in ARTEFACTS if not (model_dir / f).exists()]
    if missing:
        print(f"ERROR: missing artefacts in {model_dir}: {missing}", file=sys.stderr)
        return sys.exit(1)

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    card = build_model_card(args.repo_id, config, metrics)

    print(f"Artifacts ready in {model_dir.resolve()}")
    for f in ARTEFACTS:
        size = (model_dir / f).stat().st_size
        print(f"  {f:<16} {size:>10,} bytes")
    print(f"Metrics: acc={metrics['accuracy']} f1={metrics['f1']} auc={metrics['roc_auc']}")

    if args.dry_run:
        print("\n--dry-run: skipping upload")
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: HF_TOKEN environment variable is not set", file=sys.stderr)
        return sys.exit(1)

    api = HfApi(token=token)

    print(f"\nEnsuring repo {args.repo_id} exists ...")
    create_repo(args.repo_id, token=token, repo_type="model", exist_ok=True, private=args.private)

    print("Uploading artefacts ...")
    for filename in ARTEFACTS:
        api.upload_file(
            path_or_fileobj=str(model_dir / filename),
            path_in_repo=filename,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"ci: update {filename}",
        )
        print(f"  uploaded {filename}")

    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="ci: refresh model card",
    )
    print("  uploaded README.md (model card)")

    print(f"\nDone -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
