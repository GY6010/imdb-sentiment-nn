"""Train a neural network sentiment classifier on IMDB reviews.

Dataset
-------
The dataset is distributed by the course in `session-400/datasets`. Two files are
offered; this project ships one of them verbatim in `data/`:

    imdb_balanced_10k.csv   10,000 balanced reviews  <-- default, use this
    imdb_top_500.csv           500 balanced reviews  (fallback, weaker signal)

Columns:

    text    raw review, still containing HTML fragments such as <br /><br />
    label   1 = positive, 0 = negative
    rating  1-10 star rating that produced the label (not used as a feature)

The file is committed verbatim. All cleaning happens here, at load time, so the
repository keeps a byte-identical copy of what the teacher handed out.

Approach (course Option A: BoW/TF-IDF + feedforward neural network)
------------------------------------------------------------------
1. Clean and normalise each review (strip HTML, lowercase, strip punctuation).
2. Fit a TF-IDF vectoriser limited to the top `max_features` unigrams/bigrams.
3. Feed the sparse TF-IDF vectors into a small fully connected network built
   in PyTorch:
        Linear -> BatchNorm -> ReLU -> Dropout -> Linear -> ReLU -> Dropout -> Linear
4. Train with AdamW + early stopping on a validation split.

5. Persist every artefact required for downstream deployment:

       model/model.pt             trained weights (state_dict + architecture)
       model/vectorizer.pkl       fitted TF-IDF vectoriser
       model/config.json          hyper-parameters + dataset fingerprint
       model/metrics.json         accuracy / precision / recall / F1 / loss curves

Everything is deterministic given the seed, so CI runs are reproducible.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------
# reproducibility
# --------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)  # small speed win, still stable enough


# --------------------------------------------------------------------------
# text preprocessing
# --------------------------------------------------------------------------

_HTML_TAG = re.compile(r"<[^>]+>")
_MULTI_SPACE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans(string.punctuation, " " * len(string.punctuation))


def clean_text(text: str) -> str:
    """Lowercase, strip HTML and punctuation, collapse whitespace."""
    text = _HTML_TAG.sub(" ", text)
    text = text.lower().translate(_PUNCT_TABLE)
    text = _MULTI_SPACE.sub(" ", text).strip()
    return text


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------


class MLP(nn.Module):
    """Fully connected binary classifier over TF-IDF features."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def dense_batches(X, batch_size: int, shuffle: bool, generator: torch.Generator | None = None):
    """Yield (features, indices) mini-batches for a scipy sparse matrix."""
    n = X.shape[0]
    order = torch.randperm(n, generator=generator).numpy() if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        batch = torch.from_numpy(X[idx].toarray()).float()
        yield batch, idx


# --------------------------------------------------------------------------
# training loop
# --------------------------------------------------------------------------


def run_epoch(model, X, y, criterion, optimiser, batch_size, train: bool, generator=None):
    model.train() if train else model.eval()
    total_loss, all_probs, all_labels = 0.0, [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for xb, idx in dense_batches(X, batch_size, shuffle=train, generator=generator):
            yb = torch.from_numpy(y[idx]).float()
            logits = model(xb)
            loss = criterion(logits, yb)

            if train:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

            total_loss += loss.item() * len(yb)
            all_probs.append(torch.sigmoid(logits).detach().numpy())
            all_labels.append(yb.detach().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(labels, preds)

    if train:
        return total_loss / len(y), acc, probs, labels
    return total_loss / len(y), acc, probs, labels


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Train IMDB sentiment MLP")
    parser.add_argument("--data", default="data/imdb_balanced_10k.csv")
    parser.add_argument("--out-dir", default="model")
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.7)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- load & clean ----------------------------------------------------
    df = pd.read_csv(args.data)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"{args.data} must contain columns {required}, got {list(df.columns)}")

    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"])
    df["label"] = df["label"].astype(int)
    df["clean"] = df["text"].map(clean_text)
    df = df[df["clean"].str.len() > 0]

    print(f"Dataset : {args.data}")
    print(f"Rows    : {len(df)} ({int((df.label == 1).sum())} positive / "
          f"{int((df.label == 0).sum())} negative)")
    if "rating" in df.columns:
        print(f"Ratings : {sorted(df['rating'].dropna().unique().tolist())}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["clean"].values,
        df["label"].values,
        test_size=0.2,
        random_state=args.seed,
        stratify=df["label"].values,
    )
    # carve a validation slice out of the training half for early stopping
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=0.125, random_state=args.seed, stratify=y_tr
    )

    print(f"Train {len(X_tr)} | Val {len(X_val)} | Test {len(X_te)}")

    # ---- vectorise -------------------------------------------------------
    vectorizer = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    V_tr = vectorizer.fit_transform(X_tr)
    V_val = vectorizer.transform(X_val)
    V_te = vectorizer.transform(X_te)
    print(f"TF-IDF matrix: {V_tr.shape} with {V_tr.nnz} non-zero entries")

    # ---- model -----------------------------------------------------------
    model = MLP(V_tr.shape[1], args.hidden_dim, args.dropout)
    criterion = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    generator = torch.Generator().manual_seed(args.seed)

    print(f"\n{'epoch':>5} {'tr_loss':>8} {'tr_acc':>7} {'va_loss':>8} {'va_acc':>7}")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(
            model, V_tr, y_tr, criterion, optimiser, args.batch_size, True, generator
        )
        va_loss, va_acc, _, _ = run_epoch(
            model, V_val, y_val, criterion, optimiser, args.batch_size, False
        )

        for k, v in zip(
            ("train_loss", "train_acc", "val_loss", "val_acc"),
            (tr_loss, tr_acc, va_loss, va_acc),
        ):
            history[k].append(round(float(v), 5))
        history["epoch"].append(epoch)

        print(
            f"{epoch:>5} {tr_loss:>8.4f} {tr_acc:>7.4f} {va_loss:>8.4f} {va_acc:>7.4f}"
            f"   ({time.time() - t0:.1f}s)"
        )

        if va_loss < best_val_loss - 1e-4:
            best_val_loss, best_epoch, stale = va_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state)

    # ---- evaluate on the held-out test split -----------------------------
    _, _, test_probs, test_labels = run_epoch(
        model, V_te, y_te, criterion, optimiser, args.batch_size, False
    )
    test_preds = (test_probs >= 0.5).astype(int)

    metrics = {
        "accuracy": round(float(accuracy_score(test_labels, test_preds)), 4),
        "precision": round(float(precision_score(test_labels, test_preds)), 4),
        "recall": round(float(recall_score(test_labels, test_preds)), 4),
        "f1": round(float(f1_score(test_labels, test_preds)), 4),
        "roc_auc": round(float(roc_auc_score(test_labels, test_probs)), 4),
        "confusion_matrix": confusion_matrix(test_labels, test_preds).tolist(),
        "best_epoch": best_epoch,
        "epochs_run": len(history["epoch"]),
        "history": history,
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_te)),
        "n_features": int(V_tr.shape[1]),
    }
    print("\nTest metrics")
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"  {k:<10} {metrics[k]}")

    # ---- persist artefacts ----------------------------------------------
    config = {
        "model_type": "TF-IDF + MLP (PyTorch)",
        "dataset": Path(args.data).name,
        "dataset_rows": int(len(df)),
        "max_features": args.max_features,
        "ngram_range": [1, 2],
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "input_dim": int(V_tr.shape[1]),
        "label_map": {"negative": 0, "positive": 1},
        "torch_version": torch.__version__,
    }

    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": {
                "input_dim": V_tr.shape[1],
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
            },
        },
        out_dir / "model.pt",
    )
    joblib.dump(vectorizer, out_dir / "vectorizer.pkl")
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nArtefacts written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
