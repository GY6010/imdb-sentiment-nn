"""Load the trained sentiment model and score raw review text.

Usage
-----
    python predict.py "An absolute masterpiece, the acting was superb."
    python predict.py --file reviews.txt
    python predict.py            # interactive prompt

The script reads everything it needs from `model/`:
    model.pt        weights + architecture
    vectorizer.pkl  fitted TF-IDF vectoriser
    config.json     label mapping and metadata
"""

from __future__ import annotations

import argparse
import json
import string
from pathlib import Path

import joblib
import torch
import torch.nn as nn

import re

_HERE = Path(__file__).resolve().parent


# ---- model definition (must match train.py) -------------------------------
class MLP(nn.Module):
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


_HTML_TAG = re.compile(r"<[^>]+>")
_MULTI_SPACE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans(string.punctuation, " " * len(string.punctuation))


def clean_text(text: str) -> str:
    text = _HTML_TAG.sub(" ", text)
    text = text.lower().translate(_PUNCT_TABLE)
    return _MULTI_SPACE.sub(" ", text).strip()


class SentimentClassifier:
    """Thin wrapper bundling vectoriser + network for easy reuse."""

    def __init__(self, model_dir: str | Path = None):
        model_dir = Path(model_dir) if model_dir else _HERE / "model"

        with open(model_dir / "config.json", encoding="utf-8") as f:
            self.config = json.load(f)

        self.vectorizer = joblib.load(model_dir / "vectorizer.pkl")

        checkpoint = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=False)
        arch = checkpoint["architecture"]
        self.model = MLP(arch["input_dim"], arch["hidden_dim"], arch["dropout"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        self.label_map = self.config.get("label_map", {"negative": 0, "positive": 1})

    def predict_proba(self, texts: list[str]) -> list[float]:
        cleaned = [clean_text(t) for t in texts]
        V = self.vectorizer.transform(cleaned)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(V.toarray()).float())
            probs = torch.sigmoid(logits).numpy()
        return [float(p) for p in probs]

    def predict(self, texts: list[str]) -> list[dict]:
        probs = self.predict_proba(texts)
        out = []
        for text, p in zip(texts, probs):
            label = "positive" if p >= 0.5 else "negative"
            out.append(
                {
                    "text": text,
                    "label": label,
                    "confidence": round(max(p, 1 - p), 4),
                    "p_positive": round(p, 4),
                }
            )
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score IMDB-style reviews")
    parser.add_argument("text", nargs="*", help="review text(s) to classify")
    parser.add_argument("--file", help="read one review per line from a file")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = parser.parse_args()

    texts = list(args.text)
    if args.file:
        texts += [
            line.strip()
            for line in Path(args.file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if not texts:
        try:
            texts = [input("review> ").strip()]
        except EOFError:
            return
        if not texts[0]:
            return

    clf = SentimentClassifier(args.model_dir)
    results = clf.predict(texts)

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    for r in results:
        snippet = r["text"][:70] + ("..." if len(r["text"]) > 70 else "")
        print(f"[{r['label']:>8}]  conf={r['confidence']:.3f}  p(pos)={r['p_positive']:.3f}")
        print(f"           {snippet}")


if __name__ == "__main__":
    main()
