"""Cross-domain honesty check: score the baseline on the LIAR dataset.

The model is trained on full 2016-era news *articles*. LIAR is a different
distribution entirely — short PolitiFact claims (one sentence, no article body,
different publishers, different years). A big accuracy drop here is the point:
it shows the model learned article/publisher style, not truthfulness. This
script downloads LIAR over HTTPS, maps its 6 labels onto FAKE/REAL, and prints the drop.

    uv run python scripts/crossdomain_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from fnd import model
from fnd.adapters.downloader import atomic_write_bytes, fetch_https_bytes

LIAR_URL = "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/test.tsv"
ALLOWED_LIAR_HOSTS: frozenset[str] = frozenset({"raw.githubusercontent.com"})
MAX_LIAR_BYTES: int = 10_000_000
LIAR_PATH = Path(__file__).resolve().parent.parent / "data" / "liar_test.tsv"

# LIAR's 6-way truthfulness scale collapsed to the model's binary labels.
LABEL_MAP: dict[str, str] = {
    "pants-fire": "FAKE",
    "false": "FAKE",
    "barely-true": "FAKE",
    "half-true": "REAL",
    "mostly-true": "REAL",
    "true": "REAL",
}


def load_liar() -> tuple[list[str], list[str]]:
    """Load cached LIAR test statements or download them once over HTTPS."""
    if not LIAR_PATH.exists():
        payload = fetch_https_bytes(
            LIAR_URL,
            allowed_hosts=ALLOWED_LIAR_HOSTS,
            timeout=60.0,
            max_bytes=MAX_LIAR_BYTES,
        )
        atomic_write_bytes(LIAR_PATH, payload)

    statements: list[str] = []
    labels: list[str] = []
    for line in LIAR_PATH.read_text(encoding="utf8").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        mapped = LABEL_MAP.get(parts[1].strip().lower())
        statement = parts[2].strip()
        if mapped and len(statement) >= 20:
            statements.append(statement)
            labels.append(mapped)
    return statements, labels


def main() -> int:
    """Evaluate the saved baseline pipeline on LIAR and print the domain-shift drop."""
    statements, truth = load_liar()
    pipeline = model.load()
    predictions = pipeline.predict(statements)

    accuracy = float(accuracy_score(truth, predictions))
    print(f"LIAR cross-domain test: {len(statements)} statements")
    print("in-domain baseline (news.csv held-out): 0.9492")
    print(f"cross-domain accuracy (LIAR)          : {accuracy:.4f}")
    print(f"drop                                  : {0.9492 - accuracy:+.4f}")
    print()
    print(classification_report(truth, predictions, digits=4))
    print("confusion [rows=true FAKE,REAL | cols=pred FAKE,REAL]:")
    for row in confusion_matrix(truth, predictions, labels=["FAKE", "REAL"]).tolist():
        print(f"  {row}")
    print()
    print("Reading: accuracy near 0.5 means the model is guessing on this domain.")
    print("That is expected and honest — it never learned truth, only article style.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
