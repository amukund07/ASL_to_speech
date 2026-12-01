from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.data.vocab import gloss_to_spoken


def build_vocab_words(
    train_manifest: Path,
    val_manifest: Path | None = None,
    test_manifest: Path | None = None,
    top_k: int | None = None,
) -> list[str]:
    """Select one variant gloss per spoken word (highest train count)."""
    train_counts: Counter[str] = Counter()
    with train_manifest.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            train_counts[row["gloss"].strip()] += 1

    allowed: set[str] | None = None
    for m_path in (val_manifest, test_manifest):
        if m_path is not None and m_path.exists():
            with m_path.open("r", encoding="utf-8", newline="") as f:
                split_glosses = {row["gloss"].strip() for row in csv.DictReader(f)}
            allowed = split_glosses if allowed is None else (allowed & split_glosses)

    by_spoken: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for gloss, count in train_counts.items():
        if allowed is not None and gloss not in allowed:
            continue
        by_spoken[gloss_to_spoken(gloss)].append((gloss, count))

    selected: list[tuple[str, int]] = []
    for _, variants in by_spoken.items():
        best_gloss, best_count = max(variants, key=lambda item: (item[1], item[0]))
        selected.append((best_gloss, best_count))

    selected.sort(key=lambda item: (-item[1], item[0]))
    if top_k is not None and top_k > 0:
        selected = selected[:top_k]

    return sorted(g for g, _ in selected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build words.txt from ASL Citizen manifests.")
    parser.add_argument("--train-manifest", type=Path, default=Path("landmarks/manifest_train.csv"))
    parser.add_argument("--val-manifest", type=Path, default=Path("landmarks/manifest_val.csv"))
    parser.add_argument("--test-manifest", type=Path, default=Path("landmarks/manifest_test.csv"))
    parser.add_argument("--out", type=Path, default=Path("words.txt"))
    parser.add_argument("--top-k", type=int, default=None, help="Optional cap on number of words.")
    args = parser.parse_args()

    words = build_vocab_words(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        test_manifest=args.test_manifest,
        top_k=args.top_k,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(words) + "\n", encoding="utf-8")
    print(f"Wrote {len(words)} glosses to {args.out}")


if __name__ == "__main__":
    main()
