"""Character-level Malayalam Wikipedia, encoded as flat uint16 arrays.

The corpus and cleaning are the same as in
https://github.com/aaronanish-t/malayalam-transformer (mltx/data.py), so results
can be compared with that repo: the `wikimedia/wikipedia` 20231101.ml dump,
lines that are mostly Malayalam script, NFC-normalised, one token per code point,
rare code points mapped to one unknown token, the last 10% held out.

    python -m ssm.data                          # download ~30M characters and encode
    python -m ssm.data --copy-from ../malayalam-transformer/data   # reuse already encoded files
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MALAYALAM = re.compile("[ഀ-ൿ]")
WS = re.compile("[ \t ]+")
UNK = "�"


def clean_article(text: str, min_ml_ratio: float = 0.6) -> str:
    out = []
    for line in unicodedata.normalize("NFC", text).split("\n"):
        line = WS.sub(" ", line).strip()
        letters = sum(ch.isalpha() for ch in line)
        if len(line) >= 20 and letters and len(MALAYALAM.findall(line)) / letters >= min_ml_ratio:
            out.append(line)
    return "\n".join(out)


def build_vocab(text: str, min_freq: float = 2e-5) -> list[str]:
    counts = Counter(text)
    keep = sorted(ch for ch, n in counts.items() if n >= min_freq * len(text) and ch != UNK)
    return [UNK] + keep


def encode(text: str, vocab: list[str]) -> np.ndarray:
    stoi = {ch: i for i, ch in enumerate(vocab)}
    return np.array([stoi.get(ch, 0) for ch in text], dtype=np.uint16)


def download(max_chars: int) -> str:
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.ml", split="train", streaming=True)
    parts, total = [], 0
    for row in ds:
        body = clean_article(row["text"])
        if body:
            parts.append(body)
            total += len(body) + 2
            if total >= max_chars:
                break
    return "\n\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-chars", type=int, default=30_000_000)
    ap.add_argument("--copy-from", type=Path, help="folder with train.bin, val.bin and tokenizer.json")
    args = ap.parse_args()
    DATA_DIR.mkdir(exist_ok=True)
    if args.copy_from:
        for name in ("train.bin", "val.bin", "tokenizer.json"):
            shutil.copy(args.copy_from / name, DATA_DIR / name)
        print(f"copied encoded data from {args.copy_from}")
        return
    text = download(args.max_chars)
    vocab = build_vocab(text)
    ids = encode(text, vocab)
    n_val = len(ids) // 10
    ids[:-n_val].tofile(DATA_DIR / "train.bin")
    ids[-n_val:].tofile(DATA_DIR / "val.bin")
    (DATA_DIR / "tokenizer.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print(f"vocab {len(vocab)} | train {len(ids) - n_val:,} | val {n_val:,}")


def load_split(split: str, data_dir: Path = DATA_DIR) -> np.ndarray:
    return np.fromfile(data_dir / f"{split}.bin", dtype=np.uint16).astype(np.int64)


def vocab_size(data_dir: Path = DATA_DIR) -> int:
    return len(json.loads((data_dir / "tokenizer.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
