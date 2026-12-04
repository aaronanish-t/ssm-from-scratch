"""Generation cost as the context grows: time per new token and cache memory.

    python -m ssm.inference_bench

For each model the context is filled one token at a time (building the cache
the way generation does), and at each checkpoint length L the next 32 tokens
are timed. Weights are random: latency and memory do not depend on what the
model has learned, only on its shape, so the models are built at the same
size as the trained ones but with room for long contexts.

Results go to results/inference.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .model import LM, ModelConfig, cache_bytes

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = ("AAAA", "MMMM", "MMAM", "LLLL")


@torch.no_grad()
def bench(pattern: str, lengths: list[int], timed: int = 32, vocab: int = 149) -> list[dict]:
    torch.manual_seed(0)
    model = LM(ModelConfig(vocab_size=vocab, pattern=pattern, block_size=max(lengths) + timed)).eval()
    caches = [None] * len(model.layers)
    tok = torch.zeros(1, dtype=torch.long)
    rows, pos = [], 0
    for L in lengths:
        while pos < L:
            _, caches = model.step(tok, pos, caches)
            pos += 1
        t0 = time.perf_counter()
        for _ in range(timed):
            _, caches = model.step(tok, pos, caches)
            pos += 1
        rows.append({"pattern": pattern, "context": L, "ms_per_token": round(1000 * (time.perf_counter() - t0) / timed, 3),
                     "cache_kb": round(cache_bytes(caches) / 1024, 1)})
        print(rows[-1], flush=True)
    return rows


@torch.no_grad()
def forward_throughput(pattern: str, lengths: list[int], vocab: int = 149, repeats: int = 3) -> list[dict]:
    """Tokens per second for one full forward pass over a sequence of length T (the training / prefill path)."""
    torch.manual_seed(0)
    model = LM(ModelConfig(vocab_size=vocab, pattern=pattern, block_size=max(lengths))).eval()
    rows = []
    for T in lengths:
        x = torch.zeros(1, T, dtype=torch.long)
        model(x)  # warm up
        t0 = time.perf_counter()
        for _ in range(repeats):
            model(x)
        rows.append({"pattern": pattern, "length": T, "tokens_per_s": round(repeats * T / (time.perf_counter() - t0))})
        print(rows[-1], flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", default="256,1024,4096,8192")
    ap.add_argument("--forward-lengths", default="256,1024,4096,8192")
    args = ap.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    flens = [int(x) for x in args.forward_lengths.split(",")]
    out = {"generation": [r for p in PATTERNS for r in bench(p, lengths)],
           "forward": [r for p in PATTERNS for r in forward_throughput(p, flens)],
           "threads": torch.get_num_threads()}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "inference.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
