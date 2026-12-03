"""Does a model use context longer than it was trained on?

    python -m ssm.length_eval

Every trained model (runs/*/model.pt) is scored on the same validation windows
at several context lengths. Only the last 128 characters of each window are
scored, so a longer window means more history before the same scored text:
if loss falls as the window grows, the model is using the extra context.

The attention model has learned position embeddings for 256 positions only,
so it cannot be run past its training length; those cells are left empty.

Results go to results/length.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import DATA_DIR, load_split
from .model import LM, ModelConfig
from .train import RUNS_DIR

ROOT = Path(__file__).resolve().parent.parent
SCORED = 128


@torch.no_grad()
def scored_loss(model: LM, val: torch.Tensor, length: int, starts: list[int], batch: int = 8) -> float:
    """Mean loss over the last SCORED targets of windows that all END at the same places."""
    total, count = 0.0, 0
    for i in range(0, len(starts), batch):
        ends = starts[i:i + batch]
        x = torch.stack([val[e - length:e] for e in ends])
        y = torch.stack([val[e - length + 1:e + 1] for e in ends])
        logits, _ = model(x)
        loss = F.cross_entropy(logits[:, -SCORED:].flatten(0, 1), y[:, -SCORED:].flatten(), reduction="sum")
        total += loss.item()
        count += SCORED * len(ends)
    return total / count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", default="128,256,512,1024,2048")
    ap.add_argument("--windows", type=int, default=64)
    args = ap.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    val = torch.from_numpy(load_split("val", DATA_DIR))
    rng = np.random.default_rng(0)
    ends = sorted(rng.integers(max(lengths), len(val) - 1, args.windows).tolist())  # same scored text for all

    rows = []
    for path in sorted(RUNS_DIR.glob("*/model.pt")):
        if "_kd_" in path.parent.name:      # distilled students are compared separately
            continue
        ckpt = torch.load(path, map_location="cpu")
        model = LM(ModelConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        model.eval()
        for L in lengths:
            if model.pos is not None and L > model.cfg.block_size:
                continue
            loss = scored_loss(model, val, L, ends)
            rows.append({"run": path.parent.name, "pattern": model.cfg.pattern, "context": L, "loss": round(loss, 4)})
            print(rows[-1], flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "length.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
