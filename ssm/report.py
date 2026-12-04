"""Turn runs/ and results/ into the README results section and two plots.

    python -m ssm.report

Quality numbers are the mean and standard deviation over seeds. Everything
between <!-- RESULTS:START --> and <!-- RESULTS:END --> in README.md is replaced.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .train import RUNS_DIR

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
NAMES = {"AAAA": "Transformer (4 attention layers)", "MMMM": "Mamba-2 (4 SSD layers)",
         "MMAM": "Hybrid (3 SSD + 1 attention)", "LLLL": "Liquid CfC (4 CfC layers)"}
ORDER = list(NAMES)


def load_runs() -> dict[str, list[dict]]:
    by = defaultdict(list)
    for p in sorted(RUNS_DIR.glob("*/result.json")):
        r = json.loads(p.read_text())
        r["curve"] = [json.loads(line) for line in (p.parent / "log.jsonl").read_text().splitlines()]
        key = f"{r['pattern']}<-{r['teacher'].split('_s')[0]}" if r.get("teacher") else r["pattern"]
        by[key].append(r)        # distilled runs are kept apart from runs trained from scratch
    return by


def distillation_table(by) -> str:
    """Each distilled student next to the same architecture trained from scratch (same seeds, steps, data)."""
    lines = ["| student | teacher | seeds | val bits/char, from scratch | val bits/char, distilled | change | p (Welch t) |",
             "|---|---|---|---|---|---|---|"]
    for key in sorted(k for k in by if "<-" in k):
        student, teacher = key.split("<-")
        kd = [r["val_bpc"] for r in by[key]]
        scratch = [r["val_bpc"] for r in by.get(student, [])]
        if not scratch:
            continue
        lines.append(f"| {NAMES.get(student, student)} | {NAMES.get(teacher, teacher)} | {len(kd)} | "
                     f"{mean_std(scratch)} | **{mean_std(kd)}** | {np.mean(kd) - np.mean(scratch):+.3f} | "
                     f"{welch_t(kd, scratch)} |")
    return "\n".join(lines)


def mean_std(xs: list[float]) -> str:
    return f"{np.mean(xs):.3f} ± {np.std(xs, ddof=1):.3f}" if len(xs) > 1 else f"{xs[0]:.3f}"


def welch_t(a: list[float], b: list[float]) -> str:
    """Two-sided Welch t-test p-value (normal approximation is too loose for 3 seeds, so use scipy if present)."""
    try:
        from scipy.stats import ttest_ind
    except ImportError:
        return "n/a"
    if len(a) < 2 or len(b) < 2:
        return "n/a"
    return f"{ttest_ind(a, b, equal_var=False).pvalue:.3f}"


def quality_table(by) -> str:
    base = [r["val_bpc"] for r in by.get("AAAA", [])]
    lines = ["| model | parameters | seeds | val bits/char (mean ± sd) | vs Transformer | p (Welch t) | train time | train tokens/s |",
             "|---|---|---|---|---|---|---|---|"]
    for p in ORDER:
        runs = by.get(p)
        if not runs:
            continue
        bpc = [r["val_bpc"] for r in runs]
        delta = "—" if p == "AAAA" or not base else f"{np.mean(bpc) - np.mean(base):+.3f}"
        pval = "—" if p == "AAAA" else welch_t(bpc, base)
        lines.append(f"| {NAMES[p]} | {runs[0]['n_params']:,} | {len(runs)} | **{mean_std(bpc)}** | {delta} | {pval} "
                     f"| {np.mean([r['train_seconds'] for r in runs]) / 60:.1f} min "
                     f"| {np.mean([r['train_tokens_per_s'] for r in runs]):,.0f} |")
    return "\n".join(lines)


def length_table(rows: list[dict]) -> str:
    ctx = sorted({r["context"] for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[(r["pattern"], r["context"])].append(r["loss"] / math.log(2))
    lines = ["| model | " + " | ".join(f"context {c}" for c in ctx) + " |", "|---|" + "---|" * len(ctx)]
    for p in ORDER:
        if not any(k[0] == p for k in by):
            continue
        cells = [f"{np.mean(by[(p, c)]):.3f}" if by.get((p, c)) else "can't run" for c in ctx]
        lines.append(f"| {NAMES[p]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def inference_tables(inf: dict) -> str:
    gen = inf["generation"]
    ctx = sorted({r["context"] for r in gen})
    lines = ["| model | " + " | ".join(f"{c:,} tokens" for c in ctx) + " |", "|---|" + "---|" * len(ctx)]
    for p in ORDER:
        rs = {r["context"]: r for r in gen if r["pattern"] == p}
        if rs:
            lines.append(f"| {NAMES[p]} | " + " | ".join(
                f"{rs[c]['ms_per_token']:.2f} ms, {rs[c]['cache_kb']:,.0f} KB" for c in ctx) + " |")
    fwd = inf["forward"]
    lens = sorted({r["length"] for r in fwd})
    lines += ["", "Full forward pass (training and prompt processing), tokens per second:", "",
              "| model | " + " | ".join(f"length {t:,}" for t in lens) + " |", "|---|" + "---|" * len(lens)]
    for p in ORDER:
        rs = {r["length"]: r for r in fwd if r["pattern"] == p}
        if rs:
            lines.append(f"| {NAMES[p]} | " + " | ".join(f"{rs[t]['tokens_per_s']:,}" for t in lens) + " |")
    return "\n".join(lines)


def plot(by) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for p in ORDER:
        runs = by.get(p)
        if not runs:
            continue
        steps = [c["step"] for c in runs[0]["curve"]]
        vals = np.array([[c["val_loss"] / math.log(2) for c in r["curve"]] for r in runs])
        m, s = vals.mean(0), vals.std(0)
        ax.plot(steps, m, label=NAMES[p])
        ax.fill_between(steps, m - s, m + s, alpha=0.2)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation bits per character")
    ax.set_title("Malayalam character LM, ~0.8M parameters (mean ± sd over seeds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "val_curves.png", dpi=150)


def main() -> None:
    by = load_runs()
    if not by:
        raise SystemExit("no finished runs under runs/")
    RESULTS.mkdir(exist_ok=True)
    plot(by)
    parts = [START, "### Quality at equal parameters and equal training tokens", "", quality_table(by), "",
             "![validation curves](results/val_curves.png)", ""]
    if any("<-" in k for k in by):
        parts += ["### Knowledge distillation across architectures", "", distillation_table(by), ""]
    if (RESULTS / "length.json").exists():
        parts += ["### Longer context than in training (bits/char on the same last 128 characters)", "",
                  length_table(json.loads((RESULTS / "length.json").read_text())), ""]
    if (RESULTS / "inference.json").exists():
        inf = json.loads((RESULTS / "inference.json").read_text())
        parts += [f"### Generation cost per new token, by context length (CPU, {inf['threads']} threads, batch 1)", "",
                  inference_tables(inf), ""]
    parts.append(END)
    text = README.read_text(encoding="utf-8")
    pre, _, rest = text.partition(START)
    _, _, post = rest.partition(END)
    README.write_text(pre + "\n".join(parts) + post, encoding="utf-8")
    print("updated README.md")


if __name__ == "__main__":
    main()
