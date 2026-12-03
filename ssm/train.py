"""Train one model and write runs/<name>/ (config, log, result).

    python -m ssm.train --pattern MMMM --seed 0
    python -m ssm.train --pattern AAAA --seed 0

Every run sees the same number of tokens. Validation loss is measured on the
same fixed windows every time (a separate seeded generator), so curves from
different runs are directly comparable.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .data import DATA_DIR, load_split, vocab_size
from .model import LM, ModelConfig

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
EVAL_SEED = 2024


@dataclass
class TrainConfig:
    pattern: str = "MMMM"
    seed: int = 0
    name: str = ""                # default: <pattern>_s<seed>
    block_size: int = 256
    batch_size: int = 16
    steps: int = 1200
    lr: float = 3e-3
    min_lr_ratio: float = 0.1
    warmup: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batches: int = 16
    threads: int = 0              # 0 = PyTorch default
    teacher: str = ""             # run directory of a trained model to distil from ("" = no distillation)
    kd_alpha: float = 0.5         # weight of the distillation term; 1 - kd_alpha on the usual loss
    kd_temperature: float = 2.0   # softens both distributions before comparing them


def batch(data: torch.Tensor, block: int, size: int, gen: torch.Generator):
    ix = torch.randint(len(data) - block - 1, (size,), generator=gen)
    x = torch.stack([data[i:i + block] for i in ix])
    y = torch.stack([data[i + 1:i + block + 1] for i in ix])
    return x, y


@torch.no_grad()
def evaluate(model: LM, data: torch.Tensor, block: int, size: int, n: int) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(EVAL_SEED)
    losses = [model(*batch(data, block, size, gen))[1].item() for _ in range(n)]
    model.train()
    return float(np.mean(losses))


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Hinton et al. (2015) distillation: KL(teacher || student) on temperature-softened distributions,
    averaged over positions and scaled by T^2 so its gradient size does not depend on T."""
    t = temperature
    s = torch.log_softmax(student_logits.flatten(0, 1) / t, dim=-1)
    q = torch.log_softmax(teacher_logits.flatten(0, 1) / t, dim=-1)
    return torch.nn.functional.kl_div(s, q, log_target=True, reduction="batchmean") * t * t


def load_teacher(run_dir: str) -> LM:
    ckpt = torch.load(Path(run_dir) / "model.pt")
    teacher = LM(ModelConfig(**ckpt["config"]))
    teacher.load_state_dict(ckpt["model"])
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher.eval()


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def train(cfg: TrainConfig, data_dir: Path = DATA_DIR) -> dict:
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    name = cfg.name or (f"{cfg.pattern}_kd_s{cfg.seed}" if cfg.teacher else f"{cfg.pattern}_s{cfg.seed}")
    teacher = load_teacher(cfg.teacher) if cfg.teacher else None
    run = RUNS_DIR / name
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    train_data = torch.from_numpy(load_split("train", data_dir))
    val_data = torch.from_numpy(load_split("val", data_dir))
    mcfg = ModelConfig(vocab_size=vocab_size(data_dir), pattern=cfg.pattern, block_size=cfg.block_size)
    model = LM(mcfg)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(cfg.seed)
    (run / "config.json").write_text(json.dumps({**asdict(cfg), "model": mcfg.to_dict(),
                                                 "n_params": model.num_params()}, indent=2))
    print(f"[{name}] {model.num_params():,} params | {cfg.steps} steps x {cfg.batch_size * cfg.block_size} tokens")

    log = (run / "log.jsonl").open("w")
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1, cfg)
        x, y = batch(train_data, cfg.block_size, cfg.batch_size, gen)
        logits, loss = model(x, y)
        if teacher is not None:
            with torch.no_grad():
                teacher_logits, _ = teacher(x)
            loss = (1 - cfg.kd_alpha) * loss + cfg.kd_alpha * kd_loss(logits, teacher_logits, cfg.kd_temperature)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            val = evaluate(model, val_data, cfg.block_size, cfg.batch_size, cfg.eval_batches)
            rec = {"step": step, "train_loss": round(loss.item(), 4), "val_loss": round(val, 4),
                   "elapsed": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"[{name}] step {step} | train {loss.item():.4f} | val {val:.4f} | {rec['elapsed']:.0f}s", flush=True)
    log.close()

    seconds = time.time() - t0
    torch.save({"model": model.state_dict(), "config": mcfg.to_dict()}, run / "model.pt")
    result = {"name": name, "pattern": cfg.pattern, "seed": cfg.seed, "n_params": model.num_params(),
              "teacher": Path(cfg.teacher).name if cfg.teacher else None,
              "val_loss": rec["val_loss"], "val_bpc": rec["val_loss"] / math.log(2),
              "train_seconds": round(seconds, 1),
              "train_tokens_per_s": round(cfg.steps * cfg.batch_size * cfg.block_size / seconds)}
    (run / "result.json").write_text(json.dumps(result, indent=2))
    return result


def parse_args(argv=None) -> TrainConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f, default in asdict(TrainConfig()).items():
        ap.add_argument("--" + f.replace("_", "-"), type=type(default), default=default)
    return TrainConfig(**vars(ap.parse_args(argv)))


if __name__ == "__main__":
    print(json.dumps(train(parse_args()), indent=2))
