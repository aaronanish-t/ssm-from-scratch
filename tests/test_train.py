import json

import numpy as np
import pytest

from ssm import train as train_mod
from ssm.data import build_vocab, clean_article, encode
from ssm.train import TrainConfig, lr_at


@pytest.fixture
def tiny_data(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    # a repeating pattern is learnable within a few steps
    ids = np.tile(np.arange(10, dtype=np.uint16), 3000)
    noise = rng.integers(0, 10, ids.shape).astype(np.uint16)
    ids[::7] = noise[::7]
    ids[:27000].tofile(tmp_path / "train.bin")
    ids[27000:].tofile(tmp_path / "val.bin")
    (tmp_path / "tokenizer.json").write_text(json.dumps([str(i) for i in range(10)]))
    monkeypatch.setattr(train_mod, "RUNS_DIR", tmp_path / "runs")
    return tmp_path


@pytest.mark.parametrize("pattern", ["AA", "MM"])
def test_a_short_run_learns_and_writes_its_files(tiny_data, pattern):
    cfg = TrainConfig(pattern=pattern, steps=60, block_size=32, batch_size=8, eval_every=30,
                      eval_batches=2, warmup=5, lr=3e-3)
    res = train_mod.train(cfg, data_dir=tiny_data)
    run = tiny_data / "runs" / f"{pattern}_s0"
    assert {"config.json", "log.jsonl", "result.json", "model.pt"} <= {p.name for p in run.iterdir()}
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert log[-1]["val_loss"] < log[0]["val_loss"] or log[-1]["val_loss"] < 2.0
    assert res["val_loss"] < np.log(10)  # better than guessing among 10 symbols


def test_kd_loss_is_zero_for_identical_logits_and_positive_otherwise():
    import torch

    torch.manual_seed(0)
    a = torch.randn(2, 5, 7)
    assert train_mod.kd_loss(a, a, temperature=2.0).item() == pytest.approx(0.0, abs=1e-6)
    assert train_mod.kd_loss(a, torch.randn(2, 5, 7), temperature=2.0).item() > 0


def test_distillation_run_uses_a_frozen_teacher(tiny_data):
    import torch

    small = dict(steps=40, block_size=32, batch_size=8, eval_every=20, eval_batches=2, warmup=5, lr=3e-3)
    train_mod.train(TrainConfig(pattern="AA", **small), data_dir=tiny_data)
    teacher_dir = tiny_data / "runs" / "AA_s0"
    before = torch.load(teacher_dir / "model.pt")["model"]
    res = train_mod.train(TrainConfig(pattern="MM", teacher=str(teacher_dir), kd_alpha=0.5, **small),
                          data_dir=tiny_data)
    assert res["name"] == "MM_kd_s0" and res["teacher"] == "AA_s0"
    assert res["val_loss"] < np.log(10)
    after = torch.load(teacher_dir / "model.pt")["model"]
    assert all(torch.equal(before[k], after[k]) for k in before)       # teacher untouched


def test_lr_schedule():
    cfg = TrainConfig(lr=1e-3, warmup=10, steps=100, min_lr_ratio=0.1)
    assert lr_at(0, cfg) < lr_at(9, cfg) <= 1e-3
    assert abs(lr_at(100, cfg) - 1e-4) < 1e-9


def test_data_cleaning_keeps_malayalam_lines_only():
    text = "കേരളം ഭാരതത്തിലെ ഒരു സംസ്ഥാനമാണ്.\nThis line is English only, so it goes.\nshort"
    assert clean_article(text) == "കേരളം ഭാരതത്തിലെ ഒരു സംസ്ഥാനമാണ്."


def test_vocab_maps_rare_characters_to_unknown():
    text = "a" * 100000 + "b" * 100000 + "z"
    vocab = build_vocab(text)
    assert vocab[0] == "�" and "z" not in vocab
    assert encode("abz", vocab).tolist() == [vocab.index("a"), vocab.index("b"), 0]
