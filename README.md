# Mamba-2 from scratch, against a Transformer and a hybrid

[![tests](https://github.com/aaronanish-t/ssm-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/aaronanish-t/ssm-from-scratch/actions/workflows/tests.yml)

A from-scratch PyTorch implementation of the **Mamba-2 selective state space layer**
(the SSD algorithm from Dao & Gu, *Transformers are SSMs*, 2024), and a controlled comparison
with attention: same data, same parameter count (~0.8M), same training tokens, three seeds each.

Four questions, each with its own measurement:

1. **Quality.** At equal size and data, how does a state space model compare with attention on
   character-level language modelling? (validation bits per character, mean ± sd over seeds,
   Welch t-test)
2. **Context.** Can the models use more context than they were trained with? (loss on the same
   text with 128 to 2048 characters of history)
3. **Inference cost.** What does one new token cost as the context grows? (time per token and
   cache memory, plus full-sequence throughput)
4. **Distillation across architectures.** Does a student trained on the other architecture's
   soft predictions beat the same student trained from scratch? The better of the Transformer
   and Mamba-2 (by mean validation loss) teaches the other, seed for seed, with
   `loss = (1 - α)·CE + α·T²·KL(teacher ‖ student)` at temperature T = 2, α = 0.5 (Hinton et al.,
   2015). Validation is plain cross-entropy, so the numbers compare directly.

The data is ~30M characters of Malayalam Wikipedia, the same corpus and preprocessing as
[malayalam-transformer](https://github.com/aaronanish-t/malayalam-transformer). Everything ran on
a laptop CPU (Intel i5-1235U, no GPU), so the models are small; the code runs unchanged on a GPU.

## Results

<!-- RESULTS:START -->
_Run the commands below to fill this in._
<!-- RESULTS:END -->

## The layer

For each head, Mamba-2 runs a linear recurrence over time with a P×N state:

```
state_t = exp(dt_t · A) · state_{t-1} + dt_t · x_t B_tᵀ
y_t     = state_t C_t + D · x_t
```

`A < 0` is learned per head, so `exp(dt_t · A)` is a decay between 0 and 1. The step size
`dt_t` and the vectors `B_t`, `C_t` are computed from the input, so the model decides, token by
token, how much to forget and what to write: that is what makes it *selective*. Around the
recurrence, the block follows Mamba-2: one input projection produces `z, x, B, C, dt`; a causal
depthwise convolution (width 4) runs over `x, B, C`; the output is normalised, gated by
`silu(z)` and projected back.

`ssm/ssd.py` computes the recurrence two ways:

- `ssd_recurrent`: a plain loop over time. Obviously correct, and what generation uses: each new
  token updates a fixed-size state.
- `ssd_chunked`: the SSD algorithm. The sequence is cut into chunks; inside a chunk the output is
  `(C Bᵀ ⊙ decay mask) x`, which is masked attention with a decay instead of a softmax; between
  chunks only the small state is passed on. Cost is linear in length and mostly matrix
  multiplies.

`tests/test_ssd.py` checks that both agree to 1e-9 for chunk sizes from 1 to longer than the
sequence, that a run can be split and resumed from the state, and that the output is causal.
`tests/test_model.py` checks that token-by-token generation with caches gives exactly the logits
of the full forward pass, for every model.

## The comparison

Every layer is `x + Mixer(RMSNorm(x))` followed by `x + MLP(RMSNorm(x))`; only the mixer changes:

| pattern | mixers | positions |
|---|---|---|
| `AAAA` | 4 × causal self-attention (4 heads), PyTorch's fused kernel | learned, 256 |
| `MMMM` | 4 × Mamba-2 (10 heads of 16 channels, state size 16) | none needed |
| `MMAM` | 3 × Mamba-2 + 1 attention in the third layer | none (as in Jamba) |

The Mamba-2 width (160) was chosen so that a Mamba-2 mixer has about as many parameters as an
attention mixer; the whole models differ by under 3%, and most of that is the Transformer's
position table. Training: 1200 steps of 16 × 256 characters (4.9M characters), AdamW, lr 3e-3
with warm-up and cosine decay, the same data order for every model with the same seed, and
validation on the same fixed windows for every run.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m ssm.data                                     # ~30M characters of Malayalam Wikipedia
for s in 0 1 2; do for p in AAAA MMMM MMAM; do python -m ssm.train --pattern $p --seed $s; done; done
python -m ssm.length_eval                              # results/length.json
python -m ssm.inference_bench                          # results/inference.json
# distillation, e.g. Transformer teacher -> Mamba-2 student, for seeds 0 1 2:
python -m ssm.train --pattern MMMM --seed 0 --teacher runs/AAAA_s0   # -> runs/MMMM_kd_s0
python -m ssm.report                                   # tables above + results/val_curves.png
pytest                                                 # 28 tests, tiny models, no download
```

## Layout

```
ssm/
  ssd.py              the SSD recurrence: reference loop and chunked algorithm
  model.py            Mamba-2 mixer, attention mixer, the language model, cached generation
  data.py             corpus download, cleaning, character vocabulary
  train.py            one training run -> runs/<pattern>_s<seed>/ (optionally distilled from a teacher)
  length_eval.py      loss with more context than in training
  inference_bench.py  per-token latency and cache size vs context; forward throughput
  report.py           README tables (mean ± sd, Welch t-test) and the validation-curve plot
tests/
```

## Limits

- Small models (~0.8M parameters) and short training on a CPU. The ranking between
  architectures can change with scale; the point here is a careful, reproducible comparison
  and a verified implementation, not a state-of-the-art number.
- `ssd_chunked` is plain PyTorch. The official Mamba-2 uses fused Triton kernels on GPU, so the
  training speed here says little about optimised implementations; the generation-cost
  comparison (fixed state vs growing cache) does not depend on kernels.
- Three seeds per model. The p-values are reported so small differences are not over-read.

## References

- T. Dao and A. Gu, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through
  Structured State Space Duality*, ICML 2024.
- A. Gu and T. Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023.
- O. Lieber et al., *Jamba: A Hybrid Transformer-Mamba Language Model*, 2024.
- G. Hinton, O. Vinyals and J. Dean, *Distilling the Knowledge in a Neural Network*, 2015.
- J. Wang et al., *The Mamba in the Llama: Distilling and Accelerating Hybrid Models*, 2024.

## License

[MIT](LICENSE)
