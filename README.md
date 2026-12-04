# Mamba-2 from scratch, against a Transformer, a hybrid and a liquid network

[![tests](https://github.com/aaronanish-t/ssm-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/aaronanish-t/ssm-from-scratch/actions/workflows/tests.yml)

A from-scratch PyTorch implementation of the **Mamba-2 selective state space layer**
(the SSD algorithm from Dao & Gu, *Transformers are SSMs*, 2024), and a controlled comparison
with attention and with a liquid neural network (the closed-form continuous-time cell of
Hasani et al., 2022): same data, same parameter count (~0.8M), same training tokens, three seeds
each.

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
### Quality at equal parameters and equal training tokens

| model | parameters | seeds | val bits/char (mean ± sd) | vs Transformer | p (Welch t) | train time | train tokens/s |
|---|---|---|---|---|---|---|---|
| Transformer (4 attention layers) | 841,984 | 3 | **2.700 ± 0.039** | — | — | 8.5 min | 9,726 |
| Mamba-2 (4 SSD layers) | 818,936 | 3 | **2.281 ± 0.003** | -0.420 | 0.003 | 12.1 min | 6,788 |
| Hybrid (3 SSD + 1 attention) | 816,506 | 3 | **2.296 ± 0.004** | -0.404 | 0.003 | 11.2 min | 7,348 |

![validation curves](results/val_curves.png)

### Longer context than in training (bits/char on the same last 128 characters)

| model | context 128 | context 256 | context 512 | context 1024 | context 2048 |
|---|---|---|---|---|---|
| Transformer (4 attention layers) | 2.734 | 2.737 | can't run | can't run | can't run |
| Mamba-2 (4 SSD layers) | 2.326 | 2.293 | 2.293 | 2.293 | 2.293 |
| Hybrid (3 SSD + 1 attention) | 2.344 | 2.309 | 2.314 | 2.317 | 2.321 |

### Generation cost per new token, by context length (CPU, 10 threads, batch 1)

| model | 256 tokens | 1,024 tokens | 4,096 tokens | 8,192 tokens |
|---|---|---|---|---|
| Transformer (4 attention layers) | 3.45 ms, 1,152 KB | 4.16 ms, 4,224 KB | 7.25 ms, 16,512 KB | 12.76 ms, 32,896 KB |
| Mamba-2 (4 SSD layers) | 5.00 ms, 49 KB | 4.91 ms, 49 KB | 5.51 ms, 49 KB | 5.44 ms, 49 KB |
| Hybrid (3 SSD + 1 attention) | 5.17 ms, 325 KB | 5.39 ms, 1,093 KB | 5.86 ms, 4,165 KB | 6.97 ms, 8,261 KB |

Full forward pass (training and prompt processing), tokens per second:

| model | length 256 | length 1,024 | length 4,096 | length 8,192 |
|---|---|---|---|---|
| Transformer (4 attention layers) | 22,156 | 26,178 | 14,458 | 8,804 |
| Mamba-2 (4 SSD layers) | 7,535 | 16,207 | 12,314 | 8,042 |
| Hybrid (3 SSD + 1 attention) | 9,514 | 18,225 | 12,506 | 8,237 |

<!-- RESULTS:END -->

### What the numbers say

- **Quality.** At this budget (1,200 steps, 4.9M characters) both models with SSD layers beat
  attention by about 0.4 bits/char, across all three seeds (p = 0.003). This is a statement about
  *short training at small scale*: every validation curve is still falling at the last step, the
  Transformer's most steeply, and the learning rate was shared, not tuned per architecture. It
  shows that Mamba-2 learns faster early on; it does not show which model would be better when
  trained to convergence.
- **Context.** Mamba-2 gets better from 128 to 256 characters of history and then stays flat out to
  2,048 (8× its training length): it neither uses the extra context nor breaks on it. The hybrid
  degrades slowly past 256 (2.309 → 2.321), which is the attention layer seeing lengths it never
  trained on. The Transformer cannot run past 256 at all because of its learned position table.
- **Generation cost.** Per new token, attention's cache grows linearly (33 MB at 8,192 tokens) and
  its time grows with it (3.5 → 12.8 ms). Mamba-2's state is 49 KB at every length and its time
  stays about 5 ms. At short contexts attention is faster on this CPU; the lines cross between
  1,024 and 4,096 tokens. The hybrid sits in between, with a cache a quarter of the Transformer's.
- **Training throughput.** The plain-PyTorch chunked scan is slower than PyTorch's fused attention
  at short lengths (7.5k vs 22k tokens/s at 256) and catches up by 8,192, where attention's
  quadratic cost shows. Fused GPU kernels would change these absolute numbers.
- **Distillation.** The three distillation runs (Mamba-2 teacher, Transformer student) are queued
  and their table will be added here when they finish.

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

## The liquid cell

`ssm/cfc.py` implements the closed-form continuous-time (CfC) cell, the fast form of a liquid
time-constant network (Hasani et al., 2022), as in the default mode of the authors' `ncps`
package:

```
z     = lecun_tanh(W_in x_t + W_rec h_{t-1} + b)
h_t   = tanh(f(z)) · (1 - σ(a(z)·Δt + b(z))) + tanh(g(z)) · σ(a(z)·Δt + b(z))
```

The interpolation gate depends on the elapsed time Δt, which is what lets the cell handle
irregularly sampled data. Characters are evenly spaced, so Δt = 1 here and that ability is not
tested. Like Mamba-2 it keeps a fixed-size state, but its update is non-linear in `h`, so there is
no parallel scan: training loops over the 256 positions (the input half of the backbone is still
computed for all positions at once). The tests check the cell the same way as the others: causal,
step-by-step generation equal to the full forward pass, and a constant-size cache.

## The comparison

Every layer is `x + Mixer(RMSNorm(x))` followed by `x + MLP(RMSNorm(x))`; only the mixer changes:

| pattern | mixers | positions |
|---|---|---|
| `AAAA` | 4 × causal self-attention (4 heads), PyTorch's fused kernel | learned, 256 |
| `MMMM` | 4 × Mamba-2 (10 heads of 16 channels, state size 16) | none needed |
| `MMAM` | 3 × Mamba-2 + 1 attention in the third layer | none (as in Jamba) |
| `LLLL` | 4 × liquid CfC cell (state 96, backbone 96) | none needed |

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
for s in 0 1 2; do for p in AAAA MMMM MMAM LLLL; do python -m ssm.train --pattern $p --seed $s; done; done
python -m ssm.length_eval                              # results/length.json
python -m ssm.inference_bench                          # results/inference.json
# distillation, e.g. Transformer teacher -> Mamba-2 student, for seeds 0 1 2:
python -m ssm.train --pattern MMMM --seed 0 --teacher runs/AAAA_s0   # -> runs/MMMM_kd_s0
python -m ssm.report                                   # tables above + results/val_curves.png
pytest                                                 # 34 tests, tiny models, no download
```

## Layout

```
ssm/
  ssd.py              the SSD recurrence: reference loop and chunked algorithm
  cfc.py              the liquid closed-form continuous-time (CfC) cell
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
- R. Hasani et al., *Closed-form continuous-time neural networks*, Nature Machine Intelligence, 2022.
- R. Hasani et al., *Liquid Time-constant Networks*, AAAI 2021.

## License

[MIT](LICENSE)
