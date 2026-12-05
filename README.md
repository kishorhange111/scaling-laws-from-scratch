# scaling-laws-from-scratch

Chinchilla-style scaling laws from scratch: byte-level GPTs trained on the Python standard library. The experiment runs IsoFLOP sweeps, fits the compute-optimal N\*(C) and D\*(C) (approach 2), and fits a parametric L(N, D) = E + A/N^α + B/D^β (approach 3).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kishorhange111/scaling-laws-from-scratch/blob/main/notebooks/colab_sweep.ipynb)

## Setup

- **Data:** `<python>/Lib/**/*.py`, byte-level (vocab 256), split **by file** with 5% held out, so there's no leakage between near-duplicate lines. It is already present wherever Python is installed, so nothing needs downloading. The corpus depends on the Python version, so every run records a fingerprint (version, byte counts, crc32), and results are only compared within one fingerprint.
- **Model:** pre-LN GPT with causal SDPA, GELU MLP and tied embeddings. N counts non-embedding parameters (12·L·d²), and C = 6·N·D.
- **Grid:** 11 shapes from 3k to 2.6M parameters, with 6 shapes per budget centred on the running estimate of N\*. Each run trains with AdamW, warmup plus cosine to 10%, and a width-scaled learning rate.

## What the pilots showed (CPU)

**Batch size decides whether the IsoFLOP curve has a minimum at all.** At C = 1e12 FLOPs:

| model N | 4,096-token batches (`results/ablation_b32_t128`) | 1,024-token batches (`results/cpu_pilot_b16_t64`) |
|---|---|---|
| 3k | — | 1.964 (53k steps) |
| 7k | — | 1.789 |
| 12k | **1.783** (3.3k steps) | 1.692 |
| 25k | 1.918 | **1.627** (6.6k steps) |
| 55k | 2.063 | 1.656 |
| 147k | 2.313 (275 steps) | 1.906 (1.1k steps) |

Validation loss is in nats per byte.

- **With 4,096-token batches the curve falls all the way to the smallest model.** The larger models got only 275–735 optimizer steps, so they were step-starved rather than data-starved, and the "optimum" sat on the grid edge.
- **With 1,024-token batches there is a clear interior minimum** at N ≈ 25k, and every model does better at equal compute.
- **At small compute the batch must sit below the critical batch size.** Otherwise the fit measures optimisation steps, not the N/D trade-off, and an IsoFLOP fit taken from the first grid would have been meaningless.

## Full sweep (Colab A100)

There are 30 runs: 5 budgets from 1e12 to 1e14 FLOPs, with 6 model sizes each, from 3k to 2.65M non-embedding parameters. They ran on one A100-SXM4-40GB, six at a time, with 1,024-token batches and Python 3.13.16's standard library as the corpus (10.25 MB train, 0.90 MB validation). Every run, the fits and the plot are in [results/colab_a100](results/colab_a100).

![IsoFLOP curves, compute-optimal allocation, parametric fit](results/colab_a100/scaling.png)

| budget C | N_opt | D_opt (bytes) | D/N | epochs at D_opt | L_opt (nats/byte) |
|---|---|---|---|---|---|
| 1e12 | 24k | 6.9M | 287 | 0.67 | 1.677 |
| 3e12 | 57k | 8.7M | 153 | 0.85 | 1.502 |
| 1e13 | 132k | 12.6M | 96 | 1.23 | 1.373 |
| 3e13 | 271k | 18.4M | 68 | 1.79 | 1.271 |
| 1e14 | 665k | 25.1M | 38 | 2.45 | 1.146 |

Every budget has an interior minimum: the parabola's vertex lies inside its grid, with worse models on both sides.

- **Approach 2 (IsoFLOP minima):** N_opt ∝ C^0.711 and D_opt ∝ C^0.289.
- **Approach 3 (parametric):** L = 0.900 + 13.2 / N^0.308 + 2.39e4 / D^0.747. Its RMSE over all 30 runs is 0.021, and it implies N_opt ∝ C^0.708. The two methods agree to 0.003 in the exponent.

**Why the exponent is not Chinchilla's 0.5.** The corpus is small. At the optimum, the model sees its data 0.67 times at 1e12 and 2.45 times at 1e14, so the optimum crosses one epoch between 3e12 and 1e13. Once data repeats, each extra token is worth less than a fresh one, so the compute-optimal allocation shifts toward parameters. That is the data-constrained regime of Muennighoff et al. (2023), and D/N falls from 287 to 38 across the sweep instead of staying constant. The fitted β = 0.75 against α = 0.31 says the same thing: the D term saturates fast on repeated bytes. A Chinchilla-style N ∝ C^0.5 would need a corpus large enough that D_opt stays under one epoch at every budget, or about 2.5× more data for this range.

## Run

```
pip install -e ".[dev]"
pytest -q
python -m scaling.cli plan --budgets 1e12 3e12 1e13 3e13 1e14 --max-tokens 3e8
python -m scaling.cli run  --budgets 1e12 3e12 1e13 3e13 1e14 --per-budget 6 --max-tokens 3e8 --workers 6 --threads 1 --device cuda --out results  # the A100 sweep
python -m scaling.cli fit  --out results       # fits.json, fits.md, scaling.png
```
