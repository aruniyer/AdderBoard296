# AdderBoard296

**296-parameter** transformer that adds two 10-digit numbers with **99.84% accuracy** — an improvement over the [311-parameter model](https://github.com/anadim/AdderBoard) by rezabyt on the [AdderBoard leaderboard](https://github.com/anadim/AdderBoard).

## Key Idea

The [rezabyt 311p model](https://github.com/anadim/AdderBoard) uses a learned low-rank positional embedding (rank-3 factorization over 33 positions × 4 dims = **111 params**). We replace this with a **fixed Chebyshev polynomial basis** plus learned coefficients — $K$ Chebyshev polynomials $T_0, T_1, \ldots, T_{K-1}$ evaluated at each position, with a learned $(K \times d_\text{model})$ coefficient matrix. Using $K = 24$:

$$\text{PE}[t] = \sum_{k=0}^{K-1} T_k\!\left(\frac{2t}{T{-}1} - 1\right) \cdot \mathbf{c}_k, \qquad \mathbf{c}_k \in \mathbb{R}^{d_\text{model}}$$

This costs $24 \times 4 = 96$ learned parameters (vs. 111), saving **15 parameters** while keeping the rest of the architecture identical.

## Model Details

| Property | Value |
|---|---|
| **Parameters** | 296 (unique, after weight tying) |
| **Architecture** | 1-layer decoder, $d_\text{model}=4$, 1 head, $d_\text{ff}=8$ |
| **Positional encoding** | Chebyshev polynomial basis ($K=24$, learned coefficients) |
| **Factorization** | Rank-3 low-rank (QKV, attention output, FFN) |
| **Weight tying** | `shareA_tieKV` (shared QKV down-proj, tied K=V), tied embed→head |
| **Normalization** | RMSNorm (pre-norm) |
| **Activation** | GELU |
| **Best validation accuracy** | 99.84% exact match (seed 13, step 150K) |
| **Training steps** | 162,000 (grokking) |

### Parameter Breakdown

| Component | Params |
|---|---|
| Token embedding ($14 \times 4$) | 56 |
| Chebyshev coefficients ($24 \times 4$) | 96 |
| QKV shared A ($4 \times 3$) | 12 |
| QKV B_q ($3 \times 4$) | 12 |
| QKV B_kv ($3 \times 4$) | 12 |
| Attn output ($4 \times 3 + 3 \times 4$) | 24 |
| FFN fc1 ($4 \times 3 + 3 \times 8$) | 36 |
| FFN fc2 ($8 \times 3 + 3 \times 4$) | 36 |
| RMSNorm ×3 ($4 \times 3$) | 12 |
| LM head (tied with token embedding) | 0 |
| **Total** | **296** |

## Training

The model uses a 3-phase **curriculum learning** strategy:

1. **Phase 1** (steps 0–2K): 1–3 digit operands
2. **Phase 2** (steps 2K–7K): 1–6 digit operands
3. **Phase 3** (steps 7K–27K+): full 1–10 digit operands

Training uses AdamW ($\text{lr}=0.02$, $\text{wd}=0.01$), cosine LR schedule with linear warmup (1,350 steps), gradient clipping (1.0), and batch size 512. The model **grokks** — validation accuracy jumps sharply after extended training (~150K steps).

No shift augmentation was used for the best checkpoint.

## Sweep Results

We ran 50 seeds (0–49) with identical hyperparameters. **15 seeds grokked** (reached ≥83% val accuracy), and **6 seeds achieved ≥99%** (qualifying for the leaderboard):

| Seed | Val Exact | Best Step | Time (min) |
|---:|---:|---:|---:|
| 13 | **99.84%** | 150,000 | 86 |
| 28 | 99.62% | 152,000 | 85 |
| 22 | 99.58% | 160,000 | 88 |
| 5 | 99.56% | 152,000 | 87 |
| 34 | 99.52% | 154,000 | 75 |
| 40 | 99.28% | 162,000 | 81 |

The grokking rate (15/50 = 30%) and qualifying rate (6/50 = 12%) are consistent with the sensitivity of small transformers to random initialization.

## Reproduction

### Setup

```bash
# Clone and install (requires Python 3.12+)
git clone <this-repo>
cd AdderBoard296
pip install -e ".[cu124]"   # or .[cpu] for CPU-only
```

### Verify the best checkpoint

```bash
python verify.py submission.py
```

### Train a single run

```bash
python -m src.train --seed 13 --cheb-K 24 --no-shift-aug --train-steps 162000 --device cuda
```

### Run the full 50-seed sweep

```bash
python -m src.parallel_sweep --seeds 0-49 --cheb-K 24 --no-shift-aug --train-steps 162000
```

### View sweep results

```bash
python show_results.py
```

## Repository Structure

```
├── submission.py          # AdderBoard submission (build_model + add)
├── verify.py              # Official verification script (10K test pairs)
├── show_results.py        # Print sweep result summary table
├── best_checkpoint/
│   ├── best.pt            # Best model checkpoint (seed 13)
│   └── summary.json       # Training metadata
├── src/
│   ├── model.py           # Model architecture (Chebyshev PE + low-rank transformer)
│   ├── data.py            # Tokenization and data pipeline
│   ├── train.py           # Training loop with curriculum learning
│   ├── eval.py            # Evaluation utilities
│   └── parallel_sweep.py  # Multi-seed sweep runner
└── results/
    ├── data/              # Holdout splits for each seed
    └── sweep_cheb_d4ff8r3K24/  # Sweep results and per-seed logs
```

## Acknowledgements

This work builds directly on the **rezabyt 311p model** — the architecture, low-rank factorization scheme, `shareA_tieKV` weight tying, and training recipe are all from that work. Our only change is swapping the learned positional embedding for a Chebyshev polynomial basis.

Thanks to [Dimitris Papailiopoulos](https://github.com/anadim) for creating and maintaining the [AdderBoard](https://github.com/anadim/AdderBoard) leaderboard.

## License

MIT