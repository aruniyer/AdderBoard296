"""
Parallel seed sweep (Chebyshev PE, optional shift augmentation).

Usage:
  python -m src.parallel_sweep --seeds 0 50 --workers 8 --device cuda
  python -m src.parallel_sweep --cheb-K 24 --seeds 0 50 --workers 8
  python -m src.parallel_sweep --cheb-K 24 --no-shift-aug --seeds 0 50
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def run_single_seed(
    seed: int,
    train_steps: int,
    batch_size: int,
    lr: float,
    eval_interval: int,
    device: str,
    results_dir: str,
    d_model: int = 4,
    d_ff: int = 8,
    rank: int = 3,
    cheb_K: int = 3,
    shift_aug: bool = True,
) -> dict:
    """
    Train a single seed in this process and return results.
    """
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data import INPUT_LEN, VOCAB_SIZE
    from src.model import ModelConfig, count_parameters
    from src.train import TrainConfig, train

    model_cfg = ModelConfig(
        n_layer=1,
        d_model=d_model,
        n_head=1,
        d_ff=d_ff,
        max_seq_len=INPUT_LEN,
        vocab_size=VOCAB_SIZE,
        pos_rank=0,
        qkv_rank=rank,
        attn_out_rank=rank,
        ffn_rank=rank,
        use_rmsnorm=True,
        tie_qkv="shareA_tieKV",
        cheb_K=cheb_K,
    )

    run_dir = Path(results_dir) / f"seed_{seed}"

    train_cfg = TrainConfig(
        seed=seed,
        train_steps=train_steps,
        batch_size=batch_size,
        lr=lr,
        weight_decay=0.01,
        warmup_steps=1350,
        min_lr_ratio=0.1,
        grad_clip=1.0,
        eval_interval=eval_interval,
        val_size=5000,
        test_size=10000,
        eval_batch_size=512,
        shift_aug=shift_aug,
        run_name=f"cheb_seed_{seed}",
        run_dir=str(run_dir),
        split_dir="results/data",
        device=device,
    )

    t0 = time.time()
    summary = train(model_cfg, train_cfg)
    elapsed = time.time() - t0

    return {
        "seed": seed,
        "best_val_exact": summary["best_val_exact"],
        "best_step": summary["best_step"],
        "elapsed_sec": elapsed,
    }


def main():
    p = argparse.ArgumentParser(description="Parallel seed sweep (Chebyshev PE + shift aug)")
    p.add_argument(
        "--seeds",
        type=int,
        nargs=2,
        default=[0, 50],
        help="Seed range [start, end) (default: 0 50)",
    )
    p.add_argument(
        "--seed-list",
        type=int,
        nargs="*",
        default=None,
        help="Explicit list of seeds (overrides --seeds)",
    )
    p.add_argument("--workers", type=int, default=8, help="Number of parallel workers (default: 8)")
    p.add_argument("--train-steps", type=int, default=162000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--eval-interval", type=int, default=2000)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--d-model", type=int, default=4, help="Model dimension (default: 4)")
    p.add_argument("--d-ff", type=int, default=8, help="FFN dimension (default: 8)")
    p.add_argument("--rank", type=int, default=3, help="Low-rank factorization rank (default: 3)")
    p.add_argument(
        "--cheb-K", type=int, default=3, help="Number of Chebyshev basis functions (default: 3)"
    )
    p.add_argument("--no-shift-aug", action="store_true", help="Disable shift augmentation")
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument(
        "--threshold", type=float, default=0.5, help="val_exact threshold to consider 'grokked'"
    )
    args = p.parse_args()

    if args.results_dir is None:
        args.results_dir = Path(
            f"results/sweep_cheb_d{args.d_model}ff{args.d_ff}r{args.rank}K{args.cheb_K}"
        )

    if args.seed_list is not None:
        seeds = args.seed_list
    else:
        seeds = list(range(args.seeds[0], args.seeds[1]))

    args.results_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Parallel sweep (Chebyshev K={args.cheb_K}): {len(seeds)} seeds, "
        f"{args.workers} workers, {args.train_steps} steps each"
    )
    print(f"Seeds: {seeds}")
    print(f"Results dir: {args.results_dir}")

    results = []
    grokked = []
    t_start = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for seed in seeds:
            f = executor.submit(
                run_single_seed,
                seed=seed,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                lr=args.lr,
                eval_interval=args.eval_interval,
                device=args.device,
                results_dir=str(args.results_dir),
                d_model=args.d_model,
                d_ff=args.d_ff,
                rank=args.rank,
                cheb_K=args.cheb_K,
                shift_aug=not args.no_shift_aug,
            )
            futures[f] = seed

        for f in as_completed(futures):
            seed = futures[f]
            try:
                result = f.result()
                results.append(result)

                status = ""
                if result["best_val_exact"] > args.threshold:
                    grokked.append(seed)
                    status = " ** GROKKED! **"

                elapsed_total = time.time() - t_start
                print(
                    f"[{len(results):3d}/{len(seeds)}] seed={seed:3d}  "
                    f"best_val={result['best_val_exact']:.4f}  "
                    f"step={result['best_step']:6d}  "
                    f"time={result['elapsed_sec']:.0f}s  "
                    f"total={elapsed_total:.0f}s{status}"
                )

                with open(args.results_dir / "sweep_results.json", "w") as fout:
                    json.dump(
                        {
                            "completed": len(results),
                            "total": len(seeds),
                            "results": sorted(results, key=lambda x: -x["best_val_exact"]),
                            "grokked_seeds": sorted(grokked),
                        },
                        fout,
                        indent=2,
                    )

            except Exception as e:
                print(f"[ERROR] seed={seed}: {e}")

    total_time = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"Sweep complete: {len(seeds)} seeds in {total_time:.0f}s ({total_time/60:.1f}m)")
    print(f"Grokked: {len(grokked)}/{len(seeds)} = {len(grokked)/max(len(seeds),1)*100:.1f}%")
    if grokked:
        print(f"Grokked seeds: {sorted(grokked)}")
    print(f"\nAll results (sorted by best_val_exact):")
    for r in sorted(results, key=lambda x: -x["best_val_exact"]):
        marker = " <-- GROK" if r["best_val_exact"] > args.threshold else ""
        print(
            f"  seed={r['seed']:3d}  best_val={r['best_val_exact']:.4f}  "
            f"step={r['best_step']:6d}  time={r['elapsed_sec']:.0f}s{marker}"
        )


if __name__ == "__main__":
    main()
