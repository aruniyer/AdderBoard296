"""
Training with optional shift augmentation for Chebyshev-basis addition transformer.

Usage:
  python -m src.train --seed 34 --train-steps 162000 --device cuda
  python -m src.train --seed 34 --cheb-K 24 --no-shift-aug --device cuda
"""

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
import torch.nn as nn

from .data import INPUT_LEN, VOCAB_SIZE, build_holdout_splits, encode_batch, pair_hash
from .eval import evaluate_exact_match
from .model import ModelConfig, TinyDecoderLM, count_parameters


@dataclass
class TrainConfig:
    """
    Configuration for training a single run.
    """

    seed: int = 34
    train_steps: int = 162000
    batch_size: int = 512
    lr: float = 0.02
    weight_decay: float = 0.01
    warmup_steps: int = 1350
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 1000
    val_size: int = 5000
    test_size: int = 10000
    eval_batch_size: int = 512
    shift_aug: bool = True
    run_name: str = "rezabyt_cheb"
    run_dir: str = ""
    split_dir: str = "results/data"
    device: str = "cuda"


# Curriculum phases: (min_digits, max_digits, duration_steps)
CURRICULUM_PHASES = [
    (1, 3, 2000),  # Phase 1: easy
    (1, 6, 5000),  # Phase 2: medium
    (1, 10, 20000),  # Phase 3: full range
]
TOTAL_CURRICULUM_STEPS = sum(s for _, _, s in CURRICULUM_PHASES)  # 27000


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class CurriculumBatchSampler:
    """
    Samples training batches with curriculum learning, holdout avoidance,
    and shift augmentation.
    """

    def __init__(
        self,
        batch_size: int,
        seed: int,
        reserved_hashes: Set[int],
        curriculum_phases: List[Tuple[int, int, int]],
        shift_aug: bool = True,
    ):
        self.batch_size = batch_size
        self.g = torch.Generator().manual_seed(seed)
        self.reserved_hashes = reserved_hashes
        self.phases = curriculum_phases
        self.shift_aug = shift_aug
        self.boundaries = []
        cum = 0
        for _, _, steps in self.phases:
            cum += steps
            self.boundaries.append(cum)

    def _phase_for_step(self, step: int) -> Tuple[int, int]:
        for i, boundary in enumerate(self.boundaries):
            if step < boundary:
                return self.phases[i][0], self.phases[i][1]
        return self.phases[-1][0], self.phases[-1][1]

    def sample_batch(self, step: int) -> Tuple[torch.Tensor, torch.Tensor]:
        min_dig, max_dig = self._phase_for_step(step)

        a = torch.zeros(self.batch_size, dtype=torch.int64)
        b = torch.zeros(self.batch_size, dtype=torch.int64)

        for i in range(self.batch_size):
            n_dig = int(torch.randint(min_dig, max_dig + 1, (1,), generator=self.g).item())
            max_val = 10**n_dig
            ai = int(torch.randint(0, max_val, (1,), generator=self.g, dtype=torch.int64).item())
            bi = int(torch.randint(0, max_val, (1,), generator=self.g, dtype=torch.int64).item())
            while pair_hash(ai, bi) in self.reserved_hashes:
                ai = int(
                    torch.randint(0, max_val, (1,), generator=self.g, dtype=torch.int64).item()
                )
                bi = int(
                    torch.randint(0, max_val, (1,), generator=self.g, dtype=torch.int64).item()
                )

            # --- Shift augmentation ---
            if self.shift_aug:
                max_shift = 10 - n_dig
                if max_shift > 0:
                    s = int(torch.randint(0, max_shift + 1, (1,), generator=self.g).item())
                    if s > 0:
                        factor = 10**s
                        ai *= factor
                        bi *= factor

            a[i] = ai
            b[i] = bi

        return encode_batch(a, b)


def cosine_lr(
    step: int, max_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float
) -> float:
    """
    Cosine learning rate schedule with linear warmup and constant min LR after max_steps.
    """
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return base_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = base_lr * min_lr_ratio
    return min_lr + (base_lr - min_lr) * cosine


def save_csv_header(path: Path, header: List[str]) -> None:
    """
    Save CSV header to the given path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f).writerow(header)


def append_csv(path: Path, row: List) -> None:
    """
    Append a row to the CSV file at the given path.
    """
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


def train(model_cfg: ModelConfig, train_cfg: TrainConfig) -> Dict:
    """
    Train a single run with the given model and training configurations.
    """
    device = torch.device(train_cfg.device)
    run_dir = Path(train_cfg.run_dir)
    split_dir = Path(train_cfg.split_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.csv"
    set_seed(train_cfg.seed)

    # Holdout splits
    split_path = (
        split_dir / f"holdout_v{train_cfg.val_size}_t{train_cfg.test_size}_seed{train_cfg.seed}.pt"
    )
    splits = build_holdout_splits(
        train_cfg.val_size, train_cfg.test_size, train_cfg.seed, split_path
    )

    reserved_hashes: Set[int] = set()
    for ai, bi in zip(splits["val_a"].tolist(), splits["val_b"].tolist()):
        reserved_hashes.add(pair_hash(int(ai), int(bi)))
    for ai, bi in zip(splits["test_a"].tolist(), splits["test_b"].tolist()):
        reserved_hashes.add(pair_hash(int(ai), int(bi)))

    val_a, val_b = splits["val_a"], splits["val_b"]

    # Model
    model = TinyDecoderLM(model_cfg).to(device)
    params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )

    sampler = CurriculumBatchSampler(
        train_cfg.batch_size,
        train_cfg.seed + 1337,
        reserved_hashes,
        CURRICULUM_PHASES,
        shift_aug=train_cfg.shift_aug,
    )

    save_csv_header(
        metrics_path, ["step", "train_loss", "val_exact", "val_token_acc", "lr", "elapsed_sec"]
    )

    best_val = -1.0
    best_step = -1
    t0 = time.time()

    print(f"Run: {train_cfg.run_name}")
    print(f"Params: {params}")
    print(f"Model config: {model_cfg}")
    print(f"Device: {device}")
    print(f"Curriculum: {CURRICULUM_PHASES}")
    print(f"Train steps: {train_cfg.train_steps}, lr: {train_cfg.lr}")
    print(f"Shift augmentation: {'ENABLED' if train_cfg.shift_aug else 'DISABLED'}")
    print(
        f"Position encoding: Chebyshev K={model_cfg.cheb_K} ({model_cfg.cheb_K * model_cfg.d_model} params)"
    )

    for step in range(train_cfg.train_steps):
        model.train()
        x, y = sampler.sample_batch(step)
        x, y = x.to(device), y.to(device)

        lr_now = cosine_lr(
            step,
            train_cfg.train_steps,
            train_cfg.lr,
            train_cfg.warmup_steps,
            train_cfg.min_lr_ratio,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        if train_cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

        if (step % train_cfg.eval_interval == 0) or (step == train_cfg.train_steps - 1):
            val_exact, val_tok = evaluate_exact_match(
                model, val_a, val_b, train_cfg.eval_batch_size, device
            )
            elapsed = time.time() - t0
            train_loss = float(loss.item())
            append_csv(metrics_path, [step, train_loss, val_exact, val_tok, lr_now, elapsed])
            print(
                f"step={step:6d} loss={train_loss:.4f} val_exact={val_exact:.4f} "
                f"val_tok={val_tok:.5f} lr={lr_now:.2e} t={elapsed:.1f}s"
            )

            if val_exact > best_val:
                best_val = val_exact
                best_step = step
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_config": asdict(model_cfg),
                        "step": step,
                        "val_exact": val_exact,
                        "params": params,
                    },
                    str(ckpt_dir / "best.pt"),
                )

    # Save last checkpoint
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": asdict(model_cfg),
            "step": train_cfg.train_steps - 1,
            "val_exact": best_val,
            "params": params,
        },
        str(ckpt_dir / "last.pt"),
    )

    summary = {
        "run_name": train_cfg.run_name,
        "params": params,
        "best_val_exact": best_val,
        "best_step": best_step,
        "train_steps": train_cfg.train_steps,
        "elapsed_sec": time.time() - t0,
        "model_config": asdict(model_cfg),
    }
    summary_path = run_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(
        description="Train Chebyshev-basis addition transformer with shift augmentation"
    )

    p.add_argument("--run-name", type=str, default="rezabyt_cheb")
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--split-dir", type=Path, default=Path("results/data"))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=34)

    p.add_argument("--n-layer", type=int, default=1)
    p.add_argument("--d-model", type=int, default=4)
    p.add_argument("--n-head", type=int, default=1)
    p.add_argument("--d-ff", type=int, default=8)
    p.add_argument("--qkv-rank", type=int, default=3)
    p.add_argument("--attn-out-rank", type=int, default=3)
    p.add_argument("--ffn-rank", type=int, default=3)
    p.add_argument("--cheb-K", type=int, default=3, help="Number of Chebyshev basis functions")
    p.add_argument("--tie-qkv", type=str, default="shareA_tieKV")

    p.add_argument("--train-steps", type=int, default=162000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=1350)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-interval", type=int, default=1000)
    p.add_argument("--no-shift-aug", action="store_true", help="Disable shift augmentation")

    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--test-size", type=int, default=10000)
    p.add_argument("--eval-batch-size", type=int, default=512)

    args = p.parse_args()

    if args.run_dir is None:
        args.run_dir = Path(f"results/runs/{args.run_name}_seed{args.seed}")

    model_cfg = ModelConfig(
        n_layer=args.n_layer,
        d_model=args.d_model,
        n_head=args.n_head,
        d_ff=args.d_ff,
        max_seq_len=INPUT_LEN,
        vocab_size=VOCAB_SIZE,
        qkv_rank=args.qkv_rank,
        attn_out_rank=args.attn_out_rank,
        ffn_rank=args.ffn_rank,
        use_rmsnorm=True,
        tie_qkv=args.tie_qkv,
        cheb_K=args.cheb_K,
    )

    train_cfg = TrainConfig(
        seed=args.seed,
        train_steps=args.train_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        grad_clip=args.grad_clip,
        eval_interval=args.eval_interval,
        val_size=args.val_size,
        test_size=args.test_size,
        eval_batch_size=args.eval_batch_size,
        shift_aug=not args.no_shift_aug,
        run_name=args.run_name,
        run_dir=str(args.run_dir),
        split_dir=str(args.split_dir),
        device=args.device,
    )

    summary = train(model_cfg, train_cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
