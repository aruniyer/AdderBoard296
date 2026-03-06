"""
AdderBoard submission for rezabyt+cheb K=24 (seed 13, 99.84% val_exact).

Wraps the TinyDecoderLM (296 params) with Chebyshev positional encoding.
Model was trained without shift augmentation.
"""

import sys
from pathlib import Path

import torch

# Ensure src/ is importable
_src = str(Path(__file__).resolve().parent / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from data import SUM_DIGITS, TARGET_LEN, postprocess, preprocess
from model import ModelConfig, TinyDecoderLM, count_parameters

CKPT = Path(__file__).resolve().parent / "best_checkpoint" / "best.pt"


def build_model():
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    mcfg = ModelConfig(**blob["model_config"])
    model = TinyDecoderLM(mcfg)
    model.load_state_dict(blob["model_state"])
    model.eval()

    metadata = {
        "name": "aruniyer-cheb-K24-seed13",
        "author": "Arun Iyer",
        "params": count_parameters(model),
        "architecture": "1L decoder, d=4, 1h, ff=8, rank-3 low-rank, shareA_tieKV, RMSNorm, Chebyshev K=24 PE",
        "tricks": [
            "Rank-3 factorization",
            "shareA_tieKV",
            "RMSNorm",
            "Tied embed→head",
            "Chebyshev polynomial positional encoding (K=24)",
            "Curriculum (3-phase)",
            "No shift augmentation",
            "Grokking (162K steps)",
        ],
    }
    return model, metadata


def add(model, a: int, b: int) -> int:
    device = next(model.parameters()).device
    prompt_ids = preprocess(a, b)
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    gen = model.generate(prompt_t, max_new_tokens=TARGET_LEN)
    pred_tokens = gen[0, len(prompt_ids) :].tolist()
    return postprocess(pred_tokens)


if __name__ == "__main__":
    model, meta = build_model()
    print(f"Model: {meta['name']}, Params: {meta['params']}")
    for a, b in [(0, 0), (1, 1), (42, 58), (9999999999, 9999999999)]:
        r = add(model, a, b)
        ok = "OK" if r == a + b else "FAIL"
        print(f"  {a} + {b} = {r} (expected {a+b}) [{ok}]")
