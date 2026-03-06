"""
Evaluation for the Chebyshev-basis addition transformer.
"""

from typing import Dict, List, Tuple

import torch

from .data import POW10_11, SUM_DIGITS, TARGET_LEN, postprocess, preprocess_batch
from .model import ModelConfig, TinyDecoderLM


def load_model_from_ckpt(ckpt_path: str, device: str = "cpu") -> TinyDecoderLM:
    """
    Load a Chebyshev-basis model from checkpoint.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt["model_config"]
    cfg = ModelConfig(**cfg_dict)
    model = TinyDecoderLM(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def evaluate_exact_match(
    model: TinyDecoderLM,
    a: torch.Tensor,
    b: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Evaluate exact match and token-level accuracy of the model on the given data.
    Returns a tuple of (exact_match_accuracy, token_accuracy).
    Exact match is the percentage of samples where all predicted digits are correct.
    Token accuracy is the percentage of individual digits that are correct across all samples.
    """
    model.eval()
    n = int(a.numel())
    exact = 0
    token_correct = 0
    token_total = n * SUM_DIGITS

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        aa = a[start:end]
        bb = b[start:end]

        prompt_t = preprocess_batch(aa, bb).to(device)
        gen = model.generate(prompt_t, max_new_tokens=TARGET_LEN)
        pred_digits = gen[:, -TARGET_LEN:-1].to("cpu")  # 11 sum digits

        tgt_digits = ((aa + bb)[:, None] // POW10_11[None, :]) % 10
        tgt_digits = tgt_digits.to(torch.long)

        matches = pred_digits.eq(tgt_digits)
        token_correct += int(matches.sum().item())
        exact += int(matches.all(dim=1).sum().item())

    return exact / n, token_correct / token_total


@torch.no_grad()
def collect_failures(
    model: TinyDecoderLM,
    a: torch.Tensor,
    b: torch.Tensor,
    batch_size: int,
    device: torch.device,
    limit: int = 10,
) -> List[Dict]:
    """
    Collect a list of failures where the model's predictions do not match the ground truth.
    Returns a list of dictionaries containing the input numbers, the model's prediction,
    and the ground truth.
    """
    model.eval()
    fails: List[Dict] = []
    n = int(a.numel())

    for start in range(0, n, batch_size):
        if len(fails) >= limit:
            break
        end = min(start + batch_size, n)
        aa = a[start:end]
        bb = b[start:end]

        prompt_t = preprocess_batch(aa, bb).to(device)
        gen = model.generate(prompt_t, max_new_tokens=TARGET_LEN)
        pred_tail = gen[:, -TARGET_LEN:].to("cpu")
        pred_digits = pred_tail[:, :SUM_DIGITS]

        tgt_digits = ((aa + bb)[:, None] // POW10_11[None, :]) % 10
        tgt_digits = tgt_digits.to(torch.long)

        mismatch = ~pred_digits.eq(tgt_digits).all(dim=1)
        for bi in torch.nonzero(mismatch, as_tuple=False).flatten().tolist():
            ai_val = int(aa[bi].item())
            bi_val = int(bb[bi].item())
            pred_num = postprocess(pred_tail[bi].tolist())
            fails.append(
                {
                    "A": str(ai_val),
                    "B": str(bi_val),
                    "prediction": str(pred_num),
                    "ground_truth": str(ai_val + bi_val),
                }
            )
            if len(fails) >= limit:
                break

    return fails
