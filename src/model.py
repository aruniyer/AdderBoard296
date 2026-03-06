"""
Low-rank transformer with Chebyshev basis positional embedding.

Based on rezabyt 311p model but replaces the learned low-rank positional
embedding (111 params at rank=3) with a fixed Chebyshev polynomial basis +
learned coefficients.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    """
    Configuration for the Chebyshev-basis transformer model.
    """

    n_layer: int = 1
    d_model: int = 4
    n_head: int = 1
    d_ff: int = 8
    dropout: float = 0.0
    max_seq_len: int = 33  # 22 prompt + 11 target digits
    vocab_size: int = 14  # 0-9, +, =, <PAD>, <EOS>
    # Low-rank ranks (0 = full rank)
    pos_rank: int = 0  # Unused with Chebyshev, kept for compat
    qkv_rank: int = 3
    attn_out_rank: int = 3
    ffn_rank: int = 3
    use_rmsnorm: bool = True
    tie_qkv: str = "shareA_tieKV"
    cheb_K: int = 3  # Number of Chebyshev basis functions


# ---------------------------------------------------------------------------
# Chebyshev basis positional embedding
# ---------------------------------------------------------------------------
def _chebyshev_basis(T: int, K: int) -> torch.Tensor:
    """
    Compute Chebyshev polynomial basis of the first kind.

    Returns: (T, K) tensor where entry [t, k] = T_k(x_t)
    with x_t = 2*t/(T-1) - 1 mapping positions to [-1, 1].
    """
    # Normalized positions on [-1, 1]
    if T == 1:
        x = torch.zeros(1)
    else:
        x = torch.linspace(-1.0, 1.0, T)  # (T,)

    # Build Chebyshev polynomials via recurrence:
    # T_0(x) = 1, T_1(x) = x, T_{k+1}(x) = 2x*T_k(x) - T_{k-1}(x)
    basis = torch.zeros(T, K)
    if K >= 1:
        basis[:, 0] = 1.0  # T_0
    if K >= 2:
        basis[:, 1] = x  # T_1
    for k in range(2, K):
        basis[:, k] = 2.0 * x * basis[:, k - 1] - basis[:, k - 2]

    return basis


class ChebyshevPositionalEmbedding(nn.Module):
    """
    Positional embedding via fixed Chebyshev basis + learned coefficients.

    PE[t] = basis[t, :] @ coefficients
    where basis is (max_seq_len, K) fixed, coefficients is (K, d_model) learned.
    Total params: K * d_model.
    """

    def __init__(self, max_seq_len: int, d_model: int, K: int):
        super().__init__()
        self.K = K
        self.d_model = d_model

        # Fixed basis matrix (not a parameter)
        basis = _chebyshev_basis(max_seq_len, K)
        self.register_buffer("basis", basis)  # (max_seq_len, K)

        # Learned coefficients
        self.coefficients = nn.Parameter(torch.empty(K, d_model))
        nn.init.normal_(self.coefficients, std=0.02)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        """
        pos: (1, seq_len) or (batch, seq_len) integer positions.

        Returns: (1, seq_len, d_model) or (batch, seq_len, d_model).
        """
        # Gather basis vectors for requested positions
        # basis: (max_seq_len, K), pos: (...), output: (..., K)
        basis_at_pos = self.basis[pos]  # (..., K)
        return basis_at_pos @ self.coefficients  # (..., d_model)


# ---------------------------------------------------------------------------
# Low-rank building blocks (same as rezabyt)
# ---------------------------------------------------------------------------
class LowRankLinear(nn.Module):
    """
    y = x @ A @ B  (no bias). Params: in_f*r + r*out_f.
    """

    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.A = nn.Parameter(torch.empty(in_features, rank))
        self.B = nn.Parameter(torch.empty(rank, out_features))
        nn.init.normal_(self.A, std=math.sqrt(2.0 / (in_features + rank)))
        nn.init.normal_(self.B, std=math.sqrt(2.0 / (rank + out_features)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Computes low-rank linear transformation of x.
        """
        return x @ self.A @ self.B


class RMSNorm(nn.Module):
    """
    Root Mean Square normalization (weight only, no bias).
    """

    def __init__(self, d_model: int, eps: float = 1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies RMS normalization to x.
        """
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


# ---------------------------------------------------------------------------
# Attention (shareA_tieKV only — the mode we use)
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """
    Causal self-attention with optional low-rank factorization and weight tying.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        max_seq_len: int,
        qkv_rank: int = 0,
        attn_out_rank: int = 0,
        tie_qkv: str = "shareA_tieKV",
    ):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.tie_qkv = tie_qkv

        if tie_qkv == "shareA_tieKV":
            assert qkv_rank > 0
            self.qkv_A = nn.Parameter(torch.empty(d_model, qkv_rank))
            self.qkv_Bq = nn.Parameter(torch.empty(qkv_rank, d_model))
            self.qkv_Bkv = nn.Parameter(torch.empty(qkv_rank, d_model))
            std_a = math.sqrt(2.0 / (d_model + qkv_rank))
            std_b = math.sqrt(2.0 / (qkv_rank + d_model))
            nn.init.normal_(self.qkv_A, std=std_a)
            nn.init.normal_(self.qkv_Bq, std=std_b)
            nn.init.normal_(self.qkv_Bkv, std=std_b)
        else:
            raise NotImplementedError(f"tie_qkv={tie_qkv} not implemented in cheb variant")

        if attn_out_rank > 0:
            self.proj = LowRankLinear(d_model, d_model, attn_out_rank)
        else:
            self.proj = nn.Linear(d_model, d_model, bias=False)

        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, d = x.shape

        h = x @ self.qkv_A
        q = h @ self.qkv_Bq
        k = v = h @ self.qkv_Bkv

        q = q.view(bsz, seqlen, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(~self.mask[:seqlen, :seqlen], float("-inf"))
        att = F.softmax(att, dim=-1)

        y = (att @ v).transpose(1, 2).contiguous().view(bsz, seqlen, d)
        return self.proj(y)


# ---------------------------------------------------------------------------
# Feed-forward
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """
    Simple feed-forward network with optional low-rank factorization.
    """

    def __init__(self, d_model: int, d_ff: int, ffn_rank: int = 0):
        super().__init__()
        if ffn_rank > 0:
            self.fc1 = LowRankLinear(d_model, d_ff, ffn_rank)
            self.fc2 = LowRankLinear(d_ff, d_model, ffn_rank)
        else:
            self.fc1 = nn.Linear(d_model, d_ff, bias=False)
            self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


# ---------------------------------------------------------------------------
# Transformer block (pre-norm)
# ---------------------------------------------------------------------------
class Block(nn.Module):
    """
    Single transformer block with attention and feed-forward layers.
    """

    def __init__(self, cfg: "ModelConfig"):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(
            cfg.d_model,
            cfg.n_head,
            cfg.max_seq_len,
            qkv_rank=cfg.qkv_rank,
            attn_out_rank=cfg.attn_out_rank,
            tie_qkv=cfg.tie_qkv,
        )
        self.ln2 = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg.d_model, cfg.d_ff, ffn_rank=cfg.ffn_rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class TinyDecoderLM(nn.Module):
    """
    Tiny decoder-only transformer language model with Chebyshev basis positional embedding.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # Token embedding (always full rank; only 14 * d_model params)
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        # Chebyshev basis positional embedding
        self.pos_emb = ChebyshevPositionalEmbedding(cfg.max_seq_len, cfg.d_model, cfg.cheb_K)

        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.d_model)

        # Weight-tied output head
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seqlen = idx.shape
        pos = torch.arange(seqlen, device=idx.device).unsqueeze(0)
        x = self.token_emb(idx) + self.pos_emb(pos)

        for blk in self.blocks:
            x = blk(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        out = prompt
        for _ in range(max_new_tokens):
            idx = out[:, -self.cfg.max_seq_len :]
            logits, _ = self.forward(idx)
            next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            out = torch.cat([out, next_tok], dim=1)
        return out


def count_parameters(model: nn.Module) -> int:
    """
    Count unique parameters (respects weight tying).
    """
    seen = set()
    total = 0
    for p in model.parameters():
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            total += p.numel()
    return total
