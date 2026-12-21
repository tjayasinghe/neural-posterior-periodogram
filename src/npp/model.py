"""Stage 3: NeuralFold encoder + relational candidate transformer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pipeline import N_CAND, N_FOLD_CH, N_GLOBAL, N_PAIR
from .sim import CLASSES


class CircBlock(nn.Module):
    """Residual block of circular (phase-periodic) convolutions."""

    def __init__(self, c_in, c_out, k=5):
        super().__init__()
        self.pad = k // 2
        self.c1 = nn.Conv1d(c_in, c_out, k)
        self.n1 = nn.GroupNorm(4, c_out)
        self.c2 = nn.Conv1d(c_out, c_out, k)
        self.n2 = nn.GroupNorm(4, c_out)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def _circ(self, x):
        return torch.cat([x[..., -self.pad:], x, x[..., : self.pad]], dim=-1)

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(self._circ(x))))
        h = self.n2(self.c2(self._circ(h)))
        return F.gelu(h + self.skip(x))


class NeuralFold(nn.Module):
    """Encoder of a multi-band fold (15 channels x 64 phase bins): a circular CNN pyramid
    (64 -> 32 -> 16 -> 8 bins) with global mean+max pooling, so phase shifts barely matter."""

    def __init__(self, d_out=128):
        super().__init__()
        self.stem = nn.Conv1d(N_FOLD_CH, 32, 1)
        self.b1 = CircBlock(32, 48)
        self.b2 = CircBlock(48, 64)
        self.b3 = CircBlock(64, 96)
        self.b4 = CircBlock(96, 128, k=3)
        self.proj = nn.Linear(256, d_out)

    def forward(self, x):  # (N, 15, 64)
        h = self.b1(F.gelu(self.stem(x)))
        h = self.b2(F.avg_pool1d(h, 2))
        h = self.b3(F.avg_pool1d(h, 2))
        h = self.b4(F.avg_pool1d(h, 2))
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=-1)
        return self.proj(h)


class PairBiasLayer(nn.Module):
    """Pre-LN transformer layer whose attention logits carry an additive pair bias."""

    def __init__(self, d, heads, ff=4):
        super().__init__()
        self.h = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))

    def forward(self, x, bias):  # x (B,S,d), bias (B,h,S,S) incl. -inf key mask
        B, S, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, S, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.out(a.transpose(1, 2).reshape(B, S, d))
        return x + self.ff(self.ln2(x))


class NPP(nn.Module):
    """Neural Posterior Periodogram head: candidates -> posterior over {candidates, NONE}."""

    def __init__(self, d=192, heads=6, layers=4, d_fold=128, pair_bias=True):
        super().__init__()
        self.layers_n, self.heads = layers, heads
        self.use_pair = pair_bias
        self.fold = NeuralFold(d_fold)
        self.cand_mlp = nn.Sequential(nn.Linear(N_CAND, 128), nn.GELU(), nn.Linear(128, 128))
        self.tok = nn.Sequential(nn.Linear(d_fold + 128, d), nn.GELU(), nn.Linear(d, d))
        self.glob_mlp = nn.Sequential(nn.Linear(N_GLOBAL, 128), nn.GELU(), nn.Linear(128, d))
        self.none_emb = nn.Parameter(torch.zeros(d))
        self.none_proj = nn.Linear(d, d)
        self.type_emb = nn.Parameter(torch.randn(3, d) * 0.02)  # cand / global / none
        self.pair_mlp = nn.Sequential(nn.Linear(N_PAIR, 64), nn.GELU(), nn.Linear(64, layers * heads))
        self.special_bias = nn.Parameter(torch.zeros(layers, heads, 4))
        self.blocks = nn.ModuleList([PairBiasLayer(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.cand_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.none_head = nn.Linear(d, 1)
        self.per_head = nn.Linear(d, 1)
        self.delta_head = nn.Linear(d, 2)
        self.cls_head = nn.Linear(d, len(CLASSES))

    def forward(self, batch):
        fold, cand, pair, glob, mask = (batch[k] for k in ("fold", "cand", "pair", "glob", "mask"))
        B, K = mask.shape
        fe = self.fold(fold.reshape(B * K, *fold.shape[2:])).reshape(B, K, -1)
        tok = self.tok(torch.cat([fe, self.cand_mlp(cand)], -1)) + self.type_emb[0]
        g = self.glob_mlp(glob)
        gtok = (g + self.type_emb[1])[:, None]
        ntok = (self.none_emb + self.none_proj(g) + self.type_emb[2])[:, None]
        x = torch.cat([gtok, ntok, tok], dim=1)  # (B, K+2, d)
        S = K + 2
        if self.use_pair:
            pb = self.pair_mlp(pair).reshape(B, K, K, self.layers_n, self.heads).permute(3, 0, 4, 1, 2)
        else:  # no harmonic/alias/window relation bias (the default since the ablation)
            pb = torch.zeros(self.layers_n, B, self.heads, K, K, device=mask.device, dtype=tok.dtype)
        keymask = torch.cat([torch.ones(B, 2, dtype=torch.bool, device=mask.device), mask], 1)
        neg = torch.zeros(B, 1, 1, S, device=mask.device, dtype=pb.dtype)
        neg = neg.masked_fill(~keymask[:, None, None, :], float("-inf"))
        for li, blk in enumerate(self.blocks):
            bias = torch.zeros(B, self.heads, S, S, device=mask.device, dtype=pb.dtype)
            bias[:, :, 2:, 2:] = pb[li]
            sb = self.special_bias[li]  # (h, 4)
            bias[:, :, 2:, 0] = sb[None, :, 0, None]
            bias[:, :, 2:, 1] = sb[None, :, 1, None]
            bias[:, :, 0, 2:] = sb[None, :, 2, None]
            bias[:, :, 1, 2:] = sb[None, :, 3, None]
            x = blk(x, bias + neg)
        x = self.ln(x)
        gt, nt, ct = x[:, 0], x[:, 1], x[:, 2:]
        cand_logit = self.cand_head(ct).squeeze(-1).float().masked_fill(~mask, float("-inf"))
        logits = torch.cat([cand_logit, self.none_head(nt).float()], dim=1)  # (B, K+1)
        d = self.delta_head(ct).float()
        return {
            "logits": logits,
            "periodic": self.per_head(gt).squeeze(-1).float(),
            "delta_mu": 0.6 * torch.tanh(d[..., 0]),
            "delta_logsig": d[..., 1].clamp(-7, 1),
            "cls": self.cls_head(gt).float(),
        }


def npp_loss(out, batch, w_cls=0.3, w_delta=0.3):
    target = batch["target"]
    B, K1 = out["logits"].shape
    l_sel = F.cross_entropy(out["logits"], target)
    l_per = F.binary_cross_entropy_with_logits(out["periodic"], batch["periodic"])
    l_cls = F.cross_entropy(out["cls"], batch["cls"])
    hit = target < K1 - 1
    if hit.any():
        idx = target[hit]
        mu = out["delta_mu"][hit].gather(1, idx[:, None]).squeeze(1)
        ls = out["delta_logsig"][hit].gather(1, idx[:, None]).squeeze(1)
        l_d = (0.5 * ((batch["delta"][hit] - mu) / ls.exp()) ** 2 + ls).mean()
    else:
        l_d = torch.zeros((), device=target.device)
    loss = l_sel + l_per + w_cls * l_cls + w_delta * l_d
    return loss, {"sel": l_sel.item(), "per": l_per.item(), "cls": l_cls.item(), "delta": l_d.item()}
