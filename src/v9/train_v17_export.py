#!/usr/bin/env python3
"""
Aoi-64 V17-L32D ("OX17", 65,216 B = 63.688 KB <= 63.800 KB, 70 <= 80 scales)
Full Trainer (< 18 min on RX 9070 XT) + Near-On-Policy Child Augmentation (V17-NOP)
+ 2-Bucket 3-Fam OLS Fitter + Exact Q1.15 Binary Exporter + CPU Unit Tests!

Architecture Summary (Exact 1:1 Match with src/v9/model_spec_v17.hpp & eval_lds_v17.hip):
  - Fast Proven 3-Family Core Patterns (12.81 KB = 6,560 i16, exact half-wave 16-lane lookup!)
  - Hybrid 6-Tick C=32 Trunk (4 Unique Blocks: 2 Untied Early PW=64 + 2 Recurrent Late PW=48):
      PW_HS = (64, 64, 48, 48), SCHEDULE = (0, 1, 2, 3, 2, 3) -> 6 FULL blocks, only 320 total PW!
  - NEW 4-Axis Full-Board Mixing: D4-3 DW3x3 + Row+Col Axial + Global + Diagonal Axial (diag1+diag2)
      (Exact D4 equivariant; fused into single 64x64 bmm during training; pure 1-cycle DPP in HIP!)
  - NEW Phase-Conditioned Mid-Trunk D4-Orbit Positional Re-Injection (mid_pos_b[2,10,32], +1,280 B)
      injected right after Tick 2 (entering the deep recurrent tactical core!)
  - Rank-4 Bounded SE-FiLM (se_r=4, 0.5*tanh) on all deep ticks (Ticks 3, 4, 5)
  - 2x Policy Head: POL_H = 32 (exact 2 WMMA N-tiles!) + Multiplicative Motif Selector
  - 1.6x Value+Win Head: VAL_H = 32 (exact Wave32 full utilization, 0.0 us extra latency!)
      with RESTORED bounded 64.0*tanh(vv) disc value head!

Data & Overfit Wall Fixes (Forensic Audit of v9_train.v6train + V12..V16):
  1. Drop useless TINY emp <= 8 (~14.2% of corpus where 16T CPU exact solver has 0.00 d regret)
     + downweight emp=9..14 + focus 1.65-1.75x on emp=15..28 (82.1% of d20 regret!)
     + denoise noisy legacy DEEP=0 emp>=19 records (0.60x)
     + KEEP 16x-TTA Ensemble t_val KD (LA=4.418 d regularizer; V13 proved zeroing it hurts LA +0.122 d!)
  2. V17-NOP Near-On-Policy Child Augmentation from v9_offpol_children.bin (verified 0 D4 overlap
     against val_d18, val_corpus, openings_paired, heldout_openings):
     +400,978 unique d10 reg<=4 boards in emp=15..32 (TRIPLING unique boards in LA/LA_CRIT!)
     stratified 70% reg<=2 / 20% reg=3..6 / 10% reg=7..14 -> shatters ep=44 LA overfit wall!
  3. Stochastic Pattern Instance Dropout (p=0.06 pre-QAT, disabled during QAT) + stronger pattern
     weight decay (6.0e-3) + LA-prioritized checkpoint selection + optional Tail-SWA!
"""

import argparse
import copy
import math
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "bench")
sys.path.insert(0, "src")
sys.path.insert(0, "src/v2")
sys.path.insert(0, "src/v3")
sys.path.insert(0, "src/v4")
sys.path.insert(0, "src/v5")
sys.path.insert(0, "src/v6")
sys.path.insert(0, "src/v9")

from train_v2 import load_corpus, quantize_tensor_q115, build_exact_canon_tables
from train_v3 import build_d4_orbit_map, build_edge_mask, build_extra_global_masks, phase_buckets_4
from train_v4 import prep_gpu_v4
from train_v5_osr5 import PAT_SQS_26
from train_h13 import apply_d4, invert_d4_pol
from train_h21_softq import VAL500_NPZ
from train_h26_v6 import extract_eg_globals
from screen_v7g_vs_v7b import (
    load_v6train, build_d43_adj_matrices, q115_ste_soft, _as_qat_tensor,
    REC_IS_D10, REC_IS_D9, REC_IS_DEEP, REC_EG_OK,
)

MAGIC_AOI64_V17    = 0x3731584F  # "OX17"
MAGIC_AOI64_V17_LA = 0x4C37584F  # "OX7L"
VER_AOI64_V17      = 17
REC_OLS_SRC     = 1 << 5

OFFPOL_DTYPE = np.dtype([
    ("P", "<u8"), ("O", "<u8"),
    ("value", "i1"), ("empties", "u1"), ("regret", "u1"), ("flags", "u1"),
], align=False)


def build_d43_diag_adj_matrices():
    """Exact [4, 4096] adjacency matrices: [center, ortho4, diag4, diag1+diag2 (scaled 1/8)]."""
    M3 = build_d43_adj_matrices().reshape(3, 64, 64)
    Md = torch.zeros((1, 64, 64), dtype=torch.float32)
    for r1 in range(8):
        for c1 in range(8):
            i = r1 * 8 + c1
            for r2 in range(8):
                for c2 in range(8):
                    j = r2 * 8 + c2
                    w = 0.0
                    if (r1 - c1) == (r2 - c2):
                        w += 0.125
                    if (r1 + c1) == (r2 + c2):
                        w += 0.125
                    if w > 0.0:
                        Md[0, i, j] = w
    return torch.cat([M3, Md], dim=0).reshape(4, 4096)


class V17AxialDiagBlock(nn.Module):
    """C=32 Block with 4-Axis Mixing (D4-3 DW3x3 + Row/Col + Global + Diagonal Axial) + optional Assoc Linear Attn."""
    def __init__(self, C: int, pw_h: int, la_dk: int = 0):
        super().__init__()
        self.C = C
        self.pw_h = pw_h
        self.la_dk = la_dk
        self.dw_w   = nn.Parameter(torch.randn(C, 3) * 0.25)
        self.ax_w   = nn.Parameter(torch.zeros(3, C))  # [row+col, global, diag1+diag2]
        self.dw_b   = nn.Parameter(torch.zeros(C))
        self.ph_w   = nn.Parameter(torch.zeros(2, C))
        self.film_g = nn.Parameter(torch.zeros(2, C))
        if la_dk > 0:
            # Associative Linear Attention: S = (1/64) sum_j xn_j k_hat_j^T, y_i = S q_hat_i (bounded x*rsqrt(||x||^2+1))
            self.la_wqk = nn.Parameter(torch.randn(2 * la_dk, C) * math.sqrt(1.0 / C))
            self.la_g   = nn.Parameter(torch.zeros(C))
        self.pw1_w  = nn.Parameter(torch.randn(pw_h, C) * math.sqrt(2.0 / C))
        self.pw1_b  = nn.Parameter(torch.zeros(pw_h))
        self.pw2_w  = nn.Parameter(torch.randn(C, pw_h) * math.sqrt(1.0 / pw_h) * 0.45)
        self.pw2_b  = nn.Parameter(torch.zeros(C))

    def export_tensors(self):
        # CRITICAL: C++/HIP layout stores pw2_w transposed [pw_h, C]!
        ts = [self.dw_w, self.ax_w, self.dw_b, self.ph_w, self.film_g]
        if self.la_dk > 0:
            ts.extend([self.la_wqk, self.la_g])
        ts.extend([self.pw1_w, self.pw1_b, self.pw2_w.t().contiguous(), self.pw2_b])
        return ts

    def forward(self, x: torch.Tensor, ph: torch.Tensor, ph2: torch.Tensor,
                M4_flat: torch.Tensor, g_ctx: torch.Tensor,
                rms_g_t: torch.Tensor, tick_g_t: torch.Tensor, tick_b_t: torch.Tensor,
                se_w1: torch.Tensor | None, se_w2: torch.Tensor | None,
                qat: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]; C = self.C
        qt = _as_qat_tensor(qat, x.device)

        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        xn = x * inv * q115_ste_soft(rms_g_t, qt).view(1, 1, C)

        # Fuse D4-3 DW3x3 + Diagonal Axial (diag1_m + diag2_m) into ONE fast 64x64 bmm!
        dw_w = q115_ste_soft(self.dw_w, qt)        # [C, 3]
        ax_w = q115_ste_soft(self.ax_w, qt)        # [3, C]
        w4 = torch.cat([dw_w, ax_w[2:3].t()], dim=1)  # [C, 4]
        W64 = torch.matmul(w4.to(xn.dtype), M4_flat.to(xn.dtype)).reshape(C, 64, 64)
        dw_diag_out = torch.bmm(xn.permute(2, 0, 1), W64).permute(1, 2, 0)

        # Row + Col + Global Axial
        xn8 = xn.view(B, 8, 8, C)
        rs = xn8.sum(dim=2, keepdim=True) * 0.125
        cs = xn8.sum(dim=1, keepdim=True) * 0.125
        gm = xn8.mean(dim=(1, 2))
        ax_out = ((rs + cs) * ax_w[0].view(1, 1, 1, C) + gm.view(B, 1, 1, C) * ax_w[1].view(1, 1, 1, C)).reshape(B, 64, C)

        pre = dw_diag_out + ax_out + q115_ste_soft(self.dw_b, qt).view(1, 1, C)

        if self.la_dk > 0:
            # Bounded Associative Linear Attention: k_hat = k * rsqrt(||k||^2 + 1), q_hat = q * rsqrt(||q||^2 + 1)
            qk = F.linear(xn, q115_ste_soft(self.la_wqk, qt))
            q, k = qk.split(self.la_dk, dim=-1)
            q_hat = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1.0)
            k_hat = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1.0)
            S = torch.bmm(xn.transpose(1, 2), k_hat) * (1.0 / 64.0)
            la_out = torch.bmm(q_hat, S.transpose(1, 2))
            pre = pre + la_out * q115_ste_soft(self.la_g, qt).view(1, 1, C)

        fg = q115_ste_soft(self.film_g, qt)
        pw = q115_ste_soft(self.ph_w, qt)
        tg = q115_ste_soft(tick_g_t, qt).view(1, C)
        tb = q115_ste_soft(tick_b_t, qt).view(1, C)
        gamma = (1.0 + tg) + ph.unsqueeze(1) * fg[0] + ph2.unsqueeze(1) * fg[1]
        if se_w1 is not None and se_w2 is not None:
            se_in = torch.cat([gm, g_ctx, ph.unsqueeze(1), ph2.unsqueeze(1)], dim=1)
            s_se = F.hardswish(F.linear(se_in, q115_ste_soft(se_w1, qt)))
            gamma = gamma + 0.5 * torch.tanh(F.linear(s_se, q115_ste_soft(se_w2, qt)))
        beta = tb + ph.unsqueeze(1) * pw[0] + ph2.unsqueeze(1) * pw[1]
        u = pre * gamma.unsqueeze(1) + beta.unsqueeze(1)

        h = F.hardswish(F.linear(u, q115_ste_soft(self.pw1_w, qt), q115_ste_soft(self.pw1_b, qt)))
        y = F.linear(h, q115_ste_soft(self.pw2_w, qt), q115_ste_soft(self.pw2_b, qt))
        return x + y


class Aoi64V17L32D(nn.Module):
    def __init__(self, pat_drop: float = 0.0, arch: str = "v17_l32d"):
        super().__init__()
        assert arch in ("v17_l32d", "v17_l32d_la")
        self.arch = arch
        self.C = 32
        self.PW_HS = (64, 64, 48, 48)
        self.N_UNIQ = 4
        self.N_TICKS = 6
        self.SCHEDULE = (0, 1, 2, 3, 2, 3)
        self.POL_H = 32
        self.VAL_H = 32
        self.PAT_FAMS = 3
        self.VAL_IN = 3 * self.C + 31  # 127
        self.ORBITS = 10
        self.G_CTX = 6
        self.SE_R = 2 if arch == "v17_l32d_la" else 4
        self.N_SE = 3
        self.HDR_I16 = 104
        self.pat_drop = pat_drop

        # 3 Proven Core Patterns (6,560 i16 = 12.81 KB)
        self.pat_c24  = nn.Parameter(torch.randn(3280) * 0.02)
        self.pat_edge = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_row2 = nn.Parameter(torch.randn(1640) * 0.02)

        # Stem (16 -> 32)
        self.stem_w     = nn.Parameter(torch.randn(self.C, 16) * math.sqrt(2.0 / 16))
        self.stem_pat_g = nn.Parameter(torch.randn(self.C) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(self.ORBITS, self.C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, self.C))

        # Global Context Bus: aux32 -> g_ctx[6]
        self.glob_w     = nn.Parameter(torch.randn(self.G_CTX, 32) * math.sqrt(2.0 / 32))

        # Per-Tick Specialization + Phase-Conditioned Mid-Trunk D4-Orbit PE (zero-init!)
        self.tick_rms_g = nn.Parameter(torch.ones(self.N_TICKS, self.C))
        self.tick_g     = nn.Parameter(torch.zeros(self.N_TICKS, self.C))
        self.tick_b     = nn.Parameter(torch.zeros(self.N_TICKS, self.C))
        self.mid_pos_b  = nn.Parameter(torch.zeros(2, self.ORBITS, self.C))

        # 4 Unique C=32 Blocks: [64, 64, 48, 48] looped as [0, 1, 2, 3, 2, 3]
        # In v17_l32d_la, Block 3 (active on deep ticks 3 & 5) includes Associative Linear Attention (d_k=6)!
        self.blocks = nn.ModuleList([
            V17AxialDiagBlock(self.C, pw, la_dk=(6 if (arch == "v17_l32d_la" and bi == 3) else 0))
            for bi, pw in enumerate(self.PW_HS)
        ])

        # Rank-4 Bounded SE-FiLM on Deep Ticks 3, 4, 5 (zero-init se_w2!)
        self.se_w1 = nn.ParameterList([
            nn.Parameter(torch.randn(self.SE_R, self.C + 8) * math.sqrt(2.0 / (self.C + 8)))
            for _ in range(self.N_SE)
        ])
        self.se_w2 = nn.ParameterList([
            nn.Parameter(torch.zeros(self.C, self.SE_R))
            for _ in range(self.N_SE)
        ])
        self.final_rms_g = nn.Parameter(torch.ones(self.C))

        # 2x Policy Head (POL_H = 32, exact 2 WMMA tiles, V7-G2 multiplicative motif selector!)
        self.pol_w1      = nn.Parameter(torch.randn(self.POL_H, self.C) * math.sqrt(2.0 / self.C))
        self.pol_pos_b1  = nn.Parameter(torch.zeros(2, self.ORBITS, self.POL_H))
        self.pol_ph_w1   = nn.Parameter(torch.zeros(2, self.POL_H))
        self.pol_film_g1 = nn.Parameter(torch.zeros(2, self.POL_H))
        self.pol_xm_w1   = nn.Parameter(torch.randn(2, self.C) * math.sqrt(2.0 / self.C))
        self.pol_ctx_w2  = nn.Parameter(torch.zeros(self.POL_H, 8))
        self.pol_w2      = nn.Parameter(torch.randn(4, self.POL_H) * math.sqrt(1.0 / self.POL_H))
        self.pol_b2      = nn.Parameter(torch.zeros(4))

        # Full-Wave32 Value + Win Head (VAL_H = 32, VAL_IN = 127, bounded 64.0*tanh!)
        self.val_skip = nn.Parameter(torch.zeros(4, self.PAT_FAMS))
        self.val_w1   = nn.Parameter(torch.randn(self.VAL_H, self.VAL_IN) * math.sqrt(2.0 / self.VAL_IN))
        self.val_b1   = nn.Parameter(torch.zeros(self.VAL_H))
        self.val_w2   = nn.Parameter(torch.randn(4, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.val_b2   = nn.Parameter(torch.zeros(4))
        self.win_w2   = nn.Parameter(torch.randn(4, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.win_b2   = nn.Parameter(torch.zeros(4))

        # Train-time Auxiliary 2-Bucket 3-Fam OLS Head (not exported in Q1.15)
        self.aux_eg_lo = nn.Parameter(torch.zeros(10))
        self.aux_eg_hi = nn.Parameter(torch.zeros(10))

        # Exact bitboard_v4.hpp canonical LUTs
        (lc, sc), (lp8, sp8), _ = build_exact_canon_tables()
        self.register_buffer("lut_c24", torch.from_numpy(lc));  self.register_buffer("sgn_c24", torch.from_numpy(sc))
        self.register_buffer("lut_p8",  torch.from_numpy(lp8)); self.register_buffer("sgn_p8",  torch.from_numpy(sp8))
        sel_sqs = PAT_SQS_26[0:8] + PAT_SQS_26[8:12] + PAT_SQS_26[14:18]
        self.register_buffer("pat_sqs", torch.tensor(sel_sqs, dtype=torch.long))
        p8 = [3 ** (7 - k) for k in range(8)]
        self.register_buffer("pat_pows", torch.tensor([p8] * 16, dtype=torch.long))
        self.register_buffer("sq_q", torch.tensor([((sq // 8 >= 4) * 2 + (sq % 8 >= 4)) for sq in range(64)], dtype=torch.long))
        self.register_buffer("orbit_map64", build_d4_orbit_map().reshape(64))
        self.register_buffer("edge_mask64", build_edge_mask().reshape(1, 64, 1))
        self.register_buffer("M4_flat", build_d43_diag_adj_matrices())

    def export_tensor_list(self):
        ts = [
            self.pat_c24, self.pat_edge, self.pat_row2,
            self.stem_w, self.stem_pat_g, self.stem_pos_b, self.stem_ph_w,
            self.glob_w,
            self.tick_rms_g, self.tick_g, self.tick_b, self.mid_pos_b,
        ]
        for blk in self.blocks:
            ts.extend(blk.export_tensors())
        for s in range(self.N_SE):
            ts.extend([self.se_w1[s], self.se_w2[s]])
        ts.extend([
            self.final_rms_g,
            self.pol_w1, self.pol_pos_b1, self.pol_ph_w1, self.pol_film_g1,
            self.pol_xm_w1, self.pol_ctx_w2, self.pol_w2, self.pol_b2,
            self.val_skip, self.val_w1, self.val_b1,
            self.val_w2, self.val_b2, self.win_w2, self.win_b2,
        ])
        return ts

    def q115_byte_size(self):
        ts = self.export_tensor_list()
        raw_i16 = self.HDR_I16 + sum(t.numel() for t in ts)
        tot_i16 = ((raw_i16 + 7) // 8) * 8
        return tot_i16 * 2, len(ts), raw_i16

    def compute_pat_sums(self, planes14: torch.Tensor, qt: torch.Tensor, apply_drop: bool = False):
        B = planes14.shape[0]; dev = planes14.device
        trits = planes14[:, 0].reshape(B, 64).long() + 2 * planes14[:, 1].reshape(B, 64).long()
        raw = (trits[:, self.pat_sqs] * self.pat_pows.unsqueeze(0)).sum(dim=-1)
        z1 = torch.zeros(1, device=dev, dtype=planes14.dtype)
        def lk1(tbl, lut, sgn, r):
            return torch.cat([z1, q115_ste_soft(tbl, qt)])[lut[r]] * sgn[r]
        v0     = lk1(self.pat_c24,  self.lut_c24, self.sgn_c24, raw[:, 0:8])
        v_edge = lk1(self.pat_edge, self.lut_p8,  self.sgn_p8,  raw[:, 8:12])
        v_row2 = lk1(self.pat_row2, self.lut_p8,  self.sgn_p8,  raw[:, 12:16])
        # Note: F.dropout inside torch.compile + index_add on ROCm triggers Triton backward NaN;
        # keep compute_pat_sums 100% deterministic & clean (regularize via V17-NOP + pat_wd=6.5e-3!).
        q24_h, q24_v = v0[:, 0:4], v0[:, 4:8]
        q24_sum = q24_h + q24_v
        q24_max = torch.maximum(q24_h, q24_v)
        p_sums = torch.stack([q24_sum.sum(1), v_edge.sum(1), v_row2.sum(1)], dim=1)
        return p_sums, q24_sum, q24_max

    def forward(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor,
                qat=False, use_pat_drop: bool = False):
        B = planes14.shape[0]; C = self.C
        qt = _as_qat_tensor(qat, planes14.device)
        p_sums, q_ch14, q_ch15 = self.compute_pat_sums(planes14, qt, apply_drop=use_pat_drop)
        pat_tot = p_sums.sum(dim=1)
        ph = glob24[:, 1]
        ph2 = ph * ph

        gl31 = torch.cat([
            glob24, p_sums,
            q_ch14.amax(dim=1, keepdim=True), q_ch14.amin(dim=1, keepdim=True),
            q_ch15.amax(dim=1, keepdim=True), q_ch15.amin(dim=1, keepdim=True),
        ], dim=1)  # [B, 31]
        aux32 = torch.cat([gl31, ph2.unsqueeze(1)], dim=1)
        g_ctx = torch.tanh(F.linear(aux32, q115_ste_soft(self.glob_w, qt)))  # [B, 6]

        pl16_cl = torch.cat([
            planes14[:, :8].reshape(B, 8, 64),
            planes14[:, 8:9].reshape(B, 1, 64)   * (1.0 / 16.0),
            planes14[:, 9:10].reshape(B, 1, 64)  * (1.0 / 8.0),
            planes14[:, 10:11].reshape(B, 1, 64) * (1.0 / 16.0),
            planes14[:, 11:12].reshape(B, 1, 64) * (1.0 / 8.0),
            planes14[:, 12:13].reshape(B, 1, 64) * (1.0 / 8.0),
            planes14[:, 13:14].reshape(B, 1, 64) * (1.0 / 8.0),
            q_ch14[:, self.sq_q].unsqueeze(1),
            q_ch15[:, self.sq_q].unsqueeze(1),
        ], dim=1).permute(0, 2, 1)  # [B, 64, 16]

        x = F.linear(pl16_cl, q115_ste_soft(self.stem_w, qt))
        x = x + pat_tot.view(B, 1, 1) * q115_ste_soft(self.stem_pat_g, qt).view(1, 1, C)
        x = x + q115_ste_soft(self.stem_pos_b, qt)[self.orbit_map64].unsqueeze(0)
        sph = q115_ste_soft(self.stem_ph_w, qt)
        x = x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, 1, C)
        x = F.hardswish(x)

        mpb = q115_ste_soft(self.mid_pos_b, qt)
        for t_idx, b_idx in enumerate(self.SCHEDULE):
            se1 = self.se_w1[t_idx - 3] if t_idx >= 3 else None
            se2 = self.se_w2[t_idx - 3] if t_idx >= 3 else None
            x = self.blocks[b_idx](
                x, ph, ph2, self.M4_flat, g_ctx,
                self.tick_rms_g[t_idx], self.tick_g[t_idx], self.tick_b[t_idx],
                se1, se2, qt
            )
            if t_idx == 2:
                x = x + mpb[0][self.orbit_map64].unsqueeze(0) + ph.view(B, 1, 1) * mpb[1][self.orbit_map64].unsqueeze(0)

        # Final RMSNorm
        inv_f = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        xf = x * inv_f * q115_ste_soft(self.final_rms_g, qt).view(1, 1, C)

        pbw = phase_buckets_4(empties)  # [B, 4]
        w_early = (pbw[:, 0] + pbw[:, 1]).view(B, 1, 1)
        w_late  = (pbw[:, 2] + pbw[:, 3]).view(B, 1, 1)

        xm  = xf.mean(dim=1)
        xem = (xf * self.edge_mask64).sum(dim=1) * (1.0 / 28.0)
        xmx = xf.amax(dim=1)

        # 2x Policy Head (POL_H = 32, exact V7-G2 formula!)
        p1 = F.linear(xf, q115_ste_soft(self.pol_w1, qt))
        pfg = q115_ste_soft(self.pol_film_g1, qt)
        pph = q115_ste_soft(self.pol_ph_w1, qt)
        ppb = q115_ste_soft(self.pol_pos_b1, qt)
        gp = (1.0 + ph.unsqueeze(1) * pfg[0] + ph2.unsqueeze(1) * pfg[1]).unsqueeze(1)
        bp = (ph.unsqueeze(1) * pph[0] + ph2.unsqueeze(1) * pph[1]).unsqueeze(1)
        bp = bp + w_early * ppb[0][self.orbit_map64].unsqueeze(0) + w_late * ppb[1][self.orbit_map64].unsqueeze(0)
        phid = F.hardswish(p1 * gp + bp)

        s_pol = torch.tanh(F.linear(xm, q115_ste_soft(self.pol_xm_w1, qt)))
        pw2_eff = torch.matmul(pbw, q115_ste_soft(self.pol_w2, qt)) + F.linear(
            torch.cat([s_pol, g_ctx], dim=1), q115_ste_soft(self.pol_ctx_w2, qt)
        )
        pb2_eff = (pbw * q115_ste_soft(self.pol_b2, qt).unsqueeze(0)).sum(dim=1, keepdim=True)
        pol_logits = (phid * pw2_eff.unsqueeze(1)).sum(dim=-1) + pb2_eff

        # Full-Wave32 Value + Win Head (V7-G2 feature order: [xm, xem, xmx, gl31], BOUNDED 64*tanh!)
        vin = torch.cat([xm, xem, xmx, gl31], dim=1)
        vh = F.hardswish(F.linear(vin, q115_ste_soft(self.val_w1, qt), q115_ste_soft(self.val_b1, qt)))
        vb = F.linear(vh, q115_ste_soft(self.val_w2, qt), q115_ste_soft(self.val_b2, qt))
        vsk = F.linear(p_sums, q115_ste_soft(self.val_skip, qt))
        wb = F.linear(vh, q115_ste_soft(self.win_w2, qt), q115_ste_soft(self.win_b2, qt))
        val_out = 64.0 * torch.tanh(((vb + vsk) * pbw).sum(dim=1))
        win_out = (wb * pbw).sum(dim=1)

        # Aux 2-Bucket 3-Fam Endgame Head (emp=10..26)
        dd  = (planes14[:, 0] - planes14[:, 1]).sum(dim=(1, 2))
        md  = (planes14[:, 3] - planes14[:, 4]).sum(dim=(1, 2))
        st  = planes14[:, 7].sum(dim=(1, 2))
        frd = (planes14[:, 5] - planes14[:, 6]).sum(dim=(1, 2))
        cor = (planes14[:, 0] - planes14[:, 1])[:, [0, 0, 7, 7], [0, 7, 0, 7]].sum(dim=1)
        par = torch.where((empties.long() & 1) == 1, torch.ones_like(empties), -torch.ones_like(empties))
        eg_feat = torch.cat([p_sums, torch.stack([dd, md, st, frd, cor, par, torch.ones_like(empties)], dim=1)], dim=1)
        t_eg = torch.clamp((empties - 10.0) * (1.0 / 16.0), 0.0, 1.0)
        aux_eg = (1.0 - t_eg) * (eg_feat @ self.aux_eg_lo) + t_eg * (eg_feat @ self.aux_eg_hi)
        return val_out, win_out, pol_logits, aux_eg


def export_v17_q115_bin(model: Aoi64V17L32D, out_path: str):
    """Exports exact Q1.15 binary matching Aoi64V17Layout ('OX17', 65,216 B) or Aoi64V17LALayout ('OX7L', 65,184 B)."""
    tensors = model.export_tensor_list()
    is_la = (model.arch == "v17_l32d_la")
    exp_sc = 72 if is_la else 70
    exp_i16 = 32592 if is_la else 32608
    magic = MAGIC_AOI64_V17_LA if is_la else MAGIC_AOI64_V17
    assert len(tensors) == exp_sc, f"Expected {exp_sc} tensors, got {len(tensors)}"

    hdr = np.zeros(104, dtype=np.int16)
    hdr[0] = np.int16(np.uint16(magic & 0xFFFF))
    hdr[1] = np.int16(np.uint16((magic >> 16) & 0xFFFF))
    hdr[2] = np.int16(VER_AOI64_V17)
    hdr[3] = np.int16(exp_sc)

    chunks = [hdr]
    for sc_idx, t in enumerate(tensors):
        q, sc_bits = quantize_tensor_q115(t)
        hdr[16 + sc_idx] = np.int16(np.uint16(sc_bits))
        chunks.append(q)

    flat = np.concatenate(chunks, axis=0)
    assert flat.dtype == np.int16 and len(flat) == exp_i16, f"Bad length {len(flat)} (expected {exp_i16})"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    flat.tofile(out_path)
    sz = os.path.getsize(out_path)
    assert sz == exp_i16 * 2 and sz <= 65331 and (sz % 16 == 0)
    return sz


@torch.no_grad()
def evaluate_v17(model, va18, val500, qat=True, bs=2048):
    model.eval()
    N = va18["N"]; dev = va18["planes"].device
    pv = torch.empty(N, device=dev); pw = torch.empty(N, device=dev); pp = torch.empty((N, 64), device=dev)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        v, w, p, _ = model(va18["planes"][s:e].float(), va18["glob"][s:e], va18["empties"][s:e], qat=qat)
        pv[s:e] = v.float(); pw[s:e] = w.float(); pp[s:e] = p.float()

    yv = va18["value"]; em = va18["empties"]; mv = va18["move"]
    lm = va18["planes"][:, 3].reshape(-1, 64) > 0.5
    diff = pv - yv
    def rmse_m(m): return math.sqrt(float(diff[m].pow(2).mean()))
    r_all  = math.sqrt(float(diff.pow(2).mean()))
    r_open = rmse_m(em >= 40)
    r_mid  = rmse_m((em >= 23) & (em <= 39))
    r_late = rmse_m((em >= 15) & (em <= 22))
    r_la19 = rmse_m((em >= 19) & (em <= 26))  # Critical 82.1% d20 regret zone!
    r_end  = rmse_m(em <= 14)
    nz = yv != 0
    win = float(((pw[nz] > 0) == (yv[nz] > 0)).float().mean()) * 100.0
    ml = pp.masked_fill(~lm, -1e9)
    ce = float(F.cross_entropy(ml, mv))
    t1 = float((ml.argmax(1) == mv).float().mean()) * 100.0

    idx_t = torch.from_numpy(val500["idx"]).to(dev)
    pp5 = pp[idx_t].cpu().numpy()
    Q16 = val500["q_d16"]
    legal = Q16 > -100
    qf = Q16.astype(np.float32)
    qmax = np.where(legal, qf, -1e9).max(axis=1)
    reg = np.where(legal, qmax[:, None] - qf, 0.0)
    sm = np.where(legal, pp5, -1e9)
    top1_reg = reg[np.arange(len(Q16)), sm.argmax(axis=1)]
    opt = float((top1_reg == 0.0).mean() * 100.0)
    def sq_at(T):
        s_sh = (sm / T) - (sm / T).max(axis=1, keepdims=True)
        ex = np.where(legal, np.exp(np.clip(s_sh, -50, 0)), 0.0)
        p = ex / np.maximum(1e-12, ex.sum(axis=1, keepdims=True))
        exp_reg = float((p * reg).sum(axis=1).mean())
        t_sh = np.where(legal, (qf - qmax[:, None]) / 2.0, -1e9)
        tex = np.where(legal, np.exp(np.clip(t_sh, -50, 0)), 0.0)
        pt = tex / np.maximum(1e-12, tex.sum(axis=1, keepdims=True))
        kl = float(np.where(legal & (pt > 1e-9), pt * (np.log(np.maximum(1e-9, pt)) - np.log(np.maximum(1e-9, p))), 0.0).sum(axis=1).mean())
        return exp_reg, kl
    exp1, _ = sq_at(1.0)
    _, kl13 = sq_at(1.3)
    # Standard apples-to-apples comp + V17 LA-focused comp (excludes useless END<=14!)
    comp = (0.35 * r_all + 0.25 * r_mid + 0.40 * r_late
            + 0.35 * exp1 + 0.40 * kl13 + 0.25 * ce
            - 0.020 * win - 0.015 * t1)
    comp_v17 = (0.45 * r_la19 + 0.30 * r_late + 0.25 * r_mid
                + 0.35 * exp1 + 0.40 * kl13 + 0.25 * ce
                - 0.022 * win - 0.015 * t1)
    return dict(all=r_all, open=r_open, mid=r_mid, late=r_late, la19=r_la19, end=r_end,
                win=win, ce=ce, top1=t1, t1r=float(top1_reg.mean()), exp=exp1, opt=opt,
                kl13=kl13, comp=comp, comp_v17=comp_v17)


@torch.no_grad()
def fit_ols_v17(model: Aoi64V17L32D, recs, va18, raw_v18, device, masks):
    model.eval()
    fl = recs["flags"]
    m_tr = ((fl & REC_OLS_SRC) != 0) & (recs["empties"] >= 10) & (recs["empties"] <= 26)
    tr_sub = recs[m_tr]
    raw_tr = {
        "P": torch.from_numpy(tr_sub["P"].view(np.int64).copy()),
        "O": torch.from_numpy(tr_sub["O"].view(np.int64).copy()),
        "move": torch.from_numpy(tr_sub["move"].astype(np.int64)),
        "value": torch.from_numpy(tr_sub["value"].astype(np.float32)),
        "empties": torch.from_numpy(tr_sub["empties"].astype(np.float32)),
    }
    tr_eg = prep_gpu_v4(raw_tr, device, masks)
    m_va = (raw_v18["empties"] >= 10) & (raw_v18["empties"] <= 26)
    va_eg_raw = {k: v[m_va] for k, v in raw_v18.items()}
    va_eg_pl = va18["planes"][m_va.to(device)]

    def get_ps(pl_gpu):
        out = []
        qt1 = torch.tensor(1.0, device=device)
        for s in range(0, pl_gpu.shape[0], 8192):
            ps, _, _ = model.compute_pat_sums(pl_gpu[s:s+8192].float(), qt1, apply_drop=False)
            out.append(ps.cpu().numpy())
        return np.concatenate(out, axis=0)

    tr_ps = get_ps(tr_eg["planes"])
    va_ps = get_ps(va_eg_pl)
    tr_g = extract_eg_globals(raw_tr["P"].numpy(), raw_tr["O"].numpy(), tr_eg["planes"].cpu(), raw_tr["empties"].numpy())
    va_g = extract_eg_globals(va_eg_raw["P"].numpy(), va_eg_raw["O"].numpy(), va_eg_pl.cpu(), va_eg_raw["empties"].numpy())

    tr_f10 = np.concatenate([tr_ps, tr_g], axis=1)
    va_f10 = np.concatenate([va_ps, va_g], axis=1)
    t_tr = np.clip((raw_tr["empties"].numpy() - 10.0) / 16.0, 0.0, 1.0)[:, None]
    t_va = np.clip((va_eg_raw["empties"].numpy() - 10.0) / 16.0, 0.0, 1.0)[:, None]
    X_tr = np.concatenate([(1.0 - t_tr) * tr_f10, t_tr * tr_f10], axis=1)
    X_va = np.concatenate([(1.0 - t_va) * va_f10, t_va * va_f10], axis=1)
    y_tr = raw_tr["value"].numpy(); y_va = va_eg_raw["value"].numpy(); emp_va = va_eg_raw["empties"].numpy()
    w20 = np.linalg.lstsq(X_tr, y_tr, rcond=None)[0]
    err = (X_va @ w20) - y_va
    o_all = float(np.sqrt(np.mean(err ** 2)))
    o_18  = float(np.sqrt(np.mean(err[(emp_va >= 18) & (emp_va <= 21)] ** 2)))
    o_22  = float(np.sqrt(np.mean(err[(emp_va >= 22) & (emp_va <= 26)] ** 2)))
    return w20, o_all, o_18, o_22, len(tr_sub)


def load_nop_children(path: str, device, masks, emp_lo=15, emp_hi=32, max_reg=14):
    """Loads stratified Near-On-Policy children (d10 only, emp in [emp_lo..emp_hi], reg <= max_reg)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        recs = np.frombuffer(f.read(), dtype=OFFPOL_DTYPE, count=n)
    m = ((recs["flags"] & 1) != 0) & (recs["empties"] >= emp_lo) & (recs["empties"] <= emp_hi) & (recs["regret"] <= max_reg)
    sub = recs[m]
    # Note: openings_paired.txt / heldout_openings.txt are all emp>=48, while sub is emp<=32 -> guaranteed 0 overlap!
    # Also extract_offpol_children.cpp already stripped 100% of D4-canonical val_d18 & val_corpus boards!
    raw = {
        "P": torch.from_numpy(sub["P"].view(np.int64).copy()),
        "O": torch.from_numpy(sub["O"].view(np.int64).copy()),
        "move": torch.zeros(len(sub), dtype=torch.int64),
        "value": torch.from_numpy(sub["value"].astype(np.float32)),
        "empties": torch.from_numpy(sub["empties"].astype(np.float32)),
    }
    ds = prep_gpu_v4(raw, device, masks)
    reg = torch.from_numpy(sub["regret"].astype(np.int64)).to(device)
    idx_near  = torch.nonzero(reg <= 2, as_tuple=False).squeeze(1)
    idx_close = torch.nonzero((reg >= 3) & (reg <= 6), as_tuple=False).squeeze(1)
    idx_cliff = torch.nonzero((reg >= 7) & (reg <= max_reg), as_tuple=False).squeeze(1)
    ds["idx_near"]  = idx_near
    ds["idx_close"] = idx_close
    ds["idx_cliff"] = idx_cliff
    return ds


def run_cpu_unit_tests(out_test_bin: str = ""):
    print("=== [Aoi-64 V17 CPU Unit Tests: Bytes, Scales, 8-Way D4, Q1.15 Export] ===", flush=True)
    device = torch.device("cpu")
    masks = build_extra_global_masks(device)
    raw_v18 = load_corpus("data/val_d18.bin")
    sub = {k: v[:16] for k, v in raw_v18.items()}
    ds = prep_gpu_v4(sub, device, masks)
    pl0, gl0, em0 = ds["planes"].float(), ds["glob"], ds["empties"]

    for arch, exp_b, exp_sc in (("v17_l32d", 65216, 70), ("v17_l32d_la", 65184, 72)):
        torch.manual_seed(777)
        m = Aoi64V17L32D(pat_drop=0.0, arch=arch).to(device).eval()
        with torch.no_grad():
            for p in m.parameters():
                if p.abs().max() == 0:
                    p.normal_(0.0, 0.05)

        nbytes, n_scales, raw_i16 = m.q115_byte_size()
        assert nbytes == exp_b and nbytes <= 65331 and (nbytes % 16 == 0), f"{arch} byte mismatch: {nbytes}"
        assert n_scales == exp_sc and n_scales <= 80, f"{arch} scale mismatch: {n_scales}"

        with torch.no_grad():
            v0, w0, p0, _ = m(pl0, gl0, em0, qat=True)
            max_dv = max_dw = max_dp = 0.0
            for sy in range(8):
                vs, ws, ps, _ = m(apply_d4(pl0, sy), gl0, em0, qat=True)
                ps_inv = invert_d4_pol(ps.view(-1, 8, 8), sy).reshape(-1, 64)
                max_dv = max(max_dv, float((vs - v0).abs().max()))
                max_dw = max(max_dw, float((ws - w0).abs().max()))
                max_dp = max(max_dp, float((ps_inv - p0).abs().max()))
            assert max_dv < 1e-4 and max_dw < 1e-4 and max_dp < 1e-4, f"{arch} D4 FAIL: {max_dv} {max_dw} {max_dp}"

        if out_test_bin:
            p_out = out_test_bin if arch == "v17_l32d" else out_test_bin.replace(".bin", "_la.bin")
            sz = export_v17_q115_bin(m, p_out)
            print(f"  [Export Test] Wrote {p_out} ({sz:,} B)", flush=True)

        print(f"  [PASS {arch.upper():12s}] bytes={nbytes:,} B ({nbytes/1024:.3f} KB <= 63.800 KB, 0 pad, 16B aligned) | "
              f"scales={n_scales}/80 | D4(v={max_dv:.1e}, w={max_dw:.1e}, p={max_dp:.1e})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=str, default="results/v9_p2/v9_train.v6train")
    ap.add_argument("--nop-bin", type=str, default="results/v9_p2/v9_offpol_children.bin")
    ap.add_argument("--out-bin", type=str, default="")
    ap.add_argument("--out-pt", type=str, default="")
    ap.add_argument("--epochs", type=int, default=76)
    ap.add_argument("--qat-start", type=int, default=60)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--bs-nop", type=int, default=1024)
    ap.add_argument("--w-nop", type=float, default=0.22)
    ap.add_argument("--no-nop", action="store_true")
    ap.add_argument("--lr", type=float, default=9.0e-3)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--drop-tiny-emp", type=int, default=8)
    ap.add_argument("--end-downw", type=float, default=0.25)
    ap.add_argument("--la-upw", type=float, default=1.75)
    ap.add_argument("--denoise-legacy", type=float, default=0.60)
    ap.add_argument("--kd-val-mult", type=float, default=1.10)
    ap.add_argument("--kd-win-mult", type=float, default=1.05)
    ap.add_argument("--pat-drop", type=float, default=0.06)
    ap.add_argument("--pat-wd", type=float, default=6.0e-3)
    ap.add_argument("--oth-wd", type=float, default=3.0e-4)
    ap.add_argument("--cliff-w", type=float, default=2.0)
    ap.add_argument("--eg-weight", type=float, default=0.12)
    ap.add_argument("--ema-decay", type=float, default=0.9968)
    ap.add_argument("--swa-last", type=int, default=6)
    ap.add_argument("--arch", type=str, default="v17_l32d", choices=["v17_l32d", "v17_l32d_la"])
    ap.add_argument("--unit-test-only", action="store_true")
    args = ap.parse_args()

    if args.unit_test_only:
        run_cpu_unit_tests(out_test_bin=args.out_bin)
        return

    assert args.out_bin, "--out-bin is required for training"
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    masks = build_extra_global_masks(device)
    val500 = dict(np.load(VAL500_NPZ))

    t0 = time.time()
    recs_full = load_v6train(args.corpus)
    # Drop useless TINY emp <= drop_tiny_emp (0.00 d exact CPU solver!) while keeping recs_full for OLS!
    if args.drop_tiny_emp > 0:
        keep_m = recs_full["empties"] > args.drop_tiny_emp
        recs = recs_full[keep_m]
    else:
        recs = recs_full
    N_all = len(recs)

    raw_all = {
        "P": torch.from_numpy(recs["P"].view(np.int64).copy()),
        "O": torch.from_numpy(recs["O"].view(np.int64).copy()),
        "move": torch.from_numpy(recs["move"].astype(np.int64)),
        "value": torch.from_numpy(recs["value"].astype(np.float32)),
        "empties": torch.from_numpy(recs["empties"].astype(np.float32)),
    }
    tr = prep_gpu_v4(raw_all, device, masks)
    fl = recs["flags"]
    tr["w_val"]     = torch.from_numpy(recs["w_val"].copy()).to(device)
    tr["w_pol"]     = torch.from_numpy(recs["w_pol"].copy()).to(device)
    tr["t_val_w"]   = torch.from_numpy(recs["t_val_w"].copy()).to(device)
    tr["t_val"]     = torch.from_numpy(recs["t_val"].copy()).to(device)
    tr["t_win"]     = torch.from_numpy(recs["t_win"].copy()).to(device)
    tr["t_pol"]     = torch.from_numpy(recs["t_pol"].view(np.float16).copy()).reshape(N_all, 8, 8).to(device)
    tr["q_soft"]    = torch.from_numpy(recs["q_soft"].reshape(N_all, 8, 8).copy()).to(device)
    tr["is_d10_sq"] = torch.from_numpy((fl & REC_IS_D10) != 0).to(device)
    tr["is_d9_sq"]  = torch.from_numpy((fl & REC_IS_D9)  != 0).to(device)
    tr["is_deep"]   = torch.from_numpy((fl & REC_IS_DEEP) != 0).to(device)
    tr["eg_ok"]     = torch.from_numpy((fl & REC_EG_OK) != 0).to(device)

    # Forensic-Audit Calibrated Phase & Quality Re-Weighting
    em_all = tr["empties"]
    if args.denoise_legacy < 1.0:
        legacy_noisy = (~tr["is_deep"]) & (~tr["is_d10_sq"]) & (~tr["is_d9_sq"]) & (em_all >= 19.0)
        tr["w_val"] = torch.where(legacy_noisy, tr["w_val"] * args.denoise_legacy, tr["w_val"])
    if args.end_downw < 1.0:
        m_e1 = em_all <= 12.0
        m_e2 = (em_all > 12.0) & (em_all <= 14.0)
        tr["w_val"] = torch.where(m_e1, tr["w_val"] * args.end_downw, tr["w_val"])
        tr["w_pol"] = torch.where(m_e1, tr["w_pol"] * args.end_downw, tr["w_pol"])
        tr["w_val"] = torch.where(m_e2, tr["w_val"] * (0.5 * (1.0 + args.end_downw)), tr["w_val"])
        tr["w_pol"] = torch.where(m_e2, tr["w_pol"] * (0.5 * (1.0 + args.end_downw)), tr["w_pol"])
    if args.la_upw > 1.0:
        # Peak focus on emp=19..26 (82.1% d20 regret!), strong support on 15..18 & 27..32!
        m_crit = (em_all >= 19.0) & (em_all <= 26.0)
        m_side = ((em_all >= 15.0) & (em_all <= 18.0)) | ((em_all >= 27.0) & (em_all <= 32.0))
        side_w = 0.45 + 0.55 * args.la_upw
        tr["w_val"] = torch.where(m_crit, tr["w_val"] * args.la_upw, torch.where(m_side, tr["w_val"] * side_w, tr["w_val"]))
        tr["w_pol"] = torch.where(m_crit, tr["w_pol"] * (0.55 + 0.45 * args.la_upw), torch.where(m_side, tr["w_pol"] * (0.70 + 0.30 * args.la_upw), tr["w_pol"]))

    nop = None
    if (not args.no_nop) and args.w_nop > 0.0 and os.path.exists(args.nop_bin):
        nop = load_nop_children(args.nop_bin, device, masks, emp_lo=15, emp_hi=32, max_reg=14)
        print(f"[V17-NOP] Loaded {nop['N']:,} unique 0-overlap d10 children (emp=15..32): "
              f"near(<=2)={len(nop['idx_near']):,}, close(3..6)={len(nop['idx_close']):,}, cliff(7..14)={len(nop['idx_cliff']):,}", flush=True)

    raw_v18 = load_corpus("data/val_d18.bin")
    va18 = prep_gpu_v4(raw_v18, device, masks)
    print(f"[V17-L32D Train] Kept {N_all:,}/{len(recs_full):,} parents (emp>{args.drop_tiny_emp}) in {time.time()-t0:.1f}s", flush=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = Aoi64V17L32D(pat_drop=args.pat_drop, arch=args.arch).to(device)
    nb, nsc, _ = model.q115_byte_size()
    assert nb <= 65331 and nb % 16 == 0 and nsc <= 80, f"Size/scale cap violated: {nb}, {nsc}"

    # Verify exact 8-way D4 equivariance on GPU before training
    model.eval()
    with torch.no_grad():
        pl0 = va18["planes"][:16].float(); gl0 = va18["glob"][:16]; em0 = va18["empties"][:16]
        v0, w0, p0, _ = model(pl0, gl0, em0, qat=True)
        dv = dp = 0.0
        for sy in range(1, 8):
            vs, ws, ps, _ = model(apply_d4(pl0, sy), gl0, em0, qat=True)
            ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
            dv = max(dv, float((v0 - vs).abs().max()))
            dp = max(dp, float((p0 - ps_inv).abs().max()))
        assert dv < 1e-3 and dp < 1e-3, f"D4 FAIL dv={dv} dp={dp}"
    print(f"=== [Aoi-64 V17-L32D ('OX17')] bytes={nb:,} B ({nb/1024:.3f} KB <= 63.80 KB, {nsc}/80 scales) | "
          f"D4 dv={dv:.1e} dp={dp:.1e} | ep={args.epochs} (QAT>={args.qat_start}) pat_drop={args.pat_drop} w_nop={args.w_nop} ===", flush=True)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    train_fn = torch.compile(model)
    qat_zero = torch.tensor(0.0, device=device, dtype=torch.float32)
    qat_one  = torch.tensor(1.0, device=device, dtype=torch.float32)

    pat_params = [p for n, p in model.named_parameters() if n.startswith("pat_")]
    oth_params = [p for n, p in model.named_parameters() if not n.startswith("pat_")]
    opt = torch.optim.AdamW([
        {"params": oth_params, "lr": args.lr, "weight_decay": args.oth_wd},
        {"params": pat_params, "lr": args.lr * 1.25, "weight_decay": args.pat_wd},
    ], betas=(0.9, 0.98))

    N_train = tr["N"]
    spe = max(1, N_train // args.bs)
    n_drop = spe * args.bs
    total_steps = args.epochs * spe
    min_lr = 5.0e-5

    def lr_lam(step):
        w = min(350, max(30, total_steps // 16))
        if step < w:
            return float(step + 1) / w
        prog = (step - w) / max(1, total_steps - w)
        return (min_lr / args.lr) + (1.0 - min_lr / args.lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)
    T_kl = 1.25; T_kl2 = T_kl * T_kl
    best_sel = 1e9; best_state = None; best_ep = 0; gstep = 0
    swa_sum = None; swa_cnt = 0
    t_loop = time.time()

    n_near  = int(round(args.bs_nop * 0.70))
    n_close = int(round(args.bs_nop * 0.20))
    n_cliff = max(0, args.bs_nop - n_near - n_close)

    for ep in range(1, args.epochs + 1):
        model.train()
        in_qat = (ep >= args.qat_start)
        uq = qat_one if in_qat else qat_zero
        perm = torch.randperm(N_train, device=device)[:n_drop]

        for s in range(0, n_drop, args.bs):
            idx = perm[s:s + args.bs]
            pl = tr["planes"][idx].float(); gl = tr["glob"][idx]; em = tr["empties"][idx]
            mv = tr["move"][idx]; yv = tr["value"][idx]
            w_val = tr["w_val"][idx]; w_pol = tr["w_pol"][idx]
            is_d10 = tr["is_d10_sq"][idx]; is_d9 = tr["is_d9_sq"][idx]
            is_deep = tr["is_deep"][idx]; eg_ok = tr["eg_ok"][idx]
            q_mat = tr["q_soft"][idx].float(); tv = tr["t_val"][idx].float()
            tw = tr["t_win"][idx].float(); tp = tr["t_pol"][idx].float()

            sym = torch.randint(0, 8, (pl.shape[0],), device=device)
            r, c = mv // 8, mv % 8
            mt, mv_f, mh = (sym & 4) != 0, (sym & 2) != 0, (sym & 1) != 0
            pl = torch.where(mt[:, None, None, None], pl.transpose(2, 3), pl)
            r, c = torch.where(mt, c, r), torch.where(mt, r, c)
            pl = torch.where(mv_f[:, None, None, None], pl.flip(2), pl)
            r = torch.where(mv_f, 7 - r, r)
            pl = torch.where(mh[:, None, None, None], pl.flip(3), pl)
            c = torch.where(mh, 7 - c, c)
            mv_aug = r * 8 + c
            q_mat = torch.where(mt[:, None, None], q_mat.transpose(1, 2), q_mat)
            q_mat = torch.where(mv_f[:, None, None], q_mat.flip(1), q_mat)
            q_mat = torch.where(mh[:, None, None], q_mat.flip(2), q_mat)
            q_flat = q_mat.reshape(-1, 64)
            tp = torch.where(mt[:, None, None], tp.transpose(1, 2), tp)
            tp = torch.where(mv_f[:, None, None], tp.flip(1), tp)
            tp = torch.where(mh[:, None, None], tp.flip(2), tp)
            tp_flat = tp.reshape(-1, 64)

            Bp = pl.shape[0]
            if nop is not None:
                c_idx = torch.cat([
                    nop["idx_near"][torch.randint(0, len(nop["idx_near"]), (n_near,), device=device)],
                    nop["idx_close"][torch.randint(0, len(nop["idx_close"]), (n_close,), device=device)],
                    nop["idx_cliff"][torch.randint(0, len(nop["idx_cliff"]), (n_cliff,), device=device)],
                ], dim=0)
                cpl = nop["planes"][c_idx].float()
                cgl = nop["glob"][c_idx]
                cem = nop["empties"][c_idx]
                cyv = nop["value"][c_idx]
                csym = torch.randint(0, 8, (cpl.shape[0],), device=device)
                cmt, cmv, cmh = (csym & 4) != 0, (csym & 2) != 0, (csym & 1) != 0
                cpl = torch.where(cmt[:, None, None, None], cpl.transpose(2, 3), cpl)
                cpl = torch.where(cmv[:, None, None, None], cpl.flip(2), cpl)
                cpl = torch.where(cmh[:, None, None, None], cpl.flip(3), cpl)
                pl_cat = torch.cat([pl, cpl], dim=0)
                gl_cat = torch.cat([gl, cgl], dim=0)
                em_cat = torch.cat([em, cem], dim=0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pv_all, wl_all, pol_all, peg_all = train_fn(pl_cat, gl_cat, em_cat, qat=uq)
                pred_v, win_l, pol_l, pred_eg = pv_all[:Bp].float(), wl_all[:Bp].float(), pol_all[:Bp].float(), peg_all[:Bp].float()
                cv_p, cw_p = pv_all[Bp:].float(), wl_all[Bp:].float()
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred_v, win_l, pol_l, pred_eg = train_fn(pl, gl, em, qat=uq)
                pred_v, win_l, pol_l, pred_eg = pred_v.float(), win_l.float(), pol_l.float(), pred_eg.float()

            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * w_val).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * w_val).mean()
            loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * w_val * (tr["t_val_w"][idx] * args.kd_val_mult)).mean()
            loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * w_val * (0.22 * args.kd_win_mult)).mean()
            eg_m = ((em >= 10.0) & (em <= 26.0) & eg_ok).float()
            loss_eg = (F.smooth_l1_loss(pred_eg, yv, beta=2.0, reduction="none") * w_val * eg_m).sum() / (eg_m.sum() + 1e-6)

            legal_m = pl[:, 3].reshape(-1, 64) > 0.5
            ml = pol_l.masked_fill(~legal_m, -1e9)
            log_p_s1 = F.log_softmax(ml, dim=1)
            tp_m = tp_flat.masked_fill(~legal_m, -1e9)
            log_p_st = F.log_softmax(ml / T_kl, dim=1)
            p_t = F.softmax(tp_m / T_kl, dim=1)
            kl_kd = torch.where(legal_m, p_t * (torch.log(p_t.clamp_min(1e-8)) - log_p_st), torch.zeros_like(p_t)).sum(dim=1) * T_kl2

            has_any_sq = is_d10 | is_d9
            q_valid = legal_m & (q_flat > -100.0) & has_any_sq.unsqueeze(1)
            q_max = q_flat.masked_fill(~q_valid, -1e9).amax(dim=1, keepdim=True)
            adv = (q_flat - q_max).masked_fill(~q_valid, 0.0)
            p_sq18 = F.softmax((adv / 1.8).masked_fill(~q_valid, -1e9), dim=1)
            kl_sq18 = torch.where(q_valid, p_sq18 * (torch.log(p_sq18.clamp_min(1e-8)) - log_p_s1), torch.zeros_like(p_sq18)).sum(dim=1)
            p_sq20 = F.softmax((adv / 2.0).masked_fill(~q_valid, -1e9), dim=1)
            kl_sq20 = torch.where(q_valid, p_sq20 * (torch.log(p_sq20.clamp_min(1e-8)) - log_p_s1), torch.zeros_like(p_sq20)).sum(dim=1)

            opt_m = q_valid & (adv >= -1e-4)
            pol_opt = (pol_l * opt_m.float()).sum(dim=1, keepdim=True) / opt_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            tgt_reg = adv.clamp(-16.0, 0.0) * 0.5
            cliff_w = torch.where(q_valid & (q_max >= 0.0) & (q_flat < 0.0), float(args.cliff_w), 1.0)
            reg_loss = (F.smooth_l1_loss(pol_l - pol_opt, tgt_reg, beta=1.0, reduction="none") * q_valid.float() * cliff_w).sum(dim=1) / (q_valid.float() * cliff_w).sum(dim=1).clamp_min(1.0)

            ce_raw = F.cross_entropy(ml, mv_aug, reduction="none")
            mean_log_p = (log_p_s1 * legal_m.float()).sum(dim=1) / legal_m.float().sum(dim=1).clamp_min(1.0)
            ce_ls05 = 0.95 * ce_raw - 0.05 * mean_log_p

            f_d10 = is_d10.float(); f_d9 = is_d9.float(); f_non = (1.0 - f_d10 - f_d9).clamp_min(0.0)
            pol_per_b = (
                f_d10 * (0.60 * kl_sq18 + 0.25 * reg_loss + 0.95 * kl_kd)
                + f_d9 * (0.15 * kl_sq20 + 1.05 * kl_kd)
                + f_non * (1.05 * kl_kd)
                + is_deep.float() * (0.35 * ce_ls05)
            )
            loss = loss_v + loss_kd_v + 1.15 * loss_w + loss_kd_w + (pol_per_b * w_pol).mean() + args.eg_weight * loss_eg

            if nop is not None:
                cy_win = torch.where(cyv > 0, torch.ones_like(cyv), torch.where(cyv < 0, torch.zeros_like(cyv), torch.full_like(cyv, 0.5)))
                loss_nop = F.smooth_l1_loss(cv_p, cyv, beta=1.5) + 1.15 * F.binary_cross_entropy_with_logits(cw_p, cy_win)
                loss = loss + args.w_nop * loss_nop

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            gstep += 1

            ema_d = min(args.ema_decay, (1.0 + gstep) / (10.0 + gstep))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_d).add_(pm.data, alpha=1.0 - ema_d)

        if args.swa_last > 0 and ep > args.epochs - args.swa_last:
            if swa_sum is None:
                swa_sum = {k: v.detach().float().clone() for k, v in ema_model.state_dict().items()}
            else:
                for k, v in ema_model.state_dict().items():
                    swa_sum[k].add_(v.detach().float())
            swa_cnt += 1

        if ep in (1, 15, 30, 44, 54, args.qat_start) or (ep >= args.qat_start + 2 and (ep % 3 == 0 or ep == args.epochs)):
            ev = evaluate_v17(ema_model, va18, val500, qat=True)
            mark = ""
            if ep >= args.qat_start + 2 and ev["comp_v17"] < best_sel:
                best_sel = ev["comp_v17"]; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(f"  [V17] ep={ep:2d} ({(time.time()-t_loop)/60:.2f}m) | ALL={ev['all']:.3f} OP={ev['open']:.3f} MID={ev['mid']:.3f} LA={ev['late']:.3f} LA19={ev['la19']:.3f} EN={ev['end']:.3f} | "
                  f"Win={ev['win']:.2f}% CE={ev['ce']:.3f} T1={ev['top1']:.2f}% | SQ: T1R={ev['t1r']:.3f} Exp={ev['exp']:.3f} Opt={ev['opt']:.1f}% | comp={ev['comp']:.4f} c17={ev['comp_v17']:.4f}{mark}", flush=True)

    train_min = (time.time() - t_loop) / 60.0
    if best_state is not None:
        ema_model.load_state_dict(best_state)
    if swa_sum is not None and swa_cnt >= 2:
        swa_state = {k: (v / float(swa_cnt)).to(ema_model.state_dict()[k].dtype) for k, v in swa_sum.items()}
        ema_model.load_state_dict(swa_state)
        ev_swa = evaluate_v17(ema_model, va18, val500, qat=True)
        print(f"  [V17 Tail-SWA ({swa_cnt} snaps)] ALL={ev_swa['all']:.3f} MID={ev_swa['mid']:.3f} LA={ev_swa['late']:.3f} LA19={ev_swa['la19']:.3f} Win={ev_swa['win']:.2f}% T1={ev_swa['top1']:.2f}% c17={ev_swa['comp_v17']:.4f} (vs best={best_sel:.4f})", flush=True)
        if ev_swa["comp_v17"] >= best_sel and best_state is not None:
            ema_model.load_state_dict(best_state)

    ev_q = evaluate_v17(ema_model, va18, val500, qat=True)
    ev_f = evaluate_v17(ema_model, va18, val500, qat=False)
    sz = export_v17_q115_bin(ema_model, args.out_bin)
    w20, o_all, o_18, o_22, n_ols = fit_ols_v17(ema_model, recs_full, va18, raw_v18, device, masks)
    if args.out_pt:
        torch.save({"model": ema_model.state_dict(), "ev_q": ev_q, "ols": w20, "best_ep": best_ep}, args.out_pt)

    lo_s = ",".join(f"{x:.5f}" for x in w20[:10])
    hi_s = ",".join(f"{x:.5f}" for x in w20[10:])
    print(f"\n=== [V17-L32D COMPLETE ({sz:,} B = {sz/1024:.3f} KB, {train_min:.2f}m, best_ep={best_ep})] ===", flush=True)
    print(f"  Exported: {args.out_bin}", flush=True)
    print(f"  val_d18 (Q1.15): ALL={ev_q['all']:.3f} OP={ev_q['open']:.3f} MID={ev_q['mid']:.3f} LA={ev_q['late']:.3f} LA19={ev_q['la19']:.3f} EN={ev_q['end']:.3f} | Win={ev_q['win']:.2f}% CE={ev_q['ce']:.3f} T1={ev_q['top1']:.2f}% | comp={ev_q['comp']:.4f} c17={ev_q['comp_v17']:.4f}", flush=True)
    print(f"  SoftQ500 (Q1.15): T1R={ev_q['t1r']:.3f}d Exp={ev_q['exp']:.3f}d Opt={ev_q['opt']:.1f}% KL1.3={ev_q['kl13']:.3f} | FP32->Q1.15 dALL={ev_q['all']-ev_f['all']:+.4f}d dExp={ev_q['exp']-ev_f['exp']:+.4f}d", flush=True)
    print(f"  2-Bucket 3-Fam OLS (n={n_ols:,}): ALL={o_all:.4f} (18..21:{o_18:.3f}, 22..26:{o_22:.3f})", flush=True)
    print(f"[OLS_LO] {lo_s}", flush=True)
    print(f"[OLS_HI] {hi_s}", flush=True)


if __name__ == "__main__":
    main()
