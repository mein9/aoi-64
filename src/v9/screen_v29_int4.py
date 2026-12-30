#!/usr/bin/env python3
"""
Aoi-64 V29 ("O29-INT4" Mixed-Precision vs "O28C+" Pure-INT8) 28-Epoch QAT Screen (<= 65,331 B CU-LDS).

Compares 4 exact C=48 (CK=3, 239-244 VGPR, 0-spill guaranteed on RDNA4 gfx1201) architectures
on our verified 0-leak 5-model V38 super-teacher (`results/v9_p2/v17_train_v38.v6train`, N=1.40M,
SoftQ=792K) using the proven clean OX28c loss weighting (`end_downw=0.80, mid_upw=1.35, close_upw=0.0`):

  - C0: O28C Baseline   (C=48, PW=96,  4B, SE2, 4phPol, no ValFiLM, INT8 PW)     -> 63,760 B (61.3K p)
  - C1: O28C+ Full      (C=48, PW=96,  4B, SE4, 6phPol, ValFiLM,    INT8 PW)     -> 64,992 B (62.4K p)
  - C2: O29b-row+SE6    (C=48, PW=96,  6B, SE6, 6phPol, ValFiLM, LSQ-INT4 PW)    -> 59,280 B (83.3K p)
  - C3: O29e-row        (C=48, PW=112, 6B, SE4, 6phPol, ValFiLM, LSQ-INT4 PW)    -> 63,136 B (91.7K p)

Key INT4 QAT Innovation (0 extra bytes / 0 extra kernel ops):
  - `PW1/PW2` use Per-Row Symmetric INT4 (`[-7..+7]`) with a learnable per-row clip ratio
    `clip_frac = 0.50 + 0.55 * sigmoid(clip_logit)` (init 0.85) + LSQ-scaled STE gradient.
  - At export, `sc_f16 = fp16(amax * clip_frac / 7.0)` folds 100% into the single per-row FP16 scale!
  - All other tensors (Pat/Stem/DW/Axial/SE/Pol/Val/f0) stay in Per-Row FP16-scaled INT8 (`0` shock).
"""

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/bench")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v2")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v3")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v4")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v5")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v6")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v9")

from train_v2 import load_corpus, build_exact_canon_tables
from train_v3 import build_d4_orbit_map, build_edge_mask, build_extra_global_masks
from train_h13 import apply_d4, invert_d4_pol
from train_h21_softq import load_softq_corpus, VAL500_NPZ
from screen_v7g_vs_v7b import (
    load_v6train, _as_qat_tensor,
    REC_IS_D10, REC_IS_D9, REC_IS_DEEP, REC_EG_OK,
)
from train_v17_export import build_d43_diag_adj_matrices
from train_v19_vonly_export import PAT8_SQS_18, PAT7_SQS_4
from train_v24_export import phase_buckets_6_v24_torch, phase_buckets_4_v24_torch
from train_v25_swar_export import prep_gpu_v25, MP2SOptimizer
from screen_v28_int8_double import q8_per_row_ste_soft, evaluate_v28

REPO = "/home/matt/Work/othello-sram-gpu"
V38_SQ_CORPORA = ",".join([
    f"{REPO}/data/corpus_v7_s7_mcts_d14_softq.bin",
    f"{REPO}/data/corpus_v9_mcts_d14_softq.bin",
    f"{REPO}/results/v9_p2/corpus_v33_dagger_l20_softq.bin",
    f"{REPO}/results/v9_p2/corpus_v33_exact24_softq.bin",
    f"{REPO}/results/v9_p2/corpus_v35_dagger_l20_sq_colab1.bin",
    f"{REPO}/results/v9_p2/corpus_v35_dagger_l20_sq_colab2.bin",
    f"{REPO}/results/v9_p2/corpus_v35_dagger_l20_sq_local.bin",
    f"{REPO}/results/v9_p2/corpus_v36_mcts32k_emp21_30_softq.bin",
    f"{REPO}/results/v9_p2/corpus_v36_adv800_l20_sq_local.bin",
    f"{REPO}/results/v9_p2/corpus_v37_mcts32k_emp21_32_softq.bin",
    f"{REPO}/results/v9_p2/corpus_v37_adv800_l20_sq_colab1.bin",
    f"{REPO}/results/v9_p2/corpus_v37_adv800_l20_sq_colab2.bin",
    f"{REPO}/results/v9_p2/corpus_v37_adv800_l20_sq_local.bin",
    f"{REPO}/results/v9_p2/corpus_v38_mcts32k_emp25_44_softq.bin",
    f"{REPO}/results/v9_p2/corpus_v38_adv800_l20_sq_colab1.bin",
    f"{REPO}/results/v9_p2/corpus_v38_adv800_l20_sq_colab2.bin",
    f"{REPO}/results/v9_p2/corpus_v38_adv800_l20_sq_local.bin",
])


def q4_per_row_lsq_ste_soft(w: torch.Tensor, clip_logit: torch.Tensor, qt: torch.Tensor) -> torch.Tensor:
    """Per-Row Symmetric INT4 ([-7..+7]) with Learnable Per-Row Clip Ratio + FP16 Scale STE.
    Folds 100% into a single per-row FP16 scale at export (0 extra bytes, 0 inner-loop scales)."""
    wf = w.float()
    amax = wf.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    # Learnable clip ratio in [0.50, 1.05], initialized around ~0.85 via clip_logit=0.56
    clip_frac = 0.50 + 0.55 * torch.sigmoid(clip_logit.float()).unsqueeze(1)
    # LSQ-style gradient scale for clip_frac
    g_scale = 1.0 / math.sqrt(float(wf.shape[1]) * 7.0)
    clip_frac_lsq = clip_frac.detach() + (clip_frac - clip_frac.detach()) * g_scale
    sc_cont = (amax * clip_frac_lsq / 7.0).clamp_min(1e-6)
    # Round scale to exact FP16 with STE
    sc_fp16 = sc_cont.to(torch.float16).float().clamp_min(1e-6)
    sc = sc_cont + (sc_fp16 - sc_cont).detach()
    # Symmetric [-7..+7] STE quantization (gradient flows to both w and sc!)
    w_scaled = wf / sc
    q_int = torch.clamp(torch.round(w_scaled), -7.0, 7.0)
    q_ste = w_scaled + (q_int - w_scaled).detach()
    qf = q_ste * sc
    out = wf + qt.to(wf.dtype) * (qf - wf)
    return out.to(w.dtype)


class V29AxialDiagBlock(nn.Module):
    """Exact D4-3 DW3x3 + Row/Col + Global + Diagonal Axial block with INT8 or LSQ-INT4 PW1/PW2."""
    def __init__(self, C: int, pw_h: int, pw_bits: int = 8):
        super().__init__()
        self.C = C
        self.pw_h = pw_h
        self.pw_bits = pw_bits
        self.dw_w   = nn.Parameter(torch.randn(C, 3) * 0.25)
        self.ax_w   = nn.Parameter(torch.zeros(3, C))
        self.dw_b   = nn.Parameter(torch.zeros(C))
        self.ph_w   = nn.Parameter(torch.zeros(2, C))
        self.film_g = nn.Parameter(torch.zeros(2, C))
        self.pw1_w  = nn.Parameter(torch.randn(pw_h, C) * math.sqrt(2.0 / C))
        self.pw1_b  = nn.Parameter(torch.zeros(pw_h))
        self.pw2_w  = nn.Parameter(torch.randn(C, pw_h) * math.sqrt(1.0 / pw_h) * 0.45)
        self.pw2_b  = nn.Parameter(torch.zeros(C))
        if pw_bits == 4:
            # sigmoid(0.56) ~ 0.636 -> clip_frac = 0.50 + 0.55*0.636 = 0.85
            self.pw1_clip_logit = nn.Parameter(torch.full((pw_h,), 0.56))
            self.pw2_clip_logit = nn.Parameter(torch.full((C,), 0.56))
        else:
            self.pw1_clip_logit = None
            self.pw2_clip_logit = None

    def forward(self, x: torch.Tensor, ph: torch.Tensor, ph2: torch.Tensor,
                M4_flat: torch.Tensor, g_ctx: torch.Tensor,
                rms_g_t: torch.Tensor, tick_g_t: torch.Tensor, tick_b_t: torch.Tensor,
                se_w1: torch.Tensor | None, se_w2: torch.Tensor | None,
                qt: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]; C = self.C
        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        xn = x * inv * q8_per_row_ste_soft(rms_g_t, qt).view(1, 1, C)

        dw_w = q8_per_row_ste_soft(self.dw_w, qt)
        ax_w = q8_per_row_ste_soft(self.ax_w, qt)
        w4 = torch.cat([dw_w, ax_w[2:3].t()], dim=1)
        W64 = torch.matmul(w4.to(xn.dtype), M4_flat.to(xn.dtype)).reshape(C, 64, 64)
        dw_diag_out = torch.bmm(xn.permute(2, 0, 1), W64).permute(1, 2, 0)

        xn8 = xn.view(B, 8, 8, C)
        rs = xn8.sum(dim=2, keepdim=True) * 0.125
        cs = xn8.sum(dim=1, keepdim=True) * 0.125
        gm = xn8.mean(dim=(1, 2))
        ax_out = ((rs + cs) * ax_w[0].view(1, 1, 1, C) + gm.view(B, 1, 1, C) * ax_w[1].view(1, 1, 1, C)).reshape(B, 64, C)

        pre = dw_diag_out + ax_out + q8_per_row_ste_soft(self.dw_b, qt).view(1, 1, C)
        fg = q8_per_row_ste_soft(self.film_g, qt)
        pw = q8_per_row_ste_soft(self.ph_w, qt)
        tg = q8_per_row_ste_soft(tick_g_t, qt)
        tb = q8_per_row_ste_soft(tick_b_t, qt)
        gamma = (1.0 + ph.unsqueeze(1) * fg[0] + ph2.unsqueeze(1) * fg[1] + tg.unsqueeze(0)).unsqueeze(1)
        beta  = (ph.unsqueeze(1) * pw[0] + ph2.unsqueeze(1) * pw[1] + tb.unsqueeze(0)).unsqueeze(1)
        h = F.hardswish(pre * gamma + beta)

        if self.pw_bits == 4:
            pw1_q = q4_per_row_lsq_ste_soft(self.pw1_w, self.pw1_clip_logit, qt)
            pw2_q = q4_per_row_lsq_ste_soft(self.pw2_w, self.pw2_clip_logit, qt)
        else:
            pw1_q = q8_per_row_ste_soft(self.pw1_w, qt)
            pw2_q = q8_per_row_ste_soft(self.pw2_w, qt)

        h = F.hardswish(F.linear(h, pw1_q, q8_per_row_ste_soft(self.pw1_b, qt)))
        y = F.linear(h, pw2_q, q8_per_row_ste_soft(self.pw2_b, qt))
        if se_w1 is not None and se_w2 is not None:
            ym = y.mean(dim=1)
            se_in = torch.cat([ym, ph.unsqueeze(1), ph2.unsqueeze(1), g_ctx], dim=1)
            sh = F.hardswish(F.linear(se_in, q8_per_row_ste_soft(se_w1, qt)))
            gate = torch.sigmoid(F.linear(sh, q8_per_row_ste_soft(se_w2, qt))).unsqueeze(1)
            y = y * (2.0 * gate)
        return x + y


V29_CONFIGS = {
    "C0": dict(name="O28C-Base-INT8",  C=48, pw_h=96,  n_ticks=4, n_se=2, pol_pb=4, val_film=False, pw_bits=8, expected_bytes=63760),
    "C1": dict(name="O28C+-Full-INT8", C=48, pw_h=96,  n_ticks=4, n_se=4, pol_pb=6, val_film=True,  pw_bits=8, expected_bytes=64992),
    "C2": dict(name="O29b-6B-SE6-Q4",  C=48, pw_h=96,  n_ticks=6, n_se=6, pol_pb=6, val_film=True,  pw_bits=4, expected_bytes=59280),
    "C3": dict(name="O29e-6B-112-Q4",  C=48, pw_h=112, n_ticks=6, n_se=4, pol_pb=6, val_film=True,  pw_bits=4, expected_bytes=63136),
}


class Aoi64V29Mixed(nn.Module):
    """Unified C=48 O28C / O28C+ / O29-INT4 architecture strictly <= 65,331 B CU-LDS."""
    def __init__(self, C: int, pw_h: int, n_ticks: int, n_se: int,
                 pol_pb: int = 4, val_film: bool = False, pw_bits: int = 8):
        super().__init__()
        self.C = C
        self.PW_H = pw_h
        self.N_TICKS = n_ticks
        self.N_PAT_PH = 1
        self.POL_H = 32
        self.POL_PB = pol_pb
        self.VAL_H = 32
        self.VAL_FILM = val_film
        self.PW_BITS = pw_bits
        self.N_PB = 6
        self.PAT_FAMS = 5
        self.VAL_IN = 3 * C + 33
        self.ORBITS = 10
        self.G_CTX = 6
        self.SE_R = 4
        self.N_SE = n_se
        self.SE_IN = C + 8
        self.F0_DIM = 12

        self.pat_c24  = nn.Parameter(torch.randn(1, 3280) * 0.02)
        self.pat_edge = nn.Parameter(torch.randn(1, 1640) * 0.02)
        self.pat_row2 = nn.Parameter(torch.randn(1, 1640) * 0.02)
        self.pat_d8   = nn.Parameter(torch.randn(1, 1640) * 0.02)
        self.pat_d7   = nn.Parameter(torch.randn(1, 560)  * 0.02)

        self.stem_w     = nn.Parameter(torch.randn(C, 16) * math.sqrt(2.0 / 16))
        self.stem_pat_g = nn.Parameter(torch.randn(C) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(self.ORBITS, C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, C))
        self.stem_q_g   = nn.Parameter(torch.randn(2, C) * 0.15)
        self.glob_w     = nn.Parameter(torch.randn(self.G_CTX, 32) * math.sqrt(2.0 / 32))

        self.tick_rms_g = nn.Parameter(torch.ones(n_ticks, C))
        self.tick_g     = nn.Parameter(torch.zeros(n_ticks, C))
        self.tick_b     = nn.Parameter(torch.zeros(n_ticks, C))
        self.mid_pos_b  = nn.Parameter(torch.zeros(2, self.ORBITS, C))

        self.blocks = nn.ModuleList([V29AxialDiagBlock(C, pw_h, pw_bits=pw_bits) for _ in range(n_ticks)])
        self.se_w1 = nn.ParameterList([
            nn.Parameter(torch.randn(self.SE_R, self.SE_IN) * math.sqrt(2.0 / self.SE_IN))
            for _ in range(n_se)
        ])
        self.se_w2 = nn.ParameterList([
            nn.Parameter(torch.zeros(C, self.SE_R))
            for _ in range(n_se)
        ])
        self.final_rms_g = nn.Parameter(torch.ones(C))

        self.pol_w1      = nn.Parameter(torch.randn(self.POL_H, C) * math.sqrt(2.0 / C))
        self.pol_pos_b1  = nn.Parameter(torch.zeros(2, self.ORBITS, self.POL_H))
        self.pol_ph_w1   = nn.Parameter(torch.zeros(2, self.POL_H))
        self.pol_film_g1 = nn.Parameter(torch.zeros(2, self.POL_H))
        self.pol_xm_w1   = nn.Parameter(torch.randn(2, C) * math.sqrt(2.0 / C))
        self.pol_ctx_w2  = nn.Parameter(torch.zeros(self.POL_H, 8))
        self.pol_w2      = nn.Parameter(torch.randn(pol_pb, self.POL_H) * math.sqrt(1.0 / self.POL_H))
        self.pol_b2      = nn.Parameter(torch.zeros(pol_pb))

        self.val_skip = nn.Parameter(torch.zeros(self.N_PB, self.PAT_FAMS))
        self.val_w1   = nn.Parameter(torch.randn(self.VAL_H, self.VAL_IN) * math.sqrt(2.0 / self.VAL_IN))
        self.val_b1   = nn.Parameter(torch.zeros(self.VAL_H))
        if val_film:
            self.val_film_g = nn.Parameter(torch.zeros(2, self.VAL_H))
            self.val_ph_b   = nn.Parameter(torch.zeros(2, self.VAL_H))
        else:
            self.val_film_g = None
            self.val_ph_b   = None
        self.val_w2   = nn.Parameter(torch.randn(self.N_PB, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.val_b2   = nn.Parameter(torch.zeros(self.N_PB))
        self.win_w2   = nn.Parameter(torch.randn(self.N_PB, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.win_b2   = nn.Parameter(torch.zeros(self.N_PB))

        self.f0_lo = nn.Parameter(torch.zeros(self.F0_DIM), requires_grad=True)
        self.f0_hi = nn.Parameter(torch.zeros(self.F0_DIM), requires_grad=True)
        self.aux_eg_lo = nn.Parameter(torch.zeros(12))
        self.aux_eg_hi = nn.Parameter(torch.zeros(12))

        (lc, sc), (lp8, sp8), (lp7, sp7) = build_exact_canon_tables()
        self.register_buffer("lut_c24", torch.from_numpy(lc));  self.register_buffer("sgn_c24", torch.from_numpy(sc))
        self.register_buffer("lut_p8",  torch.from_numpy(lp8)); self.register_buffer("sgn_p8",  torch.from_numpy(sp8))
        self.register_buffer("lut_p7",  torch.from_numpy(lp7)); self.register_buffer("sgn_p7",  torch.from_numpy(sp7))
        self.register_buffer("pat8_sqs", torch.tensor(PAT8_SQS_18, dtype=torch.long))
        self.register_buffer("pat7_sqs", torch.tensor(PAT7_SQS_4,  dtype=torch.long))
        p8 = [3 ** (7 - k) for k in range(8)]
        p7 = [3 ** (6 - k) for k in range(7)]
        self.register_buffer("pat8_pows", torch.tensor([p8] * 18, dtype=torch.long))
        self.register_buffer("pat7_pows", torch.tensor([p7] * 4,  dtype=torch.long))
        self.register_buffer("sq_q", torch.tensor([((sq // 8 >= 4) * 2 + (sq % 8 >= 4)) for sq in range(64)], dtype=torch.long))
        self.register_buffer("orbit_map64", build_d4_orbit_map().reshape(64))
        self.register_buffer("edge_mask64", build_edge_mask().reshape(1, 64, 1))
        self.register_buffer("M4_flat", build_d43_diag_adj_matrices())

    def exact_lds_byte_size(self):
        """Exact 8B-WMMA / 16B-total aligned LDS byte count matching model_spec_v28.hpp rules."""
        def align8(x): return ((x + 7) // 8) * 8
        def align16(x): return ((x + 15) // 16) * 16

        entries = [
            (self.pat_c24, 8, False, False), (self.pat_edge, 8, False, False),
            (self.pat_row2, 8, False, False), (self.pat_d8, 8, False, False), (self.pat_d7, 8, False, False),
            (self.stem_w, 8, True, False), (self.stem_pat_g, 8, False, False),
            (self.stem_pos_b, 8, False, False), (self.stem_ph_w, 8, False, False), (self.stem_q_g, 8, False, False),
            (self.glob_w, 8, True, False),
            (self.tick_rms_g, 8, False, False), (self.tick_g, 8, False, False),
            (self.tick_b, 8, False, False), (self.mid_pos_b, 8, False, False),
        ]
        for blk in self.blocks:
            entries.extend([
                (blk.dw_w, 8, True, False), (blk.ax_w, 8, False, False), (blk.dw_b, 8, False, False),
                (blk.ph_w, 8, False, False), (blk.film_g, 8, False, False),
                (blk.pw1_w, blk.pw_bits, True, False), (blk.pw1_b, 8, False, False),
                (blk.pw2_w, blk.pw_bits, True, False), (blk.pw2_b, 8, False, True),
            ])
        for s in range(self.N_SE):
            entries.extend([(self.se_w1[s], 8, False, False), (self.se_w2[s], 8, False, False)])
        entries.extend([
            (self.final_rms_g, 8, False, False),
            (self.pol_w1, 8, True, False), (self.pol_pos_b1, 8, False, False),
            (self.pol_ph_w1, 8, False, False), (self.pol_film_g1, 8, False, False),
            (self.pol_xm_w1, 8, False, False), (self.pol_ctx_w2, 8, True, False),
            (self.pol_w2, 8, False, False), (self.pol_b2, 8, False, False),
            (self.val_skip, 8, False, False), (self.val_w1, 8, False, False), (self.val_b1, 8, False, False),
        ])
        if self.VAL_FILM:
            entries.extend([(self.val_film_g, 8, False, False), (self.val_ph_b, 8, False, False)])
        entries.extend([
            (self.val_w2, 8, False, False), (self.val_b2, 8, False, False),
            (self.win_w2, 8, False, False), (self.win_b2, 8, False, False),
            (self.f0_lo, 8, False, False), (self.f0_hi, 8, False, False),
        ])

        n_params = sum(t.numel() for t, _, _, _ in entries)
        n_scales = 0
        for t, _, _, _ in entries:
            if t.ndim == 2:
                n_scales += t.shape[0]
            elif t.ndim == 3:
                n_scales += t.shape[0] * t.shape[1]
            else:
                n_scales += 1

        cur = align16(64 + n_scales * 2)
        for t, bits, a_pre, a_post in entries:
            if a_pre:
                cur = align8(cur)
            nb = t.numel() if bits == 8 else (t.numel() // 2)
            cur += nb
            if a_post:
                cur = align8(cur)
        tot = align16(cur)
        return tot, n_params, n_scales

    def compute_pat_sums(self, swar16: torch.Tensor, empties: torch.Tensor, qt: torch.Tensor):
        B = swar16.shape[0]; dev = swar16.device; dt = swar16.dtype
        trits = (swar16[:, 0].reshape(B, 64) > 0.5).long() + 2 * (swar16[:, 1].reshape(B, 64) > 0.5).long()
        raw8 = (trits[:, self.pat8_sqs] * self.pat8_pows.unsqueeze(0)).sum(dim=-1)
        raw7 = (trits[:, self.pat7_sqs] * self.pat7_pows.unsqueeze(0)).sum(dim=-1)
        z1 = torch.zeros(1, device=dev, dtype=dt)

        def lk1(tbl_2d, lut, sgn, r):
            t_q = q8_per_row_ste_soft(tbl_2d[0], qt).to(dt)
            return torch.cat([z1, t_q])[lut[r]] * sgn[r].to(dt)

        v_c24  = lk1(self.pat_c24,  self.lut_c24, self.sgn_c24, raw8[:, 0:8])
        v_edge = lk1(self.pat_edge, self.lut_p8,  self.sgn_p8,  raw8[:, 8:12])
        v_row2 = lk1(self.pat_row2, self.lut_p8,  self.sgn_p8,  raw8[:, 12:16])
        v_d8   = lk1(self.pat_d8,   self.lut_p8,  self.sgn_p8,  raw8[:, 16:18])
        v_d7   = lk1(self.pat_d7,   self.lut_p7,  self.sgn_p7,  raw7[:, 0:4])
        q24_h, q24_v = v_c24[:, 0:4], v_c24[:, 4:8]
        q24_sum = q24_h + q24_v
        q24_max = torch.maximum(q24_h, q24_v)
        p_sums = torch.stack([
            q24_sum.sum(1), v_edge.sum(1), v_row2.sum(1), v_d8.sum(1), v_d7.sum(1)
        ], dim=1)
        return p_sums, q24_sum, q24_max

    def forward(self, swar16: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, eg7: torch.Tensor, qat=False):
        B = swar16.shape[0]; C = self.C
        qt = _as_qat_tensor(qat, swar16.device)
        p_sums, q_ch14, q_ch15 = self.compute_pat_sums(swar16, empties, qt)
        pat_tot = p_sums.sum(dim=1)
        ph = glob24[:, 1]
        ph2 = ph * ph

        c24s_max = q_ch14.amax(dim=1, keepdim=True)
        c24s_min = q_ch14.amin(dim=1, keepdim=True)
        c24m_max = q_ch15.amax(dim=1, keepdim=True)
        c24m_min = q_ch15.amin(dim=1, keepdim=True)

        aux32 = torch.cat([glob24, p_sums, c24s_max, c24s_min, ph2.unsqueeze(1)], dim=1)
        g_ctx = torch.tanh(F.linear(aux32, q8_per_row_ste_soft(self.glob_w, qt)))

        pl16_cl = swar16.reshape(B, 16, 64).permute(0, 2, 1)
        sqg = q8_per_row_ste_soft(self.stem_q_g, qt)
        q14_sq = q_ch14[:, self.sq_q].unsqueeze(2)
        q15_sq = q_ch15[:, self.sq_q].unsqueeze(2)

        x = F.linear(pl16_cl, q8_per_row_ste_soft(self.stem_w, qt))
        x = x + pat_tot.view(B, 1, 1) * q8_per_row_ste_soft(self.stem_pat_g, qt).view(1, 1, C)
        x = x + q14_sq * sqg[0].view(1, 1, C) + q15_sq * sqg[1].view(1, 1, C)
        x = x + q8_per_row_ste_soft(self.stem_pos_b, qt)[self.orbit_map64].unsqueeze(0)
        sph = q8_per_row_ste_soft(self.stem_ph_w, qt)
        x = x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, 1, C)
        x = F.hardswish(x)

        mpb = q8_per_row_ste_soft(self.mid_pos_b, qt)
        mid_tick = (self.N_TICKS // 2) - 1
        se_start = self.N_TICKS - self.N_SE
        for t_idx in range(self.N_TICKS):
            se1 = self.se_w1[t_idx - se_start] if t_idx >= se_start else None
            se2 = self.se_w2[t_idx - se_start] if t_idx >= se_start else None
            x = self.blocks[t_idx](
                x, ph, ph2, self.M4_flat, g_ctx,
                self.tick_rms_g[t_idx], self.tick_g[t_idx], self.tick_b[t_idx],
                se1, se2, qt
            )
            if t_idx == mid_tick:
                x = x + mpb[0][self.orbit_map64].unsqueeze(0) + ph.view(B, 1, 1) * mpb[1][self.orbit_map64].unsqueeze(0)

        inv_f = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        xf = x * inv_f * q8_per_row_ste_soft(self.final_rms_g, qt).view(1, 1, C)

        xm  = xf.mean(dim=1)
        xem = (xf * self.edge_mask64).sum(dim=1) * (1.0 / 28.0)
        xmx = xf.amax(dim=1)

        pb6 = phase_buckets_6_v24_torch(empties)
        if self.POL_PB == 6:
            pb_pol = pb6
            w_early = (pb6[:, 0] + pb6[:, 1] + pb6[:, 2]).view(B, 1, 1)
            w_late  = (pb6[:, 3] + pb6[:, 4] + pb6[:, 5]).view(B, 1, 1)
        else:
            pb_pol = phase_buckets_4_v24_torch(empties)
            w_early = (pb_pol[:, 0] + pb_pol[:, 1]).view(B, 1, 1)
            w_late  = (pb_pol[:, 2] + pb_pol[:, 3]).view(B, 1, 1)

        p1 = F.linear(xf, q8_per_row_ste_soft(self.pol_w1, qt))
        pfg = q8_per_row_ste_soft(self.pol_film_g1, qt)
        pph = q8_per_row_ste_soft(self.pol_ph_w1, qt)
        ppb = q8_per_row_ste_soft(self.pol_pos_b1, qt)
        gp = (1.0 + ph.unsqueeze(1) * pfg[0] + ph2.unsqueeze(1) * pfg[1]).unsqueeze(1)
        bp = (ph.unsqueeze(1) * pph[0] + ph2.unsqueeze(1) * pph[1]).unsqueeze(1)
        bp = bp + w_early * ppb[0][self.orbit_map64].unsqueeze(0) + w_late * ppb[1][self.orbit_map64].unsqueeze(0)
        phid = F.hardswish(p1 * gp + bp)

        s_pol = torch.tanh(F.linear(xm, q8_per_row_ste_soft(self.pol_xm_w1, qt)))
        pw2_eff = torch.matmul(pb_pol, q8_per_row_ste_soft(self.pol_w2, qt)) + F.linear(
            torch.cat([s_pol, g_ctx], dim=1), q8_per_row_ste_soft(self.pol_ctx_w2, qt)
        )
        pb2_eff = (pb_pol * q8_per_row_ste_soft(self.pol_b2, qt).unsqueeze(0)).sum(dim=1, keepdim=True)
        pol_logits = (phid * pw2_eff.unsqueeze(1)).sum(dim=-1) + pb2_eff

        gl33 = torch.cat([glob24, p_sums, c24s_max, c24s_min, c24m_max, c24m_min], dim=1)
        vin = torch.cat([xm, xem, xmx, gl33], dim=1)
        vpre = F.linear(vin, q8_per_row_ste_soft(self.val_w1, qt), q8_per_row_ste_soft(self.val_b1, qt))
        if self.VAL_FILM:
            vfg = q8_per_row_ste_soft(self.val_film_g, qt)
            vpb = q8_per_row_ste_soft(self.val_ph_b, qt)
            vg = 1.0 + ph.unsqueeze(1) * vfg[0] + ph2.unsqueeze(1) * vfg[1]
            vb_ph = ph.unsqueeze(1) * vpb[0] + ph2.unsqueeze(1) * vpb[1]
            vpre = vpre * vg + vb_ph
        vh = F.hardswish(vpre)
        vb = F.linear(vh, q8_per_row_ste_soft(self.val_w2, qt), q8_per_row_ste_soft(self.val_b2, qt))
        vsk = F.linear(p_sums, q8_per_row_ste_soft(self.val_skip, qt))
        wb = F.linear(vh, q8_per_row_ste_soft(self.win_w2, qt), q8_per_row_ste_soft(self.win_b2, qt))
        vv_delta = ((vb + vsk) * pb6).sum(dim=1)
        win_out = (wb * pb6).sum(dim=1)

        eg12 = torch.cat([p_sums, eg7], dim=1)
        t_f0 = torch.clamp((empties - 14.0) * (1.0 / 28.0), 0.0, 1.0)
        f0 = (1.0 - t_f0) * (eg12 @ q8_per_row_ste_soft(self.f0_lo, qt)) + t_f0 * (eg12 @ q8_per_row_ste_soft(self.f0_hi, qt))
        val_out = 64.0 * torch.tanh(f0 * (1.0 / 64.0) + vv_delta)

        t_eg = torch.clamp((empties - 10.0) * (1.0 / 16.0), 0.0, 1.0)
        aux_eg = (1.0 - t_eg) * (eg12 @ self.aux_eg_lo) + t_eg * (eg12 @ self.aux_eg_hi)
        return val_out, win_out, pol_logits, aux_eg


def cpu_self_test():
    """Zero-GPU exact byte-size, scale-count, and 8-way D4 equivariance verification for C0..C3."""
    raw = load_corpus(f"{REPO}/data/val_d18.bin")
    sub = {k: v[:8] for k, v in raw.items()}
    masks = build_extra_global_masks(torch.device("cpu"))
    d = prep_gpu_v25(sub, sub["P"], sub["O"], torch.device("cpu"), masks)
    sw0 = d["swar16"].float(); gl0 = d["glob"]; em0 = d["empties"]; eg0 = d["eg7"]

    for key, cfg in V29_CONFIGS.items():
        torch.manual_seed(2900 + int(key[1]))
        m = Aoi64V29Mixed(cfg["C"], cfg["pw_h"], cfg["n_ticks"], cfg["n_se"],
                          pol_pb=cfg["pol_pb"], val_film=cfg["val_film"], pw_bits=cfg["pw_bits"]).eval()
        with torch.no_grad():
            for _, p in m.named_parameters():
                if p.abs().max() < 1e-6:
                    p.normal_(0.0, 0.05)
        tot_b, n_par, n_sc = m.exact_lds_byte_size()
        assert tot_b == cfg["expected_bytes"], f"{key} byte mismatch: {tot_b} != {cfg['expected_bytes']}"
        assert tot_b <= 65331 and (tot_b % 16 == 0), f"{key} size violation: {tot_b}"
        with torch.no_grad():
            v0, w0, p0, _ = m(sw0, gl0, em0, eg0, qat=True)
            dv = dw = dp = 0.0
            for sy in range(1, 8):
                vs, ws, ps, _ = m(apply_d4(sw0, sy), gl0, em0, eg0, qat=True)
                ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
                dv = max(dv, float((v0 - vs).abs().max()))
                dw = max(dw, float((w0 - ws).abs().max()))
                dp = max(dp, float((p0 - ps_inv).abs().max()))
            assert dv < 1e-4 and dw < 1e-4 and dp < 1e-4, f"{key} D4 FAIL dv={dv} dw={dw} dp={dp}"
        print(
            f"[CPU SELF-TEST PASS] {key} ({cfg['name']:15s}) | params={n_par:6,d} | sc={n_sc:4d} | "
            f"bytes={tot_b:,d} B ({tot_b/1024:.3f} KiB, headroom={65331-tot_b:+d} B) | "
            f"D4(QAT=1) dv={dv:.2e} dw={dw:.2e} dp={dp:.2e}",
            flush=True,
        )


def run_candidate(key: str, cfg: dict, args, tr: dict, sq_data: dict, va18: dict, va500: dict, device: torch.device):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = Aoi64V29Mixed(
        cfg["C"], cfg["pw_h"], cfg["n_ticks"], cfg["n_se"],
        pol_pb=cfg["pol_pb"], val_film=cfg["val_film"], pw_bits=cfg["pw_bits"],
    ).to(device)
    tot_b, n_par, n_sc = model.exact_lds_byte_size()
    assert tot_b <= 65331 and (tot_b % 16 == 0)

    ema_model = copy.deepcopy(model)
    train_fn = torch.compile(model)
    qat_zero = torch.tensor(0.0, device=device, dtype=torch.float32)
    qat_one  = torch.tensor(1.0, device=device, dtype=torch.float32)

    mp2s_params, pat_params, f0_params, clip_params, oth_params = [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("pat_"):
            pat_params.append(p)
        elif n.startswith("f0_"):
            f0_params.append(p)
        elif n.endswith("_clip_logit"):
            clip_params.append(p)
        elif (n == "stem_w") or (n.startswith("blocks.") and (n.endswith(".pw1_w") or n.endswith(".pw2_w"))):
            mp2s_params.append(p)
        else:
            oth_params.append(p)

    opt_mp2s = MP2SOptimizer(mp2s_params, lr=args.lr * args.mp2s_lr_mult, momentum=0.92, weight_decay=args.oth_wd, eps=1e-3, ns_iters=10)
    adam_groups = [
        {"params": oth_params, "lr": args.lr,        "weight_decay": args.oth_wd},
        {"params": pat_params, "lr": args.lr * 1.25, "weight_decay": args.pat_wd},
        {"params": f0_params,  "lr": args.lr * 0.20, "weight_decay": 1.0e-3},
    ]
    if clip_params:
        adam_groups.append({"params": clip_params, "lr": args.lr * 0.50, "weight_decay": 0.0})
    opt_adam = torch.optim.AdamW(adam_groups, betas=(0.9, 0.98))

    N_all = tr["N"]
    spe = max(1, N_all // args.bs)
    n_drop = spe * args.bs
    total_steps = args.epochs * spe
    min_lr_frac = 8.0e-5 / args.lr
    w_steps = max(30, int(0.06 * total_steps))
    cool_start = int((0.06 + args.wsd_stable_frac) * total_steps)

    def lr_lam(step: int) -> float:
        if step < w_steps:
            return float(step + 1) / float(w_steps)
        if step < cool_start:
            return 1.0
        q = min(1.0, max(0.0, float(step - cool_start) / float(max(1, total_steps - cool_start))))
        return min_lr_frac + (1.0 - min_lr_frac) * (1.0 - math.sqrt(q))

    sched_mp2s = torch.optim.lr_scheduler.LambdaLR(opt_mp2s, lr_lam)
    sched_adam = torch.optim.lr_scheduler.LambdaLR(opt_adam, lr_lam)

    print(
        f"\n=== [{key} {cfg['name']}] params={n_par:,} scales={n_sc} bytes={tot_b:,} B ({tot_b/1024:.3f} KiB) | "
        f"pw_bits={cfg['pw_bits']} ep={args.epochs} QAT>={args.qat_start} ===",
        flush=True,
    )

    T_kl = 1.25; T_kl2 = T_kl * T_kl
    best_sel = 1e9; best_state = None; best_ep = 0; gstep = 0
    t_loop = time.time()

    def aug_d4_batch(sw, mv=None, q_mat=None, tp=None):
        sym = torch.randint(0, 8, (sw.shape[0],), device=device)
        mt, mv_f, mh = (sym & 4) != 0, (sym & 2) != 0, (sym & 1) != 0
        sw = torch.where(mt[:, None, None, None], sw.transpose(2, 3), sw)
        sw = torch.where(mv_f[:, None, None, None], sw.flip(2), sw)
        sw = torch.where(mh[:, None, None, None], sw.flip(3), sw)
        mv_aug = None
        if mv is not None:
            r, c = mv // 8, mv % 8
            r, c = torch.where(mt, c, r), torch.where(mt, r, c)
            r = torch.where(mv_f, 7 - r, r); c = torch.where(mh, 7 - c, c)
            mv_aug = r * 8 + c
        q_flat = None
        if q_mat is not None:
            q_mat = torch.where(mt[:, None, None], q_mat.transpose(1, 2), q_mat)
            q_mat = torch.where(mv_f[:, None, None], q_mat.flip(1), q_mat)
            q_mat = torch.where(mh[:, None, None], q_mat.flip(2), q_mat)
            q_flat = q_mat.reshape(-1, 64)
        tp_flat = None
        if tp is not None:
            tp = torch.where(mt[:, None, None], tp.transpose(1, 2), tp)
            tp = torch.where(mv_f[:, None, None], tp.flip(1), tp)
            tp = torch.where(mh[:, None, None], tp.flip(2), tp)
            tp_flat = tp.reshape(-1, 64)
        return sw, mv_aug, q_flat, tp_flat

    for ep in range(1, args.epochs + 1):
        if ep == args.qat_start:
            model.f0_lo.data.copy_(ema_model.f0_lo.data)
            model.f0_hi.data.copy_(ema_model.f0_hi.data)
            model.f0_lo.requires_grad_(False)
            model.f0_hi.requires_grad_(False)

        model.train()
        uq = qat_one if (ep >= args.qat_start) else qat_zero
        perm = torch.randperm(N_all, device=device)[:n_drop]

        for s in range(0, n_drop, args.bs):
            idx = perm[s:s + args.bs]
            sw = tr["swar16"][idx].float(); gl = tr["glob"][idx]; em = tr["empties"][idx]; eg7 = tr["eg7"][idx]
            mv = tr["move"][idx]; yv = tr["value"][idx]
            w_val = tr["w_val"][idx]; w_pol = tr["w_pol"][idx]; w_eg = tr["w_eg"][idx]
            is_d10 = tr["is_d10_sq"][idx]; is_d9 = tr["is_d9_sq"][idx]
            is_deep = tr["is_deep"][idx]; eg_ok = tr["eg_ok"][idx]
            q_mat = tr["q_soft"][idx].float(); tv = tr["t_val"][idx].float()
            tw = tr["t_win"][idx].float(); tp = tr["t_pol"][idx].float()

            sw, mv_aug, q_flat, tp_flat = aug_d4_batch(sw, mv, q_mat, tp)
            Bp = sw.shape[0]
            s_idx = torch.randint(0, sq_data["N"], (args.bs_sq,), device=device)
            ssw = sq_data["swar16"][s_idx].float(); sgl = sq_data["glob"][s_idx]
            sem = sq_data["empties"][s_idx]; seg7 = sq_data["eg7"][s_idx]
            syv = sq_data["value"][s_idx].float(); sq_q = sq_data["q_all"][s_idx].float()
            ssw, _, sq_q_flat, _ = aug_d4_batch(ssw, None, sq_q, None)

            sw_cat = torch.cat([sw, ssw], dim=0); gl_cat = torch.cat([gl, sgl], dim=0)
            em_cat = torch.cat([em, sem], dim=0); eg_cat = torch.cat([eg7, seg7], dim=0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pv_all, wl_all, pol_all, peg_all = train_fn(sw_cat, gl_cat, em_cat, eg_cat, qat=uq)
            pv_all, wl_all, pol_all, peg_all = pv_all.float(), wl_all.float(), pol_all.float(), peg_all.float()

            pred_v = pv_all[:Bp]; win_l = wl_all[:Bp]; pol_l = pol_all[:Bp]; pred_eg = peg_all[:Bp]
            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * w_val).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * w_val).mean()
            loss_vw_cons = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(pred_v.detach() * 0.25), reduction="none") * w_val).mean() * 0.08
            loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * w_val * tr["t_val_w"][idx]).mean()
            loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * w_val * 0.22).mean()
            eg_m = ((em >= 10.0) & (em <= 26.0) & eg_ok).float()
            loss_eg = (F.smooth_l1_loss(pred_eg, yv, beta=2.0, reduction="none") * w_eg * eg_m).sum() / (eg_m.sum() + 1e-6)

            legal_m = sw[:, 2].reshape(-1, 64) > 0.5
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
            reg_loss = (F.smooth_l1_loss(pol_l - pol_opt, adv.clamp(-16.0, 0.0) * 0.5, beta=1.0, reduction="none") * q_valid.float()).sum(dim=1) / q_valid.float().sum(dim=1).clamp_min(1.0)

            ce_raw = F.cross_entropy(ml, mv_aug, reduction="none")
            f_d10 = is_d10.float(); f_d9 = is_d9.float(); f_non = (1.0 - f_d10 - f_d9).clamp_min(0.0)
            pol_per_b = (
                f_d10 * (0.65 * kl_sq18 + 0.25 * reg_loss + 0.95 * kl_kd)
                + f_d9 * (0.15 * kl_sq20 + 1.05 * kl_kd)
                + f_non * (1.05 * kl_kd)
                + is_deep.float() * (0.30 * ce_raw)
            )
            loss = loss_v + loss_kd_v + 1.20 * loss_w + loss_vw_cons + loss_kd_w + args.pol_v9_mult * (pol_per_b * w_pol).mean() + 0.18 * loss_eg

            spv = pv_all[Bp:]; swl = wl_all[Bp:]; spol = pol_all[Bp:]; speg = peg_all[Bp:]
            sleg = ssw[:, 2].reshape(-1, 64) > 0.5
            sq_v = sleg & (sq_q_flat > -100.0)
            sq_max = sq_q_flat.masked_fill(~sq_v, -1e9).amax(dim=1, keepdim=True)
            sq_adv = (sq_q_flat - sq_max).masked_fill(~sq_v, 0.0)
            sml = spol.masked_fill(~sleg, -1e9)
            slogp = F.log_softmax(sml, dim=1)
            sp_sq20 = F.softmax((sq_adv / 2.0).masked_fill(~sq_v, -1e9), dim=1)
            skl_sq20 = torch.where(sq_v, sp_sq20 * (torch.log(sp_sq20.clamp_min(1e-8)) - slogp), torch.zeros_like(sp_sq20)).sum(dim=1)
            sopt_m = sq_v & (sq_adv >= -1e-4)
            spol_opt = (spol * sopt_m.float()).sum(dim=1, keepdim=True) / sopt_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            sreg = (F.smooth_l1_loss(spol - spol_opt, sq_adv.clamp(-16.0, 0.0) * 0.5, beta=1.0, reduction="none") * sq_v.float()).sum(dim=1) / sq_v.float().sum(dim=1).clamp_min(1.0)
            sloss_v = F.smooth_l1_loss(spv, syv, beta=1.5)
            sy_win = torch.where(syv > 0, torch.ones_like(syv), torch.where(syv < 0, torch.zeros_like(syv), torch.full_like(syv, 0.5)))
            sloss_w = F.binary_cross_entropy_with_logits(swl, sy_win)
            sloss_cons = F.binary_cross_entropy_with_logits(swl, torch.sigmoid(spv.detach() * 0.25)) * 0.08
            seg_m = ((sem >= 10.0) & (sem <= 26.0)).float()
            sloss_eg = (F.smooth_l1_loss(speg, syv, beta=2.0, reduction="none") * seg_m).sum() / (seg_m.sum() + 1e-6)
            loss = loss + args.w_sq * (sloss_v + 1.20 * sloss_w + sloss_cons + 1.10 * skl_sq20.mean() + 0.35 * sreg.mean() + 0.18 * sloss_eg)

            opt_mp2s.zero_grad(set_to_none=True); opt_adam.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt_mp2s.step(); opt_adam.step()
            sched_mp2s.step(); sched_adam.step()
            gstep += 1

            ema_d = min(args.ema_decay, (1.0 + gstep) / (10.0 + gstep))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    if pm.requires_grad:
                        pe.data.mul_(ema_d).add_(pm.data, alpha=1.0 - ema_d)

        if ep in (1, 10, 18, args.qat_start) or (ep >= args.qat_start + 2 and (ep % 2 == 0 or ep == args.epochs)):
            ev = evaluate_v28(ema_model, va18, va500, qat=True)
            mark = ""
            if ep >= args.qat_start + 2 and ev["comp"] < best_sel:
                best_sel = ev["comp"]; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(
                f"  [{key}] ep={ep:2d} ({(time.time()-t_loop)/60:.2f}m) | "
                f"MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} MAE23={ev['mae23']:.3f} Cl27={ev['cl27_mae']:.3f}({ev['cl27_sgn']:.1f}%) | "
                f"Win23={ev['win23']:.2f}% BCE23={ev['bce23']:.4f} T1={ev['t1']:.2f}% T1_23={ev['t1_23']:.2f}% | "
                f"SQ: Opt={ev['opt']:.1f}% T1R={ev['t1r']:.3f} KL1.3={ev['kl13']:.3f} | c={ev['comp']:.4f}{mark}",
                flush=True,
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ev_q = evaluate_v28(ema_model, va18, va500, qat=True)
    ev_f = evaluate_v28(ema_model, va18, va500, qat=False)
    mins = (time.time() - t_loop) / 60.0
    print(
        f"=== [{key} {cfg['name']} RESULT ({tot_b:,} B, {n_par:,} p, {mins:.2f}m, best_ep={best_ep})] ===\n"
        f"  MID={ev_q['mid_r']:.3f} LA={ev_q['la_r']:.3f} MAE23={ev_q['mae23']:.3f} Cl27={ev_q['cl27_mae']:.3f}({ev_q['cl27_sgn']:.1f}%) "
        f"19-22={ev_q['mae_s22']:.3f}({ev_q['sv_s22']:.1f}%)\n"
        f"  Win23={ev_q['win23']:.2f}% BCE23={ev_q['bce23']:.4f} CE23={ev_q['ce23']:.3f} T1={ev_q['t1']:.2f}% T1_23={ev_q['t1_23']:.2f}% | "
        f"SQ: Opt={ev_q['opt']:.1f}% T1R={ev_q['t1r']:.3f} Exp={ev_q['exp']:.3f} KL1.3={ev_q['kl13']:.3f}\n"
        f"  Quant Shock (FP32->Q{cfg['pw_bits']}): dMAE23={ev_q['mae23']-ev_f['mae23']:+.4f}d dMID={ev_q['mid_r']-ev_f['mid_r']:+.4f}d "
        f"dWin23={ev_q['win23']-ev_f['win23']:+.2f}% | comp={ev_q['comp']:.4f}",
        flush=True,
    )
    return dict(key=key, name=cfg["name"], bytes=tot_b, params=n_par, mins=mins, ev_q=ev_q, ev_f=ev_f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-self-test", action="store_true", help="Zero-GPU byte/scale/D4 verification only")
    ap.add_argument("--cands", default="C0,C1,C2,C3", help="Comma-separated candidate keys from C0,C1,C2,C3")
    ap.add_argument("--corpus", default=f"{REPO}/results/v9_p2/v17_train_v38.v6train")
    ap.add_argument("--softq-corpora", default=V38_SQ_CORPORA)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--qat-start", type=int, default=20)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--bs-sq", type=int, default=256)
    ap.add_argument("--w-sq", type=float, default=0.25)
    ap.add_argument("--pol-v9-mult", type=float, default=1.08)
    ap.add_argument("--lr", type=float, default=9.5e-3)
    ap.add_argument("--mp2s-lr-mult", type=float, default=0.40)
    ap.add_argument("--wsd-stable-frac", type=float, default=0.35)
    ap.add_argument("--oth-wd", type=float, default=2.0e-4)
    ap.add_argument("--pat-wd", type=float, default=4.0e-3)
    ap.add_argument("--end-downw", type=float, default=0.80)
    ap.add_argument("--mid-upw", type=float, default=1.35)
    ap.add_argument("--ema-decay", type=float, default=0.9960)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    if args.cpu_self_test:
        cpu_self_test()
        return

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    masks = build_extra_global_masks(device)

    from train_v28_int8_export import load_train_corpus, load_val_tensors
    t0 = time.time()
    tr = load_train_corpus(args.corpus, device, masks)
    em_all = tr["empties"]
    tr["w_eg"] = tr["w_val"].clone()
    m_e1 = em_all <= 14.0
    m_e2 = (em_all > 14.0) & (em_all <= 18.0)
    m_mid = em_all >= 22.0
    tr["w_val"] = torch.where(m_e1, tr["w_val"] * args.end_downw, tr["w_val"])
    tr["w_pol"] = torch.where(m_e1, tr["w_pol"] * args.end_downw, tr["w_pol"])
    tr["w_val"] = torch.where(m_e2, tr["w_val"] * (0.5 * (1.0 + args.end_downw)), tr["w_val"])
    tr["w_pol"] = torch.where(m_e2, tr["w_pol"] * (0.5 * (1.0 + args.end_downw)), tr["w_pol"])
    tr["w_val"] = torch.where(m_mid, tr["w_val"] * args.mid_upw, tr["w_val"])
    tr["w_pol"] = torch.where(m_mid, tr["w_pol"] * (0.60 + 0.40 * args.mid_upw), tr["w_pol"])

    Ps, Os, mvs, vals, emps, qs = [], [], [], [], [], []
    for pth in [p.strip() for p in args.softq_corpora.split(",") if p.strip()]:
        if not os.path.isfile(pth):
            continue
        d = load_softq_corpus(pth)
        Ps.append(d["P"].numpy().view(np.uint64)); Os.append(d["O"].numpy().view(np.uint64))
        mvs.append(d["move"]); vals.append(d["value"]); emps.append(d["empties"]); qs.append(d["q"])
    sq_P = np.concatenate(Ps); sq_O = np.concatenate(Os)
    sq_data = prep_gpu_v25({
        "P": torch.from_numpy(sq_P.view(np.int64).copy()),
        "O": torch.from_numpy(sq_O.view(np.int64).copy()),
        "move": torch.cat(mvs), "value": torch.cat(vals), "empties": torch.cat(emps),
    }, sq_P, sq_O, device, masks)
    sq_data["q_all"] = torch.cat(qs).reshape(-1, 8, 8).to(device)
    sq_data["N"] = len(sq_P)
    va18, va500 = load_val_tensors(device, masks)
    print(f"[V29 Screen] Loaded N={tr['N']:,} + SoftQ={sq_data['N']:,} in {time.time()-t0:.1f}s!", flush=True)

    results = []
    for key in [k.strip() for k in args.cands.split(",") if k.strip()]:
        results.append(run_candidate(key, V29_CONFIGS[key], args, tr, sq_data, va18, va500, device))

    print("\n================ V29 MIXED-INT4 vs O28C+ SCREEN SUMMARY ================", flush=True)
    for r in sorted(results, key=lambda x: x["ev_q"]["comp"]):
        eq = r["ev_q"]; ef = r["ev_f"]
        print(
            f"  {r['key']} ({r['name']:15s}) {r['bytes']:5,d}B {r['params']:6,d}p | "
            f"MID={eq['mid_r']:.3f} LA={eq['la_r']:.3f} MAE23={eq['mae23']:.3f} Cl27={eq['cl27_mae']:.3f}({eq['cl27_sgn']:.1f}%) | "
            f"Win23={eq['win23']:.2f}% BCE23={eq['bce23']:.4f} T1_23={eq['t1_23']:.2f}% SQ_Opt={eq['opt']:.1f}% T1R={eq['t1r']:.3f} KL1.3={eq['kl13']:.3f} | "
            f"dMAE23={eq['mae23']-ef['mae23']:+.4f}d | comp={eq['comp']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
