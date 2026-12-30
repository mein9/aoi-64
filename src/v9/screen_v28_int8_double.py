#!/usr/bin/env python3
"""
Aoi-64 V28 ("OX28") Double-Capacity Group-32 INT8 Architecture Screen (<= 65,331 B = 63.800 KiB CU-LDS).

Unlocks ~57K-60K parameters (1.85x OX25's 32.5K Q1.15 params!) inside the exact same <= 65,331 B
CU-LDS cap via Group-32 INT8 quantization (1 FP16 scale + 32 int8 = 34 B / 32 params = 1.0625 B/param,
proven 0.00 d quant shock in OX27a/OX27b!).

Compares 3 WMMA-16 aligned, exact 8-way D4 equivariant candidates on v16_train_v37.v6train:
  - Cand A (OX28-W48):    C=48, PW=[64,64,64,64] (4 untied), 2-phase x 5-Fam LUT (17,520), VAL_H=48
  - Cand B (OX28-P3):     C=32, PW=[64,64,64,64,48,48] (6 untied), 3-phase x 5-Fam LUT (26,280), VAL_H=32
  - Cand C (OX28-W48-P1): C=48, PW=[96,96,96,96] (4 untied), 1-phase x 5-Fam LUT (8,760), VAL_H=32

All candidates use 0-byte Layer-0 SWAR-16 features, exact D4-3 + Row/Col + Global + Diagonal Axial
mixing, MP-2S + AdamW WSD training, and Group-32 INT8 Late-QAT.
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
from train_v25_swar_export import (
    prep_gpu_v25, apply_d4_bb_np, extract_swar16_np, MP2SOptimizer, gentle_focal_mult,
)

REPO = "/home/matt/Work/othello-sram-gpu"
DEFAULT_SQ_CORPORA = ",".join([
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
])


def q8_per_row_ste_soft(w: torch.Tensor, qt: torch.Tensor) -> torch.Tensor:
    """Exact Per-Output-Row (2D matrices / [N_PH, L] pattern tables) or Per-Tensor (1D) FP16-scaled INT8 STE.
    Matches RDNA4 gfx1201 post-WMMA single-multiply sc_row[out_ch] layout (#472) with ZERO inner-loop scales!"""
    wf = w.float()
    if wf.ndim == 2:
        # Row-wise symmetric INT8: 1 FP16 scale per row (dim=0)
        amax = wf.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
        sc = (amax / 127.0).to(torch.float16).float().clamp_min(1e-7)
        qf = torch.clamp(torch.round(wf / sc), -127.0, 127.0) * sc
    elif wf.ndim == 3:
        # e.g. [2, ORBITS, C] -> scale per [d0, d1] row
        amax = wf.detach().abs().amax(dim=2, keepdim=True).clamp_min(1e-6)
        sc = (amax / 127.0).to(torch.float16).float().clamp_min(1e-7)
        qf = torch.clamp(torch.round(wf / sc), -127.0, 127.0) * sc
    else:
        amax = wf.detach().abs().amax().clamp_min(1e-6)
        sc = (amax / 127.0).to(torch.float16).float().clamp_min(1e-7)
        qf = torch.clamp(torch.round(wf / sc), -127.0, 127.0) * sc
    ste = wf + (qf - wf).detach()
    out = wf + qt.to(wf.dtype) * (ste - wf)
    return out.to(w.dtype)


# Alias so block & model calls stay concise
q8_g32_ste_soft = q8_per_row_ste_soft


class V28AxialDiagBlockQ8(nn.Module):
    """Exact D4-3 DW3x3 + Row/Col + Global + Diagonal Axial block with Group-32 INT8 QAT."""
    def __init__(self, C: int, pw_h: int):
        super().__init__()
        self.C = C
        self.pw_h = pw_h
        self.dw_w   = nn.Parameter(torch.randn(C, 3) * 0.25)
        self.ax_w   = nn.Parameter(torch.zeros(3, C))
        self.dw_b   = nn.Parameter(torch.zeros(C))
        self.ph_w   = nn.Parameter(torch.zeros(2, C))
        self.film_g = nn.Parameter(torch.zeros(2, C))
        self.pw1_w  = nn.Parameter(torch.randn(pw_h, C) * math.sqrt(2.0 / C))
        self.pw1_b  = nn.Parameter(torch.zeros(pw_h))
        self.pw2_w  = nn.Parameter(torch.randn(C, pw_h) * math.sqrt(1.0 / pw_h) * 0.45)
        self.pw2_b  = nn.Parameter(torch.zeros(C))

    def export_tensors(self):
        return [
            self.dw_w, self.ax_w, self.dw_b, self.ph_w, self.film_g,
            self.pw1_w, self.pw1_b, self.pw2_w.t().contiguous(), self.pw2_b,
        ]

    def forward(self, x: torch.Tensor, ph: torch.Tensor, ph2: torch.Tensor,
                M4_flat: torch.Tensor, g_ctx: torch.Tensor,
                rms_g_t: torch.Tensor, tick_g_t: torch.Tensor, tick_b_t: torch.Tensor,
                se_w1: torch.Tensor | None, se_w2: torch.Tensor | None,
                qt: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]; C = self.C
        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        xn = x * inv * q8_g32_ste_soft(rms_g_t, qt).view(1, 1, C)

        dw_w = q8_g32_ste_soft(self.dw_w, qt)
        ax_w = q8_g32_ste_soft(self.ax_w, qt)
        w4 = torch.cat([dw_w, ax_w[2:3].t()], dim=1)
        W64 = torch.matmul(w4.to(xn.dtype), M4_flat.to(xn.dtype)).reshape(C, 64, 64)
        dw_diag_out = torch.bmm(xn.permute(2, 0, 1), W64).permute(1, 2, 0)

        xn8 = xn.view(B, 8, 8, C)
        rs = xn8.sum(dim=2, keepdim=True) * 0.125
        cs = xn8.sum(dim=1, keepdim=True) * 0.125
        gm = xn8.mean(dim=(1, 2))
        ax_out = ((rs + cs) * ax_w[0].view(1, 1, 1, C) + gm.view(B, 1, 1, C) * ax_w[1].view(1, 1, 1, C)).reshape(B, 64, C)

        pre = dw_diag_out + ax_out + q8_g32_ste_soft(self.dw_b, qt).view(1, 1, C)
        fg = q8_g32_ste_soft(self.film_g, qt)
        pw = q8_g32_ste_soft(self.ph_w, qt)
        tg = q8_g32_ste_soft(tick_g_t, qt)
        tb = q8_g32_ste_soft(tick_b_t, qt)
        gamma = (1.0 + ph.unsqueeze(1) * fg[0] + ph2.unsqueeze(1) * fg[1] + tg.unsqueeze(0)).unsqueeze(1)
        beta  = (ph.unsqueeze(1) * pw[0] + ph2.unsqueeze(1) * pw[1] + tb.unsqueeze(0)).unsqueeze(1)
        h = F.hardswish(pre * gamma + beta)

        h = F.hardswish(F.linear(h, q8_g32_ste_soft(self.pw1_w, qt), q8_g32_ste_soft(self.pw1_b, qt)))
        y = F.linear(h, q8_g32_ste_soft(self.pw2_w, qt), q8_g32_ste_soft(self.pw2_b, qt))
        if se_w1 is not None and se_w2 is not None:
            ym = y.mean(dim=1)
            se_in = torch.cat([ym, ph.unsqueeze(1), ph2.unsqueeze(1), g_ctx], dim=1)
            sh = F.hardswish(F.linear(se_in, q8_g32_ste_soft(se_w1, qt)))
            gate = torch.sigmoid(F.linear(sh, q8_g32_ste_soft(se_w2, qt))).unsqueeze(1)
            y = y * (2.0 * gate)
        return x + y


CAND_CONFIGS = {
    "A": dict(name="OX28-A-W48-P2",    C=48, pw_list=[64, 64, 64, 64],         n_pat_phases=2, val_h=48, pol_h=32),
    "B": dict(name="OX28-B-C32-6B-P3", C=32, pw_list=[64, 64, 64, 64, 48, 48], n_pat_phases=3, val_h=32, pol_h=32),
    "C": dict(name="OX28-C-W48-PW96",  C=48, pw_list=[96, 96, 96, 96],         n_pat_phases=1, val_h=32, pol_h=32),
}


class Aoi64V28Int8Double(nn.Module):
    """Double-capacity (~58-60K params in <= 65,331 B Group-32 INT8) OX28 architecture."""
    def __init__(self, C: int, pw_list: list, n_pat_phases: int, val_h: int = 32, pol_h: int = 32):
        super().__init__()
        self.C = C
        self.pw_list = list(pw_list)
        self.N_TICKS = len(pw_list)
        self.N_PAT_PH = n_pat_phases
        self.POL_H = pol_h
        self.N_PB = 6
        self.VAL_H = val_h
        self.PAT_FAMS = 5
        self.VAL_IN = 3 * self.C + 33
        self.ORBITS = 10
        self.G_CTX = 6
        self.SE_R = 4
        self.N_SE = 2
        self.SE_IN = self.C + 8
        self.F0_DIM = 12
        self.HDR_BYTES = 256

        # Multi-phase 5-Family Pattern LUTs: [N_PAT_PH, table_size]
        self.pat_c24  = nn.Parameter(torch.randn(n_pat_phases, 3280) * 0.02)
        self.pat_edge = nn.Parameter(torch.randn(n_pat_phases, 1640) * 0.02)
        self.pat_row2 = nn.Parameter(torch.randn(n_pat_phases, 1640) * 0.02)
        self.pat_d8   = nn.Parameter(torch.randn(n_pat_phases, 1640) * 0.02)
        self.pat_d7   = nn.Parameter(torch.randn(n_pat_phases, 560)  * 0.02)

        self.stem_w     = nn.Parameter(torch.randn(C, 16) * math.sqrt(2.0 / 16))
        self.stem_pat_g = nn.Parameter(torch.randn(C) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(self.ORBITS, C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, C))
        self.glob_w     = nn.Parameter(torch.randn(self.G_CTX, 32) * math.sqrt(2.0 / 32))

        self.tick_rms_g = nn.Parameter(torch.ones(self.N_TICKS, C))
        self.tick_g     = nn.Parameter(torch.zeros(self.N_TICKS, C))
        self.tick_b     = nn.Parameter(torch.zeros(self.N_TICKS, C))
        self.mid_pos_b  = nn.Parameter(torch.zeros(2, self.ORBITS, C))

        self.blocks = nn.ModuleList([V28AxialDiagBlockQ8(C, pw_h) for pw_h in pw_list])
        self.se_w1 = nn.ParameterList([
            nn.Parameter(torch.randn(self.SE_R, self.SE_IN) * math.sqrt(2.0 / self.SE_IN))
            for _ in range(self.N_SE)
        ])
        self.se_w2 = nn.ParameterList([
            nn.Parameter(torch.zeros(C, self.SE_R))
            for _ in range(self.N_SE)
        ])
        self.final_rms_g = nn.Parameter(torch.ones(C))

        self.pol_w1      = nn.Parameter(torch.randn(pol_h, C) * math.sqrt(2.0 / C))
        self.pol_pos_b1  = nn.Parameter(torch.zeros(2, self.ORBITS, pol_h))
        self.pol_ph_w1   = nn.Parameter(torch.zeros(2, pol_h))
        self.pol_film_g1 = nn.Parameter(torch.zeros(2, pol_h))
        self.pol_xm_w1   = nn.Parameter(torch.randn(2, C) * math.sqrt(2.0 / C))
        self.pol_ctx_w2  = nn.Parameter(torch.zeros(pol_h, 8))
        self.pol_w2      = nn.Parameter(torch.randn(4, pol_h) * math.sqrt(1.0 / pol_h))
        self.pol_b2      = nn.Parameter(torch.zeros(4))

        self.val_skip = nn.Parameter(torch.zeros(self.N_PB, self.PAT_FAMS))
        self.val_w1   = nn.Parameter(torch.randn(val_h, self.VAL_IN) * math.sqrt(2.0 / self.VAL_IN))
        self.val_b1   = nn.Parameter(torch.zeros(val_h))
        self.val_w2   = nn.Parameter(torch.randn(self.N_PB, val_h) * math.sqrt(1.0 / val_h) * 0.5)
        self.val_b2   = nn.Parameter(torch.zeros(self.N_PB))
        self.win_w2   = nn.Parameter(torch.randn(self.N_PB, val_h) * math.sqrt(1.0 / val_h) * 0.5)
        self.win_b2   = nn.Parameter(torch.zeros(self.N_PB))

        self.f0_lo = nn.Parameter(torch.zeros(self.F0_DIM), requires_grad=True)
        self.f0_hi = nn.Parameter(torch.zeros(self.F0_DIM), requires_grad=True)
        self.stem_q_g = nn.Parameter(torch.randn(2, C) * 0.15)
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

    def export_tensor_list(self):
        ts = [
            self.pat_c24, self.pat_edge, self.pat_row2, self.pat_d8, self.pat_d7,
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
            self.f0_lo, self.f0_hi, self.stem_q_g,
        ])
        return ts

    def int8_g32_byte_size(self):
        """Exact Per-Output-Row + Per-(Phase,Family) FP16-scaled INT8 packed byte size (#472)."""
        ts = self.export_tensor_list()
        n_params = sum(t.numel() for t in ts)
        n_scales = 0
        for t in ts:
            if t.ndim == 2:
                n_scales += t.shape[0]
            elif t.ndim == 3:
                n_scales += t.shape[0] * t.shape[1]
            else:
                n_scales += 1
        # 64 B header + 1 B/int8 param + 2 B/FP16 scale, 16-byte aligned
        raw_bytes = 64 + n_params + 2 * n_scales
        tot_bytes = ((raw_bytes + 15) // 16) * 16
        return tot_bytes, tot_bytes, n_params, n_scales

    def pat_phase_weights(self, empties: torch.Tensor) -> torch.Tensor:
        """Piecewise-linear phase weights [B, N_PAT_PH] summing to 1.0."""
        B = empties.shape[0]
        if self.N_PAT_PH == 1:
            return torch.ones((B, 1), device=empties.device, dtype=empties.dtype)
        if self.N_PAT_PH == 2:
            # Anchors at emp=16 (end) and emp=44 (mid/open)
            t = torch.clamp((empties - 16.0) * (1.0 / 28.0), 0.0, 1.0)
            return torch.stack([1.0 - t, t], dim=1)
        # N_PAT_PH == 3: Anchors at emp=16 (end), emp=30 (mid), emp=44 (early/open)
        t_lo = torch.clamp((empties - 16.0) * (1.0 / 14.0), 0.0, 1.0)
        t_hi = torch.clamp((empties - 30.0) * (1.0 / 14.0), 0.0, 1.0)
        w0 = 1.0 - t_lo
        w2 = t_hi
        w1 = (1.0 - w0 - w2).clamp_min(0.0)
        return torch.stack([w0, w1, w2], dim=1)

    def compute_pat_sums(self, swar16: torch.Tensor, empties: torch.Tensor, qt: torch.Tensor):
        B = swar16.shape[0]; dev = swar16.device; dt = swar16.dtype
        trits = (swar16[:, 0].reshape(B, 64) > 0.5).long() + 2 * (swar16[:, 1].reshape(B, 64) > 0.5).long()
        raw8 = (trits[:, self.pat8_sqs] * self.pat8_pows.unsqueeze(0)).sum(dim=-1)
        raw7 = (trits[:, self.pat7_sqs] * self.pat7_pows.unsqueeze(0)).sum(dim=-1)
        pw = self.pat_phase_weights(empties).to(dt)  # [B, P]
        z1 = torch.zeros(1, device=dev, dtype=dt)

        def lk_multi(tbl_2d, lut, sgn, r):
            idx = lut[r]  # [B, K]
            sg = sgn[r].to(dt)
            acc = None
            for p_i in range(self.N_PAT_PH):
                t_q = q8_g32_ste_soft(tbl_2d[p_i], qt).to(dt)
                v_i = torch.cat([z1, t_q])[idx] * sg
                term = v_i * pw[:, p_i:p_i + 1]
                acc = term if acc is None else (acc + term)
            return acc

        v_c24  = lk_multi(self.pat_c24,  self.lut_c24, self.sgn_c24, raw8[:, 0:8])
        v_edge = lk_multi(self.pat_edge, self.lut_p8,  self.sgn_p8,  raw8[:, 8:12])
        v_row2 = lk_multi(self.pat_row2, self.lut_p8,  self.sgn_p8,  raw8[:, 12:16])
        v_d8   = lk_multi(self.pat_d8,   self.lut_p8,  self.sgn_p8,  raw8[:, 16:18])
        v_d7   = lk_multi(self.pat_d7,   self.lut_p7,  self.sgn_p7,  raw7[:, 0:4])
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
        g_ctx = torch.tanh(F.linear(aux32, q8_g32_ste_soft(self.glob_w, qt)))

        pl16_cl = swar16.reshape(B, 16, 64).permute(0, 2, 1)
        sqg = q8_g32_ste_soft(self.stem_q_g, qt)
        q14_sq = q_ch14[:, self.sq_q].unsqueeze(2)
        q15_sq = q_ch15[:, self.sq_q].unsqueeze(2)

        x = F.linear(pl16_cl, q8_g32_ste_soft(self.stem_w, qt))
        x = x + pat_tot.view(B, 1, 1) * q8_g32_ste_soft(self.stem_pat_g, qt).view(1, 1, C)
        x = x + q14_sq * sqg[0].view(1, 1, C) + q15_sq * sqg[1].view(1, 1, C)
        x = x + q8_g32_ste_soft(self.stem_pos_b, qt)[self.orbit_map64].unsqueeze(0)
        sph = q8_g32_ste_soft(self.stem_ph_w, qt)
        x = x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, 1, C)
        x = F.hardswish(x)

        mpb = q8_g32_ste_soft(self.mid_pos_b, qt)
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
        xf = x * inv_f * q8_g32_ste_soft(self.final_rms_g, qt).view(1, 1, C)

        xm  = xf.mean(dim=1)
        xem = (xf * self.edge_mask64).sum(dim=1) * (1.0 / 28.0)
        xmx = xf.amax(dim=1)

        pb4 = phase_buckets_4_v24_torch(empties)
        w_early = (pb4[:, 0] + pb4[:, 1]).view(B, 1, 1)
        w_late  = (pb4[:, 2] + pb4[:, 3]).view(B, 1, 1)
        p1 = F.linear(xf, q8_g32_ste_soft(self.pol_w1, qt))
        pfg = q8_g32_ste_soft(self.pol_film_g1, qt)
        pph = q8_g32_ste_soft(self.pol_ph_w1, qt)
        ppb = q8_g32_ste_soft(self.pol_pos_b1, qt)
        gp = (1.0 + ph.unsqueeze(1) * pfg[0] + ph2.unsqueeze(1) * pfg[1]).unsqueeze(1)
        bp = (ph.unsqueeze(1) * pph[0] + ph2.unsqueeze(1) * pph[1]).unsqueeze(1)
        bp = bp + w_early * ppb[0][self.orbit_map64].unsqueeze(0) + w_late * ppb[1][self.orbit_map64].unsqueeze(0)
        phid = F.hardswish(p1 * gp + bp)

        s_pol = torch.tanh(F.linear(xm, q8_g32_ste_soft(self.pol_xm_w1, qt)))
        pw2_eff = torch.matmul(pb4, q8_g32_ste_soft(self.pol_w2, qt)) + F.linear(
            torch.cat([s_pol, g_ctx], dim=1), q8_g32_ste_soft(self.pol_ctx_w2, qt)
        )
        pb2_eff = (pb4 * q8_g32_ste_soft(self.pol_b2, qt).unsqueeze(0)).sum(dim=1, keepdim=True)
        pol_logits = (phid * pw2_eff.unsqueeze(1)).sum(dim=-1) + pb2_eff

        pb6 = phase_buckets_6_v24_torch(empties)
        gl33 = torch.cat([glob24, p_sums, c24s_max, c24s_min, c24m_max, c24m_min], dim=1)
        vin = torch.cat([xm, xem, xmx, gl33], dim=1)
        vh = F.hardswish(F.linear(vin, q8_g32_ste_soft(self.val_w1, qt), q8_g32_ste_soft(self.val_b1, qt)))
        vb = F.linear(vh, q8_g32_ste_soft(self.val_w2, qt), q8_g32_ste_soft(self.val_b2, qt))
        vsk = F.linear(p_sums, q8_g32_ste_soft(self.val_skip, qt))
        wb = F.linear(vh, q8_g32_ste_soft(self.win_w2, qt), q8_g32_ste_soft(self.win_b2, qt))
        vv_delta = ((vb + vsk) * pb6).sum(dim=1)
        win_out = (wb * pb6).sum(dim=1)

        eg12 = torch.cat([p_sums, eg7], dim=1)
        t_f0 = torch.clamp((empties - 14.0) * (1.0 / 28.0), 0.0, 1.0)
        f0 = (1.0 - t_f0) * (eg12 @ q8_g32_ste_soft(self.f0_lo, qt)) + t_f0 * (eg12 @ q8_g32_ste_soft(self.f0_hi, qt))
        val_out = 64.0 * torch.tanh(f0 * (1.0 / 64.0) + vv_delta)

        t_eg = torch.clamp((empties - 10.0) * (1.0 / 16.0), 0.0, 1.0)
        aux_eg = (1.0 - t_eg) * (eg12 @ self.aux_eg_lo) + t_eg * (eg12 @ self.aux_eg_hi)
        return val_out, win_out, pol_logits, aux_eg


@torch.no_grad()
def evaluate_v28(model: Aoi64V28Int8Double, va18: dict, va500: dict, qat=True):
    model.eval()
    sw = va18["swar16"].float(); gl = va18["glob"]; em = va18["empties"]; eg7 = va18["eg7"]
    yv = va18["value"]; mv = va18["move"]
    pvs, wls, pols = [], [], []
    for i in range(0, len(em), 4096):
        pv, wl, pol, _ = model(sw[i:i+4096], gl[i:i+4096], em[i:i+4096], eg7[i:i+4096], qat=qat)
        pvs.append(pv); wls.append(wl); pols.append(pol)
    pv = torch.cat(pvs); wl = torch.cat(wls); pol = torch.cat(pols)
    leg = sw[:, 2].reshape(-1, 64) > 0.5
    ml = pol.masked_fill(~leg, -1e9)
    pred_mv = ml.argmax(dim=1)

    def b_stats(mask):
        n = int(mask.sum())
        if n == 0:
            return 0.0, 0.0, 0.0, 0.0
        p_m = pv[mask]; y_m = yv[mask]; w_m = wl[mask]
        mae = float((p_m - y_m).abs().mean())
        rmse = float(torch.sqrt(((p_m - y_m) ** 2).mean()))
        nz = y_m != 0
        sv = float(((w_m[nz] > 0) == (y_m[nz] > 0)).float().mean() * 100.0) if int(nz.sum()) else 0.0
        t1 = float((pred_mv[mask] == mv[mask]).float().mean() * 100.0)
        return mae, rmse, sv, t1

    m23 = em >= 23.0
    m_mid = (em >= 23.0) & (em <= 46.0)
    m_la = (em >= 15.0) & (em <= 32.0)
    m_cl27 = (em >= 27.0) & (yv.abs() <= 6.0)
    m_s22 = (em >= 19.0) & (em <= 22.0)

    all_r = float(torch.sqrt(((pv - yv) ** 2).mean()))
    mid_r = float(torch.sqrt(((pv[m_mid] - yv[m_mid]) ** 2).mean()))
    la_r  = float(torch.sqrt(((pv[m_la]  - yv[m_la])  ** 2).mean()))
    mae23, _, win23, t1_23 = b_stats(m23)
    _, _, all_win, all_t1 = b_stats(torch.ones_like(m23))
    cl27_mae, _, cl27_sgn, cl27_t1 = b_stats(m_cl27)
    mae_s22, _, sv_s22, _ = b_stats(m_s22)

    m23nz = m23 & (yv != 0)
    bce23 = float(F.binary_cross_entropy_with_logits(wl[m23nz], (yv[m23nz] > 0).float()))
    ce23 = float(F.cross_entropy(ml[m23], mv[m23]))

    s5_sw = va500["swar16"].float(); s5_gl = va500["glob"]; s5_em = va500["empties"]; s5_eg7 = va500["eg7"]
    _, _, s5_pol, _ = model(s5_sw, s5_gl, s5_em, s5_eg7, qat=qat)
    s5_leg = s5_sw[:, 2].reshape(-1, 64) > 0.5
    s5_ml = s5_pol.masked_fill(~s5_leg, -1e9)
    s5_p = F.softmax(s5_ml, dim=1)
    q5 = va500["q_all"]
    q_valid = s5_leg & (q5 > -100.0)
    q_max = q5.masked_fill(~q_valid, -1e9).amax(dim=1, keepdim=True)
    reg_mat = (q_max - q5).masked_fill(~q_valid, 0.0)
    top1_sq = s5_ml.argmax(dim=1)
    t1r = float(reg_mat[torch.arange(len(top1_sq), device=top1_sq.device), top1_sq].mean())
    opt = float((reg_mat[torch.arange(len(top1_sq), device=top1_sq.device), top1_sq] <= 1e-4).float().mean() * 100.0)
    exp = float((s5_p * reg_mat).sum(dim=1).mean())
    adv = (q5 - q_max).masked_fill(~q_valid, 0.0)
    p_ref = F.softmax((adv / 2.0).masked_fill(~q_valid, -1e9), dim=1)
    log_ps13 = F.log_softmax((s5_pol / 1.3).masked_fill(~s5_leg, -1e9), dim=1)
    kl13 = float(torch.where(q_valid, p_ref * (torch.log(p_ref.clamp_min(1e-8)) - log_ps13), torch.zeros_like(p_ref)).sum(dim=1).mean())
    comp = 0.40 * mid_r + 0.30 * la_r + 0.25 * cl27_mae + 0.18 * exp + 1.20 * bce23
    return dict(
        all_r=all_r, mid_r=mid_r, la_r=la_r, mae23=mae23, cl27_mae=cl27_mae, cl27_sgn=cl27_sgn,
        mae_s22=mae_s22, sv_s22=sv_s22, win23=win23, bce23=bce23, ce23=ce23, t1_23=t1_23,
        win=all_win, t1=all_t1, t1r=t1r, exp=exp, opt=opt, kl13=kl13, comp=comp,
    )


@torch.no_grad()
def fit_ols_v28(model: Aoi64V28Int8Double, tr: dict, va18: dict, device: torch.device):
    model.eval()
    qt1 = torch.tensor(1.0, device=device)
    m_tr = (tr["empties"] >= 10.0) & (tr["empties"] <= 26.0) & tr["eg_ok"]
    idx = torch.where(m_tr)[0]
    Xs, Ys, Es = [], [], []
    for s in range(0, len(idx), 16384):
        bi = idx[s:s+16384]
        ps, _, _ = model.compute_pat_sums(tr["swar16"][bi].float(), tr["empties"][bi], qt1)
        Xs.append(torch.cat([ps, tr["eg7"][bi]], dim=1).cpu().numpy())
        Ys.append(tr["value"][bi].cpu().numpy())
        Es.append(tr["empties"][bi].cpu().numpy())
    X = np.concatenate(Xs); y = np.concatenate(Ys); e = np.concatenate(Es)
    t = np.clip((e - 10.0) / 16.0, 0.0, 1.0)[:, None]

    m_va = (va18["empties"] >= 10.0) & (va18["empties"] <= 26.0)
    vi = torch.where(m_va)[0]
    ps_v, _, _ = model.compute_pat_sums(va18["swar16"][vi].float(), va18["empties"][vi], qt1)
    Xv = torch.cat([ps_v, va18["eg7"][vi]], dim=1).cpu().numpy()
    yv = va18["value"][vi].cpu().numpy(); ev = va18["empties"][vi].cpu().numpy()
    tv = np.clip((ev - 10.0) / 16.0, 0.0, 1.0)[:, None]

    Phi_tr = np.concatenate([(1.0 - t) * X, t * X], axis=1)
    Phi_va = np.concatenate([(1.0 - tv) * Xv, tv * Xv], axis=1)
    w = np.linalg.solve(Phi_tr.T @ Phi_tr + 1e-3 * np.eye(Phi_tr.shape[1]), Phi_tr.T @ y)
    pred = Phi_va @ w
    r_all = float(np.sqrt(np.mean((pred - yv) ** 2)))
    m18 = (ev >= 18) & (ev <= 21); m22 = (ev >= 22) & (ev <= 26)
    return r_all, float(np.sqrt(np.mean((pred[m18] - yv[m18]) ** 2))), float(np.sqrt(np.mean((pred[m22] - yv[m22]) ** 2)))


def cpu_audit_all():
    dev = torch.device("cpu")
    masks = build_extra_global_masks(dev)
    raw_v18 = load_corpus(f"{REPO}/data/val_d18.bin")
    P16 = raw_v18["P"][:16].numpy().view(np.uint64)
    O16 = raw_v18["O"][:16].numpy().view(np.uint64)
    sub = {k: v[:16] for k, v in raw_v18.items() if isinstance(v, (np.ndarray, torch.Tensor)) and len(v) >= 16}
    va = prep_gpu_v25(sub, P16, O16, dev, masks)

    print("=== [OX28 Double-Capacity Group-32 INT8 CPU Byte & True-Board 8-Way D4 Audit] ===", flush=True)
    for k, cfg in CAND_CONFIGS.items():
        torch.manual_seed(2800 + ord(k))
        m = Aoi64V28Int8Double(cfg["C"], cfg["pw_list"], cfg["n_pat_phases"], cfg["val_h"], cfg["pol_h"]).eval()
        with torch.no_grad():
            for p in m.parameters():
                if p.abs().max() < 1e-6:
                    p.normal_(0.0, 0.05)
        b_flat, b_sep, n_par, n_grp = m.int8_g32_byte_size()
        assert b_flat <= 65331 and b_sep <= 65331, f"Cand {k} OVER 65,331 B: flat={b_flat} sep={b_sep}"
        with torch.no_grad():
            v0, w0, p0, _ = m(va["swar16"].float(), va["glob"], va["empties"], va["eg7"], qat=True)
            dv = dw = dp = 0.0
            for sy in range(1, 8):
                Ps = np.array([apply_d4_bb_np(int(x), sy) for x in P16], dtype=np.uint64)
                Os = np.array([apply_d4_bb_np(int(x), sy) for x in O16], dtype=np.uint64)
                sw_s = torch.from_numpy(extract_swar16_np(Ps, Os)).float()
                vs, ws, ps, _ = m(sw_s, va["glob"], va["empties"], va["eg7"], qat=True)
                ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
                dv = max(dv, float((v0 - vs).abs().max()))
                dw = max(dw, float((w0 - ws).abs().max()))
                dp = max(dp, float((p0 - ps_inv).abs().max()))
        assert dv < 1e-3 and dw < 1e-3 and dp < 1e-3, f"Cand {k} D4 FAIL: dv={dv} dw={dw} dp={dp}"
        print(
            f"  Cand {k} ({cfg['name']:16s}): params={n_par:6,d} ({n_par/32500:.2f}x OX25) | "
            f"scales={n_grp:4d} | bytes={b_flat:6,d} B ({b_flat/1024:.2f} KiB <= 63.80 KiB) | "
            f"D4 dv={dv:.1e} dw={dw:.1e} dp={dp:.1e} PASS",
            flush=True,
        )


def train_candidate(cand_key: str, args, tr, sq_data, va18, va500, device):
    cfg = CAND_CONFIGS[cand_key]
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = Aoi64V28Int8Double(cfg["C"], cfg["pw_list"], cfg["n_pat_phases"], cfg["val_h"], cfg["pol_h"]).to(device)
    b_flat, b_sep, n_par, _ = model.int8_g32_byte_size()
    assert b_sep <= 65331

    ema_model = copy.deepcopy(model)
    train_fn = torch.compile(model)
    qat_zero = torch.tensor(0.0, device=device, dtype=torch.float32)
    qat_one  = torch.tensor(1.0, device=device, dtype=torch.float32)

    mp2s_params, pat_params, f0_params, oth_params = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("pat_"):
            pat_params.append(p)
        elif n.startswith("f0_"):
            f0_params.append(p)
        elif (n == "stem_w") or (n.startswith("blocks.") and (n.endswith(".pw1_w") or n.endswith(".pw2_w"))):
            mp2s_params.append(p)
        else:
            oth_params.append(p)

    opt_mp2s = MP2SOptimizer(mp2s_params, lr=args.lr * 0.40, momentum=0.92, weight_decay=args.oth_wd, eps=1e-3, ns_iters=10)
    opt_adam = torch.optim.AdamW([
        {"params": oth_params, "lr": args.lr,        "weight_decay": args.oth_wd},
        {"params": pat_params, "lr": args.lr * 1.25, "weight_decay": args.pat_wd},
        {"params": f0_params,  "lr": args.lr * 0.20, "weight_decay": 1.0e-3},
    ], betas=(0.9, 0.98))

    N_all = tr["N"]
    spe = max(1, N_all // args.bs)
    n_drop = spe * args.bs
    total_steps = args.epochs * spe
    min_lr_frac = 6.0e-5 / args.lr
    w_steps = max(30, int(0.05 * total_steps))
    cool_start = int((0.05 + 0.35) * total_steps)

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
        f"\n=== [Screen Cand {cand_key}: {cfg['name']}] params={n_par:,} | flat={b_flat:,} B sep={b_sep:,} B | "
        f"ep={args.epochs} QAT>={args.qat_start} ===",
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
            r = torch.where(mv_f, 7 - r, r)
            c = torch.where(mh, 7 - c, c)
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
            loss = loss_v + loss_kd_v + 1.20 * loss_w + loss_vw_cons + loss_kd_w + 1.08 * (pol_per_b * w_pol).mean() + 0.18 * loss_eg

            # Soft-Q extra stream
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
            loss = loss + 0.25 * (sloss_v + 1.20 * sloss_w + sloss_cons + 1.10 * skl_sq20.mean() + 0.35 * sreg.mean() + 0.18 * sloss_eg)

            opt_mp2s.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt_mp2s.step(); opt_adam.step()
            sched_mp2s.step(); sched_adam.step()
            gstep += 1

            ema_d = min(0.9968, (1.0 + gstep) / (10.0 + gstep))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    if pm.requires_grad:
                        pe.data.mul_(ema_d).add_(pm.data, alpha=1.0 - ema_d)

        if ep in (1, 10, 18, args.qat_start, args.qat_start + 3, args.epochs - 2, args.epochs):
            ev = evaluate_v28(ema_model, va18, va500, qat=True)
            mark = ""
            if ep >= args.qat_start and ev["comp"] < best_sel:
                best_sel = ev["comp"]; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(
                f"  [Cand {cand_key}] ep={ep:2d} ({(time.time()-t_loop)/60:.2f}m) | "
                f"MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} MAE23={ev['mae23']:.3f} Cl27={ev['cl27_mae']:.3f} | "
                f"Win23={ev['win23']:.2f}% BCE23={ev['bce23']:.4f} T1={ev['t1']:.2f}% T1_23={ev['t1_23']:.2f}% | "
                f"SQ: Opt={ev['opt']:.1f}% Exp={ev['exp']:.3f} KL1.3={ev['kl13']:.3f} | c={ev['comp']:.4f}{mark}",
                flush=True,
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ev_q = evaluate_v28(ema_model, va18, va500, qat=True)
    ev_f = evaluate_v28(ema_model, va18, va500, qat=False)
    r_all, r18, r22 = fit_ols_v28(ema_model, tr, va18, device)
    dt_m = (time.time() - t_loop) / 60.0
    print(
        f"=== [RESULT Cand {cand_key}: {cfg['name']} ({dt_m:.2f}m, best_ep={best_ep}, {b_sep:,} B INT8)] ===\n"
        f"  MID={ev_q['mid_r']:.3f} LA={ev_q['la_r']:.3f} MAE23={ev_q['mae23']:.3f} Cl27={ev_q['cl27_mae']:.3f}({ev_q['cl27_sgn']:.1f}%) "
        f"19-22={ev_q['mae_s22']:.3f}({ev_q['sv_s22']:.1f}%)\n"
        f"  Win23={ev_q['win23']:.2f}% BCE23={ev_q['bce23']:.4f} CE23={ev_q['ce23']:.3f} T1={ev_q['t1']:.2f}% T1_23={ev_q['t1_23']:.2f}% | "
        f"SQ: Opt={ev_q['opt']:.1f}% T1R={ev_q['t1r']:.3f} Exp={ev_q['exp']:.3f} KL1.3={ev_q['kl13']:.3f} | "
        f"FP32->INT8 dMAE23={ev_q['mae23']-ev_f['mae23']:+.4f}d | 5-Fam OLS={r_all:.4f} (18..21:{r18:.3f}, 22..26:{r22:.3f}) | c={ev_q['comp']:.4f}",
        flush=True,
    )
    del model, ema_model, train_fn, opt_mp2s, opt_adam
    torch.cuda.empty_cache()
    return ev_q, (r_all, r18, r22), dt_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-audit", action="store_true", help="CPU-only: verify byte budget & exact 8-way D4 for all 3 candidates")
    ap.add_argument("--cands", default="A,B,C", help="Comma-separated candidates to screen on GPU")
    ap.add_argument("--corpus", default=f"{REPO}/results/v9_p2/v16_train_v37.v6train")
    ap.add_argument("--softq-corpora", default=DEFAULT_SQ_CORPORA)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--qat-start", type=int, default=20)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--bs-sq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=9.5e-3)
    ap.add_argument("--oth-wd", type=float, default=2.0e-4)
    ap.add_argument("--pat-wd", type=float, default=4.0e-3)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    if args.cpu_audit:
        cpu_audit_all()
        return

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    masks = build_extra_global_masks(device)

    t0 = time.time()
    recs = load_v6train(args.corpus)
    N_all = len(recs)
    raw_all = {
        "P": torch.from_numpy(recs["P"].view(np.int64).copy()),
        "O": torch.from_numpy(recs["O"].view(np.int64).copy()),
        "move": torch.from_numpy(recs["move"].astype(np.int64)),
        "value": torch.from_numpy(recs["value"].astype(np.float32)),
        "empties": torch.from_numpy(recs["empties"].astype(np.float32)),
    }
    tr = prep_gpu_v25(raw_all, recs["P"].copy(), recs["O"].copy(), device, masks)
    fl = recs["flags"]
    tr["N"] = N_all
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

    em_all = tr["empties"]
    tr["w_eg"] = tr["w_val"].clone()
    m_e1 = em_all <= 14.0
    m_e2 = (em_all > 14.0) & (em_all <= 18.0)
    m_mid = em_all >= 22.0
    tr["w_val"] = torch.where(m_e1, tr["w_val"] * 0.80, tr["w_val"])
    tr["w_pol"] = torch.where(m_e1, tr["w_pol"] * 0.80, tr["w_pol"])
    tr["w_val"] = torch.where(m_e2, tr["w_val"] * 0.90, tr["w_val"])
    tr["w_pol"] = torch.where(m_e2, tr["w_pol"] * 0.90, tr["w_pol"])
    tr["w_val"] = torch.where(m_mid, tr["w_val"] * 1.35, tr["w_val"])
    tr["w_pol"] = torch.where(m_mid, tr["w_pol"] * 1.14, tr["w_pol"])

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

    raw_v18 = load_corpus(f"{REPO}/data/val_d18.bin")
    va18 = prep_gpu_v25(raw_v18, raw_v18["P"].numpy().view(np.uint64), raw_v18["O"].numpy().view(np.uint64), device, masks)
    val500_npz = dict(np.load(VAL500_NPZ))
    v5_P = val500_npz["P"].astype(np.uint64); v5_O = val500_npz["O"].astype(np.uint64)
    va500 = prep_gpu_v25({
        "P": torch.from_numpy(v5_P.view(np.int64).copy()),
        "O": torch.from_numpy(v5_O.view(np.int64).copy()),
        "move": torch.from_numpy(val500_npz["bm_val18"].astype(np.int64)),
        "value": torch.from_numpy(val500_npz["val_val18"].astype(np.float32)),
        "empties": torch.from_numpy(val500_npz["emp"].astype(np.float32)),
    }, v5_P, v5_O, device, masks)
    va500["q_all"] = torch.from_numpy(val500_npz["q_d16"].astype(np.float32)).reshape(len(v5_P), 64).to(device)
    print(f"[OX28 Screen] Loaded N={N_all:,} + SoftQ={sq_data['N']:,} in {time.time()-t0:.1f}s!", flush=True)

    summary = []
    for ck in [x.strip().upper() for x in args.cands.split(",") if x.strip()]:
        ev, ols, dt_m = train_candidate(ck, args, tr, sq_data, va18, va500, device)
        summary.append((ck, CAND_CONFIGS[ck]["name"], ev, ols, dt_m))

    print("\n================ [OX28 DOUBLE-CAPACITY INT8 SCREEN SUMMARY] ================", flush=True)
    print("  REF OX25n_soup (76ep Q1.15): MID=3.471 LA=4.307 MAE23=2.479 Cl27=1.959 Win23=86.96% BCE23=0.2822 T1=55.18% Opt=57.8% KL1.3=0.600 OLS=6.086 c=4.2036", flush=True)
    for ck, nm, ev, (r_all, r18, r22), dt_m in summary:
        print(
            f"  Cand {ck} ({nm:16s}, {dt_m:4.1f}m): MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} MAE23={ev['mae23']:.3f} "
            f"Cl27={ev['cl27_mae']:.3f} Win23={ev['win23']:.2f}% BCE23={ev['bce23']:.4f} T1={ev['t1']:.2f}% "
            f"Opt={ev['opt']:.1f}% KL1.3={ev['kl13']:.3f} OLS={r_all:.3f}({r22:.3f}) c={ev['comp']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
