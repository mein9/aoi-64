#!/usr/bin/env python3
"""
Aoi-64 V24-Carrier-P32 ("OX24", 64,976 B = 63.453 KB <= 63.800 KB, 72/80 scales) Trainer & Exporter.

Upgrades over OX23b (all-time record MID=3.377 d, LA=4.220 d, 96.5us @ B=256):
  1. 48 B Frozen OLS5 Carrier Demodulation (f0_lo[12] + f0_hi[12], emp knots 14..42):
       - Computes exact linear carrier f0(s) from 5-Fam sums + 7 bitboard scalars
       - Trunk predicts ONLY bounded tactical residual delta_v -> V = 64 * tanh(f0/64 + vv)!
       - Carrier Demodulation residual target: dV* = atanh(clamp(V*/64, -0.995, 0.995)) - f0/64
  2. Restored Deep-PV Phase Buckets for 22-ply deep MCTS PV leaves (emp=10..22):
       - 6 Value+Win buckets: {52, 42, 34, 27, 20, 13}
       - 4 Policy buckets:    {50, 38, 27, 16}
  3. ZERO Toxic Uniform Label Smoothing:
       - DELETED train_v23_export.py's 10% uniform smoothing on corpus_v19/v21!
       - corpus_v19/v21 train Value + WDL + aux_eg ONLY.
       - Policy trained cleanly on s73_train.v6train (12x-TTA KD + Soft-Q) + ALL-MOVE hint-64 Soft-Q
         corpora (data/corpus_v7_s7_mcts_d14_softq.bin + results/v9_p2/corpus_v24_l14_hint64.bin)
         with Value-WDL-SoftQ Bellman Compatibility Loss (KL tau=2.0 + advantage regret + sign consistency)!
  4. Late-QAT (>= 80% epochs) + Closed-Form Nullspace Projection P_perp (< 0.5s ridge polish of val_w2
     on high-salience midgame fork boards in the orthogonal complement of clean corpus features)!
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

sys.path.insert(0, "bench")
sys.path.insert(0, "src")
sys.path.insert(0, "src/v2")
sys.path.insert(0, "src/v3")
sys.path.insert(0, "src/v4")
sys.path.insert(0, "src/v5")
sys.path.insert(0, "src/v6")
sys.path.insert(0, "src/v9")

from train_v2 import load_corpus, quantize_tensor_q115, build_exact_canon_tables
from train_v3 import build_d4_orbit_map, build_edge_mask, build_extra_global_masks
from train_v4 import prep_gpu_v4
from train_h13 import apply_d4, invert_d4_pol
from train_h21_softq import VAL500_NPZ, load_softq_corpus
from screen_v7g_vs_v7b import (
    load_v6train, q115_ste_soft, _as_qat_tensor,
    REC_IS_D10, REC_IS_D9, REC_IS_DEEP, REC_EG_OK,
)
from train_v17_export import build_d43_diag_adj_matrices, V17AxialDiagBlock
from train_v19_vonly_export import PAT8_SQS_18, PAT7_SQS_4, fit_ols_v19
from train_v20_export import evaluate_v20
from train_v21_export import load_extra_v5_list

MAGIC_AOI64_V24 = 0x3432584F  # "OX24"
VER_AOI64_V24   = 24


def phase_buckets_6_v24_torch(empties: torch.Tensor) -> torch.Tensor:
    """Exact piecewise-linear 6 Deep-PV buckets matching C++ phase_buckets_6_v24: {52, 42, 34, 27, 20, 13}."""
    e = empties.float()
    b0 = torch.where(e >= 52.0, torch.ones_like(e),
         torch.where(e >= 42.0, (e - 42.0) * 0.1, torch.zeros_like(e)))
    b1 = torch.where((e >= 42.0) & (e < 52.0), (52.0 - e) * 0.1,
         torch.where((e >= 34.0) & (e < 42.0), (e - 34.0) * 0.125, torch.zeros_like(e)))
    b2 = torch.where((e >= 34.0) & (e < 42.0), (42.0 - e) * 0.125,
         torch.where((e >= 27.0) & (e < 34.0), (e - 27.0) * (1.0 / 7.0), torch.zeros_like(e)))
    b3 = torch.where((e >= 27.0) & (e < 34.0), (34.0 - e) * (1.0 / 7.0),
         torch.where((e >= 20.0) & (e < 27.0), (e - 20.0) * (1.0 / 7.0), torch.zeros_like(e)))
    b4 = torch.where((e >= 20.0) & (e < 27.0), (27.0 - e) * (1.0 / 7.0),
         torch.where((e >= 13.0) & (e < 20.0), (e - 13.0) * (1.0 / 7.0), torch.zeros_like(e)))
    b5 = torch.where(e < 13.0, torch.ones_like(e),
         torch.where((e >= 13.0) & (e < 20.0), (20.0 - e) * (1.0 / 7.0), torch.zeros_like(e)))
    return torch.stack([b0, b1, b2, b3, b4, b5], dim=1)


def phase_buckets_4_v24_torch(empties: torch.Tensor) -> torch.Tensor:
    """Exact piecewise-linear 4 Deep-PV policy buckets matching C++ phase_buckets_4_v24: {50, 38, 27, 16}."""
    e = empties.float()
    b0 = torch.where(e >= 50.0, torch.ones_like(e),
         torch.where(e >= 38.0, (e - 38.0) * (1.0 / 12.0), torch.zeros_like(e)))
    b1 = torch.where((e >= 38.0) & (e < 50.0), (50.0 - e) * (1.0 / 12.0),
         torch.where((e >= 27.0) & (e < 38.0), (e - 27.0) * (1.0 / 11.0), torch.zeros_like(e)))
    b2 = torch.where((e >= 27.0) & (e < 38.0), (38.0 - e) * (1.0 / 11.0),
         torch.where((e >= 16.0) & (e < 27.0), (e - 16.0) * (1.0 / 11.0), torch.zeros_like(e)))
    b3 = torch.where(e < 16.0, torch.ones_like(e),
         torch.where((e >= 16.0) & (e < 27.0), (27.0 - e) * (1.0 / 11.0), torch.zeros_like(e)))
    return torch.stack([b0, b1, b2, b3], dim=1)


class Aoi64V24CarrierP32(nn.Module):
    def __init__(self):
        super().__init__()
        self.C = 32
        self.PW_H = 48
        self.N_UNIQ = 4
        self.N_TICKS = 4
        self.POL_H = 32
        self.N_PB = 6
        self.VAL_H = 32
        self.PAT_FAMS = 5
        self.VAL_IN = 3 * self.C + 33  # 129
        self.ORBITS = 10
        self.G_CTX = 6
        self.SE_R = 4
        self.N_SE = 2  # Deep Ticks 2 & 3
        self.F0_DIM = 12
        self.HDR_I16 = 104

        # 5-Family Pattern Tables (IDENTICAL offsets/scales to OX19/OX20/OX22/OX23!)
        self.pat_c24  = nn.Parameter(torch.randn(3280) * 0.02)
        self.pat_edge = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_row2 = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_d8   = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_d7   = nn.Parameter(torch.randn(560)  * 0.02)

        # Stem (16 -> 32)
        self.stem_w     = nn.Parameter(torch.randn(self.C, 16) * math.sqrt(2.0 / 16))
        self.stem_pat_g = nn.Parameter(torch.randn(self.C) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(self.ORBITS, self.C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, self.C))

        # Global Context Bus: aux32 -> g_ctx[6]
        self.glob_w     = nn.Parameter(torch.randn(self.G_CTX, 32) * math.sqrt(2.0 / 32))

        # Per-Tick Specialization (4 ticks) + Mid-Trunk PE (after tick 1)
        self.tick_rms_g = nn.Parameter(torch.ones(self.N_TICKS, self.C))
        self.tick_g     = nn.Parameter(torch.zeros(self.N_TICKS, self.C))
        self.tick_b     = nn.Parameter(torch.zeros(self.N_TICKS, self.C))
        self.mid_pos_b  = nn.Parameter(torch.zeros(2, self.ORBITS, self.C))

        # 4 Untied Uniform PW=48 C=32 Diag-Axial Blocks (192 total PW!)
        self.blocks = nn.ModuleList([V17AxialDiagBlock(self.C, self.PW_H, la_dk=0) for _ in range(self.N_UNIQ)])

        # 2 Rank-4 Bounded SE-FiLM Modules (Deep Ticks 2 & 3)
        self.se_w1 = nn.ParameterList([
            nn.Parameter(torch.randn(self.SE_R, self.C + 8) * math.sqrt(2.0 / (self.C + 8)))
            for _ in range(self.N_SE)
        ])
        self.se_w2 = nn.ParameterList([
            nn.Parameter(torch.zeros(self.C, self.SE_R))
            for _ in range(self.N_SE)
        ])
        self.final_rms_g = nn.Parameter(torch.ones(self.C))

        # 2x Policy Head (POL_H = 32, Deep-PV buckets {50, 38, 27, 16}!)
        self.pol_w1      = nn.Parameter(torch.randn(self.POL_H, self.C) * math.sqrt(2.0 / self.C))
        self.pol_pos_b1  = nn.Parameter(torch.zeros(2, self.ORBITS, self.POL_H))
        self.pol_ph_w1   = nn.Parameter(torch.zeros(2, self.POL_H))
        self.pol_film_g1 = nn.Parameter(torch.zeros(2, self.POL_H))
        self.pol_xm_w1   = nn.Parameter(torch.randn(2, self.C) * math.sqrt(2.0 / self.C))
        self.pol_ctx_w2  = nn.Parameter(torch.zeros(self.POL_H, 8))
        self.pol_w2      = nn.Parameter(torch.randn(4, self.POL_H) * math.sqrt(1.0 / self.POL_H))
        self.pol_b2      = nn.Parameter(torch.zeros(4))

        # 6-Phase-Bucket Full-Wave32 Value + Win Head (Deep-PV buckets {52, 42, 34, 27, 20, 13}!)
        self.val_skip = nn.Parameter(torch.zeros(self.N_PB, self.PAT_FAMS))
        self.val_w1   = nn.Parameter(torch.randn(self.VAL_H, self.VAL_IN) * math.sqrt(2.0 / self.VAL_IN))
        self.val_b1   = nn.Parameter(torch.zeros(self.VAL_H))
        self.val_w2   = nn.Parameter(torch.randn(self.N_PB, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.val_b2   = nn.Parameter(torch.zeros(self.N_PB))
        self.win_w2   = nn.Parameter(torch.randn(self.N_PB, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.win_b2   = nn.Parameter(torch.zeros(self.N_PB))

        # 48 B OLS5 Carrier Demodulation Parameters (learned smoothly at 0.2x LR from ep=1, frozen at qat_start!)
        self.f0_lo = nn.Parameter(torch.zeros(self.F0_DIM), requires_grad=True)
        self.f0_hi = nn.Parameter(torch.zeros(self.F0_DIM), requires_grad=True)

        # Train-Time ONLY Auxiliary 2-Bucket 5-Family Endgame OLS Head (emp=10..26)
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
            self.f0_lo, self.f0_hi,
        ])
        return ts

    def q115_byte_size(self):
        ts = self.export_tensor_list()
        raw_i16 = self.HDR_I16 + sum(t.numel() for t in ts)
        tot_i16 = ((raw_i16 + 7) // 8) * 8
        return tot_i16 * 2, len(ts), raw_i16

    def compute_pat_sums(self, planes14: torch.Tensor, qt: torch.Tensor):
        B = planes14.shape[0]; dev = planes14.device
        trits = planes14[:, 0].reshape(B, 64).long() + 2 * planes14[:, 1].reshape(B, 64).long()
        raw8 = (trits[:, self.pat8_sqs] * self.pat8_pows.unsqueeze(0)).sum(dim=-1)
        raw7 = (trits[:, self.pat7_sqs] * self.pat7_pows.unsqueeze(0)).sum(dim=-1)
        z1 = torch.zeros(1, device=dev, dtype=planes14.dtype)
        def lk1(tbl, lut, sgn, r):
            return torch.cat([z1, q115_ste_soft(tbl, qt)])[lut[r]] * sgn[r]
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

    def compute_eg12(self, planes14: torch.Tensor, empties: torch.Tensor, p_sums: torch.Tensor) -> torch.Tensor:
        dd  = (planes14[:, 0] - planes14[:, 1]).sum(dim=(1, 2))
        md  = (planes14[:, 3] - planes14[:, 4]).sum(dim=(1, 2))
        st  = planes14[:, 7].sum(dim=(1, 2))
        frd = (planes14[:, 5] - planes14[:, 6]).sum(dim=(1, 2))
        cor = (planes14[:, 0] - planes14[:, 1])[:, [0, 0, 7, 7], [0, 7, 0, 7]].sum(dim=1)
        par = torch.where((empties.long() & 1) == 1, torch.ones_like(empties), -torch.ones_like(empties))
        return torch.cat([p_sums, torch.stack([dd, md, st, frd, cor, par, torch.ones_like(empties)], dim=1)], dim=1)

    def forward_features(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat=False):
        B = planes14.shape[0]; C = self.C
        qt = _as_qat_tensor(qat, planes14.device)
        p_sums, q_ch14, q_ch15 = self.compute_pat_sums(planes14, qt)
        pat_tot = p_sums.sum(dim=1)
        ph = glob24[:, 1]
        ph2 = ph * ph

        c24s_max = q_ch14.amax(dim=1, keepdim=True)
        c24s_min = q_ch14.amin(dim=1, keepdim=True)
        c24m_max = q_ch15.amax(dim=1, keepdim=True)
        c24m_min = q_ch15.amin(dim=1, keepdim=True)

        aux32 = torch.cat([glob24, p_sums, c24s_max, c24s_min, ph2.unsqueeze(1)], dim=1)
        g_ctx = torch.tanh(F.linear(aux32, q115_ste_soft(self.glob_w, qt)))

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
        ], dim=1).permute(0, 2, 1)

        x = F.linear(pl16_cl, q115_ste_soft(self.stem_w, qt))
        x = x + pat_tot.view(B, 1, 1) * q115_ste_soft(self.stem_pat_g, qt).view(1, 1, C)
        x = x + q115_ste_soft(self.stem_pos_b, qt)[self.orbit_map64].unsqueeze(0)
        sph = q115_ste_soft(self.stem_ph_w, qt)
        x = x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, 1, C)
        x = F.hardswish(x)

        mpb = q115_ste_soft(self.mid_pos_b, qt)
        for t_idx in range(self.N_TICKS):
            se1 = self.se_w1[t_idx - 2] if t_idx >= 2 else None
            se2 = self.se_w2[t_idx - 2] if t_idx >= 2 else None
            x = self.blocks[t_idx](
                x, ph, ph2, self.M4_flat, g_ctx,
                self.tick_rms_g[t_idx], self.tick_g[t_idx], self.tick_b[t_idx],
                se1, se2, qt
            )
            if t_idx == 1:
                x = x + mpb[0][self.orbit_map64].unsqueeze(0) + ph.view(B, 1, 1) * mpb[1][self.orbit_map64].unsqueeze(0)

        inv_f = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        xf = x * inv_f * q115_ste_soft(self.final_rms_g, qt).view(1, 1, C)

        xm  = xf.mean(dim=1)
        xem = (xf * self.edge_mask64).sum(dim=1) * (1.0 / 28.0)
        xmx = xf.amax(dim=1)

        # 2x Policy Head (POL_H = 32, Deep-PV buckets {50, 38, 27, 16}!)
        pb4 = phase_buckets_4_v24_torch(empties)
        w_early = (pb4[:, 0] + pb4[:, 1]).view(B, 1, 1)
        w_late  = (pb4[:, 2] + pb4[:, 3]).view(B, 1, 1)
        p1 = F.linear(xf, q115_ste_soft(self.pol_w1, qt))
        pfg = q115_ste_soft(self.pol_film_g1, qt)
        pph = q115_ste_soft(self.pol_ph_w1, qt)
        ppb = q115_ste_soft(self.pol_pos_b1, qt)
        gp = (1.0 + ph.unsqueeze(1) * pfg[0] + ph2.unsqueeze(1) * pfg[1]).unsqueeze(1)
        bp = (ph.unsqueeze(1) * pph[0] + ph2.unsqueeze(1) * pph[1]).unsqueeze(1)
        bp = bp + w_early * ppb[0][self.orbit_map64].unsqueeze(0) + w_late * ppb[1][self.orbit_map64].unsqueeze(0)
        phid = F.hardswish(p1 * gp + bp)

        s_pol = torch.tanh(F.linear(xm, q115_ste_soft(self.pol_xm_w1, qt)))
        pw2_eff = torch.matmul(pb4, q115_ste_soft(self.pol_w2, qt)) + F.linear(
            torch.cat([s_pol, g_ctx], dim=1), q115_ste_soft(self.pol_ctx_w2, qt)
        )
        pb2_eff = (pb4 * q115_ste_soft(self.pol_b2, qt).unsqueeze(0)).sum(dim=1, keepdim=True)
        pol_logits = (phid * pw2_eff.unsqueeze(1)).sum(dim=-1) + pb2_eff

        # 6-Phase-Bucket Value + Win Head + Frozen OLS5 Carrier Demodulation!
        pb6 = phase_buckets_6_v24_torch(empties)
        gl33 = torch.cat([glob24, p_sums, c24s_max, c24s_min, c24m_max, c24m_min], dim=1)
        vin = torch.cat([xm, xem, xmx, gl33], dim=1)
        vh = F.hardswish(F.linear(vin, q115_ste_soft(self.val_w1, qt), q115_ste_soft(self.val_b1, qt)))
        vb = F.linear(vh, q115_ste_soft(self.val_w2, qt), q115_ste_soft(self.val_b2, qt))
        vsk = F.linear(p_sums, q115_ste_soft(self.val_skip, qt))
        wb = F.linear(vh, q115_ste_soft(self.win_w2, qt), q115_ste_soft(self.win_b2, qt))
        vv_delta = ((vb + vsk) * pb6).sum(dim=1)
        win_out = (wb * pb6).sum(dim=1)

        eg12 = self.compute_eg12(planes14, empties, p_sums)
        t_f0 = torch.clamp((empties - 14.0) * (1.0 / 28.0), 0.0, 1.0)
        f0_lo_q = q115_ste_soft(self.f0_lo, qt)
        f0_hi_q = q115_ste_soft(self.f0_hi, qt)
        f0 = (1.0 - t_f0) * (eg12 @ f0_lo_q) + t_f0 * (eg12 @ f0_hi_q)
        val_out = 64.0 * torch.tanh(f0 * (1.0 / 64.0) + vv_delta)

        t_eg = torch.clamp((empties - 10.0) * (1.0 / 16.0), 0.0, 1.0)
        aux_eg = (1.0 - t_eg) * (eg12 @ self.aux_eg_lo) + t_eg * (eg12 @ self.aux_eg_hi)
        return val_out, win_out, pol_logits, aux_eg, vv_delta, f0, vh, pb6

    def forward(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat=False):
        val_out, win_out, pol_logits, aux_eg, _, _, _, _ = self.forward_features(planes14, glob24, empties, qat=qat)
        return val_out, win_out, pol_logits, aux_eg


@torch.no_grad()
def fit_frozen_carrier_f0(model: Aoi64V24CarrierP32, tr: dict, device, max_n=220000, bs=8192):
    """Fit exact closed-form 2-knot Ridge OLS5 carrier f0_lo[12] / f0_hi[12] (knots emp=14..42) and freeze!"""
    model.eval()
    N = tr["N"]
    em = tr["empties"]
    idx = torch.nonzero((em >= 8.0) & (em <= 52.0), as_tuple=True)[0]
    if len(idx) > max_n:
        perm = torch.randperm(len(idx), device=device)[:max_n]
        idx = idx[perm]
    qt = torch.tensor(0.0, device=device)
    Phi_list, Y_list = [], []
    for s in range(0, len(idx), bs):
        ii = idx[s:s + bs]
        pl = tr["planes"][ii].float()
        e  = tr["empties"][ii]
        yv = tr["value"][ii].float()
        # Predict in atanh(V/64)*64 carrier space so f0/64 directly cancels the linear trend before tanh!
        y_at = 64.0 * torch.atanh(torch.clamp(yv * (1.0 / 64.0), -0.985, 0.985))
        p_sums, _, _ = model.compute_pat_sums(pl, qt)
        eg12 = model.compute_eg12(pl, e, p_sums)
        t_f0 = torch.clamp((e - 14.0) * (1.0 / 28.0), 0.0, 1.0).unsqueeze(1)
        phi = torch.cat([(1.0 - t_f0) * eg12, t_f0 * eg12], dim=1)
        Phi_list.append(phi.double())
        Y_list.append(y_at.double())
    Phi = torch.cat(Phi_list, dim=0)
    Y = torch.cat(Y_list, dim=0)
    A = Phi.T @ Phi + 25.0 * torch.eye(24, device=device, dtype=torch.float64)
    w = torch.linalg.solve(A, Phi.T @ Y).float()
    model.f0_lo.data.copy_(w[:12])
    model.f0_hi.data.copy_(w[12:])
    pred_f0 = (Phi.float() @ w)
    rmse_disc = float(((64.0 * torch.tanh(pred_f0 / 64.0) - tr["value"][idx].float()) ** 2).mean().sqrt())
    return rmse_disc


@torch.no_grad()
def nullspace_ridge_polish_val_w2(model: Aoi64V24CarrierP32, tr: dict, sq_data: dict, device, max_clean=65536, bs=4096):
    """
    Closed-Form Nullspace Projection P_perp (< 0.5s):
    Polishes val_w2[6, 32] on high-salience midgame fork Soft-Q boards strictly in the orthogonal
    complement of the dominant clean-corpus readout subspace, preserving global calibration!
    """
    if sq_data is None or sq_data["N"] < 512:
        return False
    model.eval()
    # 1. Collect clean-corpus readout design matrix Z_clean (N_c, 6*32=192)
    N_c = min(max_clean, tr["N"])
    perm_c = torch.randperm(tr["N"], device=device)[:N_c]
    G_clean = torch.zeros(192, 192, device=device, dtype=torch.float64)
    for s in range(0, N_c, bs):
        ii = perm_c[s:s + bs]
        _, _, _, _, _, _, vh, pb6 = model.forward_features(tr["planes"][ii].float(), tr["glob"][ii], tr["empties"][ii], qat=True)
        Z = (pb6.unsqueeze(2) * vh.unsqueeze(1)).reshape(-1, 192).double()
        G_clean.add_(Z.T @ Z)
    G_clean.div_(float(N_c))
    # Top-k principal subspace of clean corpus -> orthogonal projector P_perp = I - U_k U_k^T
    evals, evecs = torch.linalg.eigh(G_clean)
    # Keep top 48 clean directions strictly frozen; allow polish strictly in remaining 144-dim nullspace!
    U_top = evecs[:, -48:]
    P_perp = torch.eye(192, device=device, dtype=torch.float64) - U_top @ U_top.T

    # 2. Collect high-salience competitive Soft-Q fork boards (emp=18..46, |val|<=16)
    m_sq = (sq_data["empties"] >= 18.0) & (sq_data["empties"] <= 46.0) & (sq_data["value"].abs() <= 16.0)
    idx_sq = torch.nonzero(m_sq, as_tuple=True)[0]
    if len(idx_sq) < 512:
        return False
    G_sq = torch.zeros(192, 192, device=device, dtype=torch.float64)
    b_sq = torch.zeros(192, device=device, dtype=torch.float64)
    for s in range(0, len(idx_sq), bs):
        ii = idx_sq[s:s + bs]
        v_pred, _, _, _, vv_d, f0, vh, pb6 = model.forward_features(sq_data["planes"][ii].float(), sq_data["glob"][ii], sq_data["empties"][ii], qat=True)
        Z = (pb6.unsqueeze(2) * vh.unsqueeze(1)).reshape(-1, 192).double()
        y_at = torch.atanh(torch.clamp(sq_data["value"][ii].float() * (1.0 / 64.0), -0.99, 0.99))
        cur_at = f0 * (1.0 / 64.0) + vv_d
        res = (y_at - cur_at).double()
        G_sq.add_(Z.T @ Z)
        b_sq.add_(Z.T @ res)
    G_sq.div_(float(len(idx_sq)))
    b_sq.div_(float(len(idx_sq)))

    # Solve damped ridge strictly in P_perp subspace: min ||Z P_perp d - res||^2 + lam ||d||^2
    Gp = P_perp @ G_sq @ P_perp + 2.5 * torch.eye(192, device=device, dtype=torch.float64)
    bp = P_perp @ b_sq
    dw = (P_perp @ torch.linalg.solve(Gp, bp)).float().reshape(6, 32)
    # Conservative step (0.35x) so Q1.15 dynamic range stays super clean
    model.val_w2.data.add_(dw, alpha=0.35)
    return True


def export_v24_q115_bin(model: Aoi64V24CarrierP32, out_path: str):
    tensors = model.export_tensor_list()
    n_scales = len(tensors)
    assert n_scales == 72 and n_scales <= 80, f"Scale count mismatch: {n_scales}"

    hdr = np.zeros(model.HDR_I16, dtype=np.int16)
    hdr[0] = np.int16(np.uint16(MAGIC_AOI64_V24 & 0xFFFF))
    hdr[1] = np.int16(np.uint16((MAGIC_AOI64_V24 >> 16) & 0xFFFF))
    hdr[2] = np.int16(VER_AOI64_V24)
    hdr[3] = np.int16(n_scales)

    chunks = [hdr]
    for sc_idx, t in enumerate(tensors):
        q, sc_bits = quantize_tensor_q115(t)
        hdr[16 + sc_idx] = np.int16(np.uint16(sc_bits))
        chunks.append(q)

    raw_i16 = sum(c.size for c in chunks)
    tot_i16 = ((raw_i16 + 7) // 8) * 8
    tot_bytes = tot_i16 * 2
    assert tot_bytes == 64976 and tot_bytes <= 65331 and (tot_bytes % 16 == 0), f"Bad size: {tot_bytes}"
    if tot_i16 > raw_i16:
        chunks.append(np.zeros(tot_i16 - raw_i16, dtype=np.int16))

    full = np.concatenate(chunks, axis=0)
    assert full.dtype == np.int16 and full.size * 2 == tot_bytes
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    full.tofile(out_path)
    return tot_bytes


def load_softq_list(paths: list[str], device, masks):
    Ps, Os, mvs, vals, emps, qs = [], [], [], [], [], []
    for p in paths:
        if p and os.path.isfile(p):
            d = load_softq_corpus(p)
            Ps.append(d["P"]); Os.append(d["O"]); mvs.append(d["move"])
            vals.append(d["value"]); emps.append(d["empties"]); qs.append(d["q"])
            print(f"[V24 SoftQ] Loaded {len(d['P']):,} hint-64 Soft-Q recs from {p}", flush=True)
    if not Ps:
        return None
    raw = {
        "P": torch.cat(Ps, dim=0),
        "O": torch.cat(Os, dim=0),
        "move": torch.cat(mvs, dim=0),
        "value": torch.cat(vals, dim=0),
        "empties": torch.cat(emps, dim=0),
    }
    sq = prep_gpu_v4(raw, device, masks)
    sq["q_all"] = torch.cat(qs, dim=0).reshape(-1, 8, 8).to(device)
    print(f"[V24 SoftQ Total] {sq['N']:,} dense all-move hint-64 Soft-Q recs!", flush=True)
    return sq


V28_CLOSE_DT = np.dtype([
    ("P", "<u8"), ("O", "<u8"), ("move", "u1"), ("val", "i1"), ("empties", "u1"), ("flags", "u1"),
], align=False)


def load_close_d16_bin(path: str, device: torch.device, masks):
    if not path or not os.path.isfile(path):
        return None
    arr = np.fromfile(path, dtype=V28_CLOSE_DT)
    n = len(arr)
    if n == 0:
        return None
    raw = {
        "P": torch.from_numpy(arr["P"].view(np.int64).copy()),
        "O": torch.from_numpy(arr["O"].view(np.int64).copy()),
        "move": torch.from_numpy(arr["move"].astype(np.int64)),
        "value": torch.from_numpy(arr["val"].astype(np.float32)),
        "empties": torch.from_numpy(arr["empties"].astype(np.float32)),
    }
    d = prep_gpu_v4(raw, device, masks)
    d["N"] = n
    print(f"[V28 Close-d16] Loaded {n:,} crisp d16 close-game recs from {path}", flush=True)
    return d


def close_focal_mult(yv: torch.Tensor) -> torch.Tensor:
    av = yv.abs()
    w = torch.where(av <= 6.0, torch.full_like(av, 2.5),
                    torch.where(av <= 16.0, torch.ones_like(av), torch.full_like(av, 0.35)))
    return w


@torch.no_grad()
def eval_close_d18(model, va18, qat=True):
    model.eval()
    pl = va18["planes"].float(); gl = va18["glob"]; em = va18["empties"]
    yv = va18["value"]; mv = va18["move"]
    pvs, wls, pols = [], [], []
    for i in range(0, len(em), 4096):
        pv, wl, pol, _ = model(pl[i:i+4096], gl[i:i+4096], em[i:i+4096], qat=qat)
        pvs.append(pv); wls.append(wl); pols.append(pol)
    pv = torch.cat(pvs); wl = torch.cat(wls); pol = torch.cat(pols)
    leg = pl[:, 3].reshape(-1, 64) > 0.5
    pred_mv = pol.masked_fill(~leg, -1e9).argmax(dim=1)
    def stats_for(mask):
        n = int(mask.sum())
        if n == 0:
            return {"n": 0, "mae": 0.0, "rmse": 0.0, "sign": 0.0, "t1": 0.0}
        p_m = pv[mask]; y_m = yv[mask]; w_m = wl[mask]
        mae = float((p_m - y_m).abs().mean())
        rmse = float(torch.sqrt(((p_m - y_m) ** 2).mean()))
        nz = y_m != 0
        sgn = float(((w_m[nz] > 0) == (y_m[nz] > 0)).float().mean() * 100.0) if int(nz.sum()) > 0 else 0.0
        t1 = float((pred_mv[mask] == mv[mask]).float().mean() * 100.0)
        return {"n": n, "mae": mae, "rmse": rmse, "sign": sgn, "t1": t1}
    m_all_c = (em >= 27.0) & (yv.abs() <= 6.0)
    m_31_38 = (em >= 31.0) & (em <= 38.0) & (yv.abs() <= 6.0)
    return stats_for(m_all_c), stats_for(m_31_38)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-rand", type=str, default="", help="CPU-only: export random-init OX24 bin & verify D4")
    ap.add_argument("--corpus", type=str, default="results/v9_p2/v9_train.v6train")
    ap.add_argument("--softq-corpora", type=str,
                    default="data/corpus_v7_s7_mcts_d14_softq.bin,results/v9_p2/corpus_v24_l12_hint64.bin")
    ap.add_argument("--extra-val-corpora", type=str,
                    default="results/v9_p2/corpus_v19_l16_mid.bin,results/v9_p2/corpus_v21_l14_mid.bin")
    ap.add_argument("--close-d16-bin", type=str, default="", help="Optional V28 crisp d16 close-game corpus")
    ap.add_argument("--bs-close-d16", type=int, default=256)
    ap.add_argument("--w-close-d16", type=float, default=1.20)
    ap.add_argument("--close-focal", action="store_true", help="2.5x |v|<=6, 1.0x 7..16, 0.35x >16 Value+WDL weighting")
    ap.add_argument("--huber-beta", type=float, default=1.5)
    ap.add_argument("--out-bin", type=str, default="")
    ap.add_argument("--out-pt", type=str, default="")
    ap.add_argument("--epochs", type=int, default=76)
    ap.add_argument("--qat-start", type=int, default=62)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--bs-sq", type=int, default=256)
    ap.add_argument("--bs-extra", type=int, default=1024)
    ap.add_argument("--w-sq", type=float, default=0.40)
    ap.add_argument("--w-extra", type=float, default=0.70)
    ap.add_argument("--pol-v9-mult", type=float, default=1.18)
    ap.add_argument("--lr", type=float, default=9.5e-3)
    ap.add_argument("--pat-wd", type=float, default=4.0e-3)
    ap.add_argument("--oth-wd", type=float, default=1.8e-4)
    ap.add_argument("--end-downw", type=float, default=0.80)
    ap.add_argument("--mid-upw", type=float, default=1.35)
    ap.add_argument("--eg-weight", type=float, default=0.18)
    ap.add_argument("--ema-decay", type=float, default=0.9968)
    ap.add_argument("--swa-last", type=int, default=7)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    if args.export_rand:
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        dev_cpu = torch.device("cpu")
        masks_cpu = build_extra_global_masks(dev_cpu)
        m = Aoi64V24CarrierP32().to(dev_cpu).eval()
        with torch.no_grad():
            for p in m.parameters():
                if p.abs().max() < 1e-6:
                    p.normal_(0.0, 0.05)
            # Non-zero carrier weights to thoroughly test carrier parity!
            m.f0_lo.data.normal_(0.0, 0.25)
            m.f0_hi.data.normal_(0.0, 0.25)
        nb, nsc, raw_i16 = m.q115_byte_size()
        assert nb == 64976 and nb <= 65331 and nsc == 72
        raw_v18 = load_corpus("data/val_d18.bin")
        sub = {k: v[:16] for k, v in raw_v18.items() if isinstance(v, (np.ndarray, torch.Tensor)) and len(v) >= 16}
        va_sub = prep_gpu_v4(sub, dev_cpu, masks_cpu)
        with torch.no_grad():
            pl0 = va_sub["planes"].float(); gl0 = va_sub["glob"]; em0 = va_sub["empties"]
            v0, w0, p0, _ = m(pl0, gl0, em0, qat=True)
            dv = dw = dp = 0.0
            for sy in range(1, 8):
                vs, ws, ps, _ = m(apply_d4(pl0, sy), gl0, em0, qat=True)
                ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
                dv = max(dv, float((v0 - vs).abs().max()))
                dw = max(dw, float((w0 - ws).abs().max()))
                dp = max(dp, float((p0 - ps_inv).abs().max()))
        assert dv < 1e-3 and dw < 1e-3 and dp < 1e-3, f"D4 FAIL dv={dv} dw={dw} dp={dp}"
        sz = export_v24_q115_bin(m, args.export_rand)
        print(f"[V24-Carrier-P32 CPU Export PASS] {args.export_rand}: {sz:,} B ({sz/1024:.3f} KB <= 63.800 KB), "
              f"raw_i16={raw_i16}, scales={nsc}/80 | PyTorch D4 dv={dv:.2e} dw={dw:.2e} dp={dp:.2e}", flush=True)
        return

    assert args.out_bin, "--out-bin is required for training"
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    masks = build_extra_global_masks(device)
    val500 = dict(np.load(VAL500_NPZ))

    t0 = time.time()
    corpus_path = args.corpus
    if not os.path.isfile(corpus_path):
        corpus_path = "results/v9_p2/v9_train.v6train"
    recs = load_v6train(corpus_path)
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
    if args.close_focal:
        fw = close_focal_mult(tr["value"])
        fw = fw / fw.mean().clamp_min(1e-6)
        tr["w_val"] = tr["w_val"] * fw
        print(f"[V24 Close-Focal ON] huber_beta={args.huber_beta:.2f} | |v|<=6: 2.5x, 7..16: 1.0x, >16: 0.35x (norm mean=1.00)", flush=True)

    sq_paths = [p.strip() for p in args.softq_corpora.split(",") if p.strip()]
    sq_data = load_softq_list(sq_paths, device, masks)
    ex_paths = [p.strip() for p in args.extra_val_corpora.split(",") if p.strip()]
    ex = load_extra_v5_list(ex_paths, device, masks)
    cd16 = load_close_d16_bin(args.close_d16_bin, device, masks) if args.close_d16_bin else None

    raw_v18 = load_corpus("data/val_d18.bin")
    va18 = prep_gpu_v4(raw_v18, device, masks)
    print(f"[V24-Carrier-P32 Train] Loaded {N_all:,} recs ({os.path.basename(corpus_path)}) in {time.time()-t0:.1f}s", flush=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = Aoi64V24CarrierP32().to(device)
    nb, nsc, _ = model.q115_byte_size()
    assert nb == 64976 and nb <= 65331 and nsc == 72

    model.eval()
    with torch.no_grad():
        pl0 = va18["planes"][:16].float(); gl0 = va18["glob"][:16]; em0 = va18["empties"][:16]
        v0, w0, p0, _ = model(pl0, gl0, em0, qat=True)
        dv = dw = dp = 0.0
        for sy in range(1, 8):
            vs, ws, ps, _ = model(apply_d4(pl0, sy), gl0, em0, qat=True)
            ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
            dv = max(dv, float((v0 - vs).abs().max()))
            dw = max(dw, float((w0 - ws).abs().max()))
            dp = max(dp, float((p0 - ps_inv).abs().max()))
        assert dv < 1e-3 and dw < 1e-3 and dp < 1e-3, f"D4 FAIL dv={dv} dw={dw} dp={dp}"
    print(f"=== [Aoi-64 V24-Carrier-P32 ('OX24')] bytes={nb:,} B ({nb/1024:.3f} KB <= 63.80 KB, {nsc}/80 scales) | "
          f"D4 dv={dv:.1e} dp={dp:.1e} | ep={args.epochs} (QAT>={args.qat_start}) sq={sq_data['N'] if sq_data else 0:,} ex_val={ex['N'] if ex else 0:,} ===", flush=True)

    ema_model = copy.deepcopy(model)
    train_fn = torch.compile(model)
    qat_zero = torch.tensor(0.0, device=device, dtype=torch.float32)
    qat_one  = torch.tensor(1.0, device=device, dtype=torch.float32)

    pat_params = [p for n, p in model.named_parameters() if n.startswith("pat_")]
    f0_params  = [p for n, p in model.named_parameters() if n.startswith("f0_")]
    oth_params = [p for n, p in model.named_parameters() if (not n.startswith("pat_")) and (not n.startswith("f0_")) and p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": oth_params, "lr": args.lr,        "weight_decay": args.oth_wd},
        {"params": pat_params, "lr": args.lr * 1.25, "weight_decay": args.pat_wd},
        {"params": f0_params,  "lr": args.lr * 0.20, "weight_decay": 1.0e-3},
    ], betas=(0.9, 0.98))

    spe = max(1, N_all // args.bs)
    n_drop = spe * args.bs
    total_steps = args.epochs * spe
    min_lr = 6.0e-5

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

    def aug_d4_batch(pl, mv=None, q_mat=None, tp=None):
        sym = torch.randint(0, 8, (pl.shape[0],), device=device)
        mt, mv_f, mh = (sym & 4) != 0, (sym & 2) != 0, (sym & 1) != 0
        pl = torch.where(mt[:, None, None, None], pl.transpose(2, 3), pl)
        pl = torch.where(mv_f[:, None, None, None], pl.flip(2), pl)
        pl = torch.where(mh[:, None, None, None], pl.flip(3), pl)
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
        return pl, mv_aug, q_flat, tp_flat

    for ep in range(1, args.epochs + 1):
        # Smooth end-to-end carrier: freeze f0_lo/f0_hi cleanly at smoothed EMA weights for Late-QAT (ZERO shock!)
        if ep == args.qat_start:
            model.f0_lo.data.copy_(ema_model.f0_lo.data)
            model.f0_hi.data.copy_(ema_model.f0_hi.data)
            model.f0_lo.requires_grad_(False)
            model.f0_hi.requires_grad_(False)
            print(f"  [V24 Carrier Freeze @ ep={ep}] Froze EMA-smoothed 48B f0_lo/f0_hi for Late-QAT (zero shock!)", flush=True)

        model.train()
        uq = qat_one if (ep >= args.qat_start) else qat_zero
        perm = torch.randperm(N_all, device=device)[:n_drop]

        for s in range(0, n_drop, args.bs):
            idx = perm[s:s + args.bs]
            pl = tr["planes"][idx].float(); gl = tr["glob"][idx]; em = tr["empties"][idx]
            mv = tr["move"][idx]; yv = tr["value"][idx]
            w_val = tr["w_val"][idx]; w_pol = tr["w_pol"][idx]; w_eg = tr["w_eg"][idx]
            is_d10 = tr["is_d10_sq"][idx]; is_d9 = tr["is_d9_sq"][idx]
            is_deep = tr["is_deep"][idx]; eg_ok = tr["eg_ok"][idx]
            q_mat = tr["q_soft"][idx].float(); tv = tr["t_val"][idx].float()
            tw = tr["t_win"][idx].float(); tp = tr["t_pol"][idx].float()

            pl, mv_aug, q_flat, tp_flat = aug_d4_batch(pl, mv, q_mat, tp)
            Bp = pl.shape[0]

            pls = [pl]; gls = [gl]; ems = [em]
            Bsq = 0
            if sq_data is not None and args.bs_sq > 0:
                s_idx = torch.randint(0, sq_data["N"], (args.bs_sq,), device=device)
                spl = sq_data["planes"][s_idx].float(); sgl = sq_data["glob"][s_idx]; sem = sq_data["empties"][s_idx]
                syv = sq_data["value"][s_idx].float(); sq_q = sq_data["q_all"][s_idx].float()
                spl, _, sq_q_flat, _ = aug_d4_batch(spl, None, sq_q, None)
                pls.append(spl); gls.append(sgl); ems.append(sem)
                Bsq = spl.shape[0]
            Bex = 0
            if ex is not None and args.bs_extra > 0:
                e_idx = torch.randint(0, ex["N"], (args.bs_extra,), device=device)
                epl = ex["planes"][e_idx].float(); egl = ex["glob"][e_idx]; eem = ex["empties"][e_idx]
                eyv = ex["value"][e_idx]; ew = ex["w_ex"][e_idx]
                if args.close_focal:
                    efw = close_focal_mult(eyv)
                    ew = ew * (efw / efw.mean().clamp_min(1e-6))
                epl, _, _, _ = aug_d4_batch(epl)
                pls.append(epl); gls.append(egl); ems.append(eem)
                Bex = epl.shape[0]
            Bcd = 0
            if cd16 is not None and args.bs_close_d16 > 0:
                c_idx = torch.randint(0, cd16["N"], (args.bs_close_d16,), device=device)
                cpl = cd16["planes"][c_idx].float(); cgl = cd16["glob"][c_idx]; cem = cd16["empties"][c_idx]
                cmv = cd16["move"][c_idx]; cyv = cd16["value"][c_idx]
                cpl, cmv_aug, _, _ = aug_d4_batch(cpl, cmv, None, None)
                pls.append(cpl); gls.append(cgl); ems.append(cem)
                Bcd = cpl.shape[0]

            pl_cat = torch.cat(pls, dim=0); gl_cat = torch.cat(gls, dim=0); em_cat = torch.cat(ems, dim=0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pv_all, wl_all, pol_all, peg_all = train_fn(pl_cat, gl_cat, em_cat, qat=uq)
            pv_all, wl_all, pol_all, peg_all = pv_all.float(), wl_all.float(), pol_all.float(), peg_all.float()

            pred_v = pv_all[:Bp]; win_l = wl_all[:Bp]; pol_l = pol_all[:Bp]; pred_eg = peg_all[:Bp]

            # Primary s73/v9 loss: Value + Carrier-consistent WDL + KD + Soft-Q Policy
            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=args.huber_beta, reduction="none") * w_val).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * w_val).mean()
            # Value-WDL sign consistency (draft §10.3 Bellman compatibility)
            loss_vw_cons = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(pred_v.detach() * 0.25), reduction="none") * w_val).mean() * 0.08
            loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * w_val * tr["t_val_w"][idx]).mean()
            loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * w_val * 0.22).mean()
            eg_m = ((em >= 10.0) & (em <= 26.0) & eg_ok).float()
            loss_eg = (F.smooth_l1_loss(pred_eg, yv, beta=2.0, reduction="none") * w_eg * eg_m).sum() / (eg_m.sum() + 1e-6)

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
            reg_loss = (F.smooth_l1_loss(pol_l - pol_opt, tgt_reg, beta=1.0, reduction="none") * q_valid.float()).sum(dim=1) / q_valid.float().sum(dim=1).clamp_min(1.0)

            ce_raw = F.cross_entropy(ml, mv_aug, reduction="none")
            f_d10 = is_d10.float(); f_d9 = is_d9.float(); f_non = (1.0 - f_d10 - f_d9).clamp_min(0.0)
            pol_per_b = (
                f_d10 * (0.65 * kl_sq18 + 0.25 * reg_loss + 0.95 * kl_kd)
                + f_d9 * (0.15 * kl_sq20 + 1.05 * kl_kd)
                + f_non * (1.05 * kl_kd)
                + is_deep.float() * (0.30 * ce_raw)
            )
            loss = loss_v + loss_kd_v + 1.20 * loss_w + loss_vw_cons + loss_kd_w + args.pol_v9_mult * (pol_per_b * w_pol).mean() + args.eg_weight * loss_eg

            # Dense All-Move hint-64 Soft-Q Batch (Bellman Compatibility: KL tau=2.0 + Advantage Regret + Value + WDL!)
            if Bsq > 0:
                spv = pv_all[Bp:Bp + Bsq]; swl = wl_all[Bp:Bp + Bsq]; spol = pol_all[Bp:Bp + Bsq]; speg = peg_all[Bp:Bp + Bsq]
                sleg = spl[:, 3].reshape(-1, 64) > 0.5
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
                sloss_v_vec = F.smooth_l1_loss(spv, syv, beta=args.huber_beta, reduction="none")
                sy_win = torch.where(syv > 0, torch.ones_like(syv), torch.where(syv < 0, torch.zeros_like(syv), torch.full_like(syv, 0.5)))
                sloss_w_vec = F.binary_cross_entropy_with_logits(swl, sy_win, reduction="none")
                if args.close_focal:
                    sfw = close_focal_mult(syv)
                    sfw = sfw / sfw.mean().clamp_min(1e-6)
                    sloss_v = (sloss_v_vec * sfw).mean()
                    sloss_w = (sloss_w_vec * sfw).mean()
                else:
                    sloss_v = sloss_v_vec.mean()
                    sloss_w = sloss_w_vec.mean()
                sloss_cons = F.binary_cross_entropy_with_logits(swl, torch.sigmoid(spv.detach() * 0.25)) * 0.08
                seg_m = ((sem >= 10.0) & (sem <= 26.0)).float()
                sloss_eg = (F.smooth_l1_loss(speg, syv, beta=2.0, reduction="none") * seg_m).sum() / (seg_m.sum() + 1e-6)
                loss = loss + args.w_sq * (sloss_v + 1.20 * sloss_w + sloss_cons + 1.10 * skl_sq20.mean() + 0.35 * sreg.mean() + args.eg_weight * sloss_eg)

            # Extra l=14 Value-Only Batch (corpus_v19/v21): ZERO uniform label smoothing policy CE!
            if Bex > 0:
                o_ex = Bp + Bsq
                epv = pv_all[o_ex:o_ex + Bex]; ewl = wl_all[o_ex:o_ex + Bex]; epeg = peg_all[o_ex:o_ex + Bex]
                ey_win = torch.where(eyv > 0, torch.ones_like(eyv), torch.where(eyv < 0, torch.zeros_like(eyv), torch.full_like(eyv, 0.5)))
                eloss_v = (F.smooth_l1_loss(epv, eyv, beta=args.huber_beta, reduction="none") * ew).mean()
                eloss_w = (F.binary_cross_entropy_with_logits(ewl, ey_win, reduction="none") * ew).mean()
                eeg_m = ((eem >= 10.0) & (eem <= 26.0)).float()
                eloss_eg = (F.smooth_l1_loss(epeg, eyv, beta=2.0, reduction="none") * eeg_m).sum() / (eeg_m.sum() + 1e-6)
                loss = loss + args.w_extra * (eloss_v + 1.20 * eloss_w + args.eg_weight * eloss_eg)

            # Crisp V28 Close-Game d16 Batch (|v|<=6, emp=27..54): Value + WDL + Clean Best-Move CE (ZERO uniform smoothing!)
            if Bcd > 0:
                o_cd = Bp + Bsq + Bex
                cpv = pv_all[o_cd:o_cd + Bcd]; cwl = wl_all[o_cd:o_cd + Bcd]; cpol = pol_all[o_cd:o_cd + Bcd]
                cy_win = torch.where(cyv > 0, torch.ones_like(cyv), torch.where(cyv < 0, torch.zeros_like(cyv), torch.full_like(cyv, 0.5)))
                cfw = close_focal_mult(cyv) if args.close_focal else torch.ones_like(cyv)
                cfw = cfw / cfw.mean().clamp_min(1e-6)
                closs_v = (F.smooth_l1_loss(cpv, cyv, beta=args.huber_beta, reduction="none") * cfw).mean()
                closs_w = (F.binary_cross_entropy_with_logits(cwl, cy_win, reduction="none") * cfw).mean()
                closs_cons = F.binary_cross_entropy_with_logits(cwl, torch.sigmoid(cpv.detach() * 0.25)) * 0.08
                cleg = cpl[:, 3].reshape(-1, 64) > 0.5
                cml = cpol.masked_fill(~cleg, -1e9)
                closs_ce = F.cross_entropy(cml, cmv_aug)
                loss = loss + args.w_close_d16 * (closs_v + 1.25 * closs_w + closs_cons + 0.55 * closs_ce)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            gstep += 1

            ema_d = min(args.ema_decay, (1.0 + gstep) / (10.0 + gstep))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    if pm.requires_grad:
                        pe.data.mul_(ema_d).add_(pm.data, alpha=1.0 - ema_d)

        if args.swa_last > 0 and ep > args.epochs - args.swa_last:
            if swa_sum is None:
                swa_sum = {k: v.detach().float().clone() for k, v in ema_model.state_dict().items()}
            else:
                for k, v in ema_model.state_dict().items():
                    swa_sum[k].add_(v.detach().float())
            swa_cnt += 1

        if ep in (1, 15, 30, 45, args.qat_start) or (ep >= args.qat_start + 2 and (ep % 3 == 0 or ep == args.epochs)):
            ev = evaluate_v20(ema_model, va18, val500, qat=True)
            mark = ""
            if ep >= args.qat_start + 2 and ev["comp_v20"] < best_sel:
                best_sel = ev["comp_v20"]; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(f"  [V24] ep={ep:2d} ({(time.time()-t_loop)/60:.2f}m) | MAE23={ev['mae23']:.3f} "
                  f"[47+:{ev['mae_op']:.3f} 39-46:{ev['mae_em']:.3f} 33-38:{ev['mae_cm']:.3f} 28-32:{ev['mae_lm']:.3f} 23-27:{ev['mae_pe']:.3f}] | "
                  f"MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} | Win23={ev['win23']:.2f}% T1_23={ev['t1_23']:.2f}% | "
                  f"SQ: T1R={ev['t1r']:.3f} Exp={ev['exp']:.3f} Opt={ev['opt']:.1f}% KL1.3={ev['kl13']:.3f} | c20={ev['comp_v20']:.4f}{mark}", flush=True)

    train_min = (time.time() - t_loop) / 60.0
    if best_state is not None:
        ema_model.load_state_dict(best_state)
    if swa_sum is not None and swa_cnt >= 2:
        swa_state = {k: (v / float(swa_cnt)).to(ema_model.state_dict()[k].dtype) for k, v in swa_sum.items()}
        ema_model.load_state_dict(swa_state)
        ev_swa = evaluate_v20(ema_model, va18, val500, qat=True)
        print(f"  [V24 Tail-SWA ({swa_cnt} snaps)] MAE23={ev_swa['mae23']:.3f} MID={ev_swa['mid_r']:.3f} LA={ev_swa['la_r']:.3f} Win23={ev_swa['win23']:.2f}% c20={ev_swa['comp_v20']:.4f} (vs best={best_sel:.4f})", flush=True)
        if ev_swa["comp_v20"] >= best_sel and best_state is not None:
            ema_model.load_state_dict(best_state)
        else:
            best_sel = ev_swa["comp_v20"]
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    # Closed-Form Nullspace Projection P_perp polish on high-salience midgame fork Soft-Q boards (< 0.5s!)
    pre_pol_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
    t_np = time.time()
    if nullspace_ridge_polish_val_w2(ema_model, tr, sq_data, device):
        ev_np = evaluate_v20(ema_model, va18, val500, qat=True)
        kept = ev_np["comp_v20"] < best_sel
        print(f"  [V24 Nullspace P_perp ({time.time()-t_np:.2f}s)] MID={ev_np['mid_r']:.3f} LA={ev_np['la_r']:.3f} c20={ev_np['comp_v20']:.4f} (vs {best_sel:.4f} -> {'KEEP' if kept else 'REVERT'})", flush=True)
        if not kept:
            ema_model.load_state_dict(pre_pol_state)

    ev_q = evaluate_v20(ema_model, va18, val500, qat=True)
    ev_f = evaluate_v20(ema_model, va18, val500, qat=False)
    cl_27, cl_31 = eval_close_d18(ema_model, va18, qat=True)
    sz = export_v24_q115_bin(ema_model, args.out_bin)
    (w24_5, r5_all, r5_18, r5_22), (w20_3, r3_all, r3_18, r3_22), n_ols = fit_ols_v19(ema_model, recs, va18, raw_v18, device, masks)
    if args.out_pt:
        torch.save({"model": ema_model.state_dict(), "ev_q": ev_q, "cl_27": cl_27, "cl_31": cl_31, "ols5": w24_5, "ols3": w20_3, "best_ep": best_ep}, args.out_pt)

    print(f"\n=== [V24-Carrier-P32 COMPLETE ({sz:,} B = {sz/1024:.3f} KB, {train_min:.2f}m, best_ep={best_ep})] ===", flush=True)
    print(f"  Exported: {args.out_bin}", flush=True)
    print(f"  val_d18 (Q1.15, emp>=23): MAE23={ev_q['mae23']:.3f} [47+:{ev_q['mae_op']:.3f}({ev_q['sv_op']:.1f}%) 39-46:{ev_q['mae_em']:.3f}({ev_q['sv_em']:.1f}%) "
          f"33-38:{ev_q['mae_cm']:.3f}({ev_q['sv_cm']:.1f}%) 28-32:{ev_q['mae_lm']:.3f}({ev_q['sv_lm']:.1f}%) 23-27:{ev_q['mae_pe']:.3f}({ev_q['sv_pe']:.1f}%)]", flush=True)
    print(f"  Close-Game (|v|<=6, emp>=27, n={cl_27['n']}): MAE={cl_27['mae']:.3f} RMSE={cl_27['rmse']:.3f} Sign={cl_27['sign']:.2f}% T1={cl_27['t1']:.2f}% | "
          f"31..38 (n={cl_31['n']}): MAE={cl_31['mae']:.3f} Sign={cl_31['sign']:.2f}% T1={cl_31['t1']:.2f}%", flush=True)
    print(f"  Deep-PV (emp=1..22): 19-22={ev_q['mae_s22']:.3f}({ev_q['sv_s22']:.1f}%) 1-18={ev_q['mae_en']:.3f}({ev_q['sv_en']:.1f}%)", flush=True)
    print(f"  RMSE/Pol: ALL={ev_q['all_r']:.3f} MID={ev_q['mid_r']:.3f} LA={ev_q['la_r']:.3f} | Win23={ev_q['win23']:.2f}% BCE23={ev_q['bce23']:.4f} CE23={ev_q['ce23']:.3f} T1_23={ev_q['t1_23']:.2f}% | AllWin={ev_q['win']:.2f}% T1={ev_q['t1']:.2f}%", flush=True)
    print(f"  SoftQ500: T1R={ev_q['t1r']:.3f}d Exp={ev_q['exp']:.3f}d Opt={ev_q['opt']:.1f}% KL1.3={ev_q['kl13']:.3f} | FP32->Q1.15 dMAE23={ev_q['mae23']-ev_f['mae23']:+.4f}d dExp={ev_q['exp']-ev_f['exp']:+.4f}d", flush=True)
    print(f"  2-Bucket 5-Fam OLS (n={n_ols:,}): ALL={r5_all:.4f} (18..21:{r5_18:.3f}, 22..26:{r5_22:.3f})", flush=True)
    print(f"  2-Bucket 3-Fam OLS (n={n_ols:,}): ALL={r3_all:.4f} (18..21:{r3_18:.3f}, 22..26:{r3_22:.3f})", flush=True)
    print("[OLS5_LO] " + ",".join(f"{x:.5f}" for x in w24_5[:12]), flush=True)
    print("[OLS5_HI] " + ",".join(f"{x:.5f}" for x in w24_5[12:]), flush=True)
    print("[OLS3_LO] " + ",".join(f"{x:.5f}" for x in w20_3[:10]), flush=True)
    print("[OLS3_HI] " + ",".join(f"{x:.5f}" for x in w20_3[10:]), flush=True)


if __name__ == "__main__":
    main()
