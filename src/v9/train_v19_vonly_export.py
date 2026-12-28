#!/usr/bin/env python3
"""
Aoi-64 V19-5Fam-VOnly ("OX19") Trainer & Exact Q1.15 Binary Exporter.

Triple-ROI Value+Win-Only CU-LDS Neural Engine for V19 GPU-Leaf Batched PVS + Calibrated MPC:
  - STRICT <= 65,331 B (exact 65,184 B = 63.656 KB, 16B aligned, 64/80 scales, 0 VGPR spills!)
  - ZERO Runtime Policy Head (reclaims 6.0 KB LDS + 100% Policy WMMA FLOPs + 32x smaller D2H!)
    * Auxiliary FP32 Policy + Soft-Q head kept during training ONLY for trunk regularization (0 B runtime!)
  - 5-Family 22-Instance Pattern Table (17.52 KB = 8,760 i16, 22 <= 32 single-wave RDNA4 pass!):
      C24(8), Edge(4), Row2(4) [IDENTICAL offsets/scales to V7-G2/V17!] + Diag8(2) + Diag7(4)
  - 4 UNTIED C=32 Diag-Axial Blocks: PW_HS = {64, 64, 48, 48} (224 total PW -> ~5M leaves/s @ B=512!)
      * 4-Axis Pure-DPP Diagonal Axial Mixing (row + col + diag1 + diag2 + global)
      * Phase-Conditioned Mid-Trunk D4-Orbit PE (mid_pos_b[2, 10, 32]) fused after Tick 1
      * Rank-4 Bounded SE-FiLM (se_r=4, 0.5*tanh) on Ticks 1, 2, 3
  - 6-Phase-Bucket Full-Wave32 Value+Win Head (VAL_H=32, VAL_IN=129, buckets={52,43,35,29,23,14}, 64*tanh!)
  - Trains jointly on v9_train.v6train + fresh 0-overlap Egaroucid l=16/l=14 midgame corpus (40% off-policy siblings!)
  - Selects best QAT checkpoint STRICTLY on emp >= 23 (ZERO weight on useless emp <= 18!)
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
from train_h13 import apply_d4
from train_v3 import build_d4_orbit_map, build_edge_mask, build_extra_global_masks, phase_buckets_4
from train_v4 import prep_gpu_v4
from train_v5_osr5 import PAT_SQS_26
from screen_v7g_vs_v7b import (
    load_v6train, q115_ste_soft, _as_qat_tensor,
    REC_IS_D10, REC_IS_D9, REC_IS_DEEP, REC_EG_OK,
)
from train_v17_export import build_d43_diag_adj_matrices, V17AxialDiagBlock

MAGIC_AOI64_V19 = 0x3931584F  # "OX19"
VER_AOI64_V19   = 19

PAT8_SQS_18 = (
    PAT_SQS_26[0:8]    # 0..7:   C24
    + PAT_SQS_26[8:12] # 8..11:  Edge
    + PAT_SQS_26[14:18]# 12..15: Row2
    + PAT_SQS_26[12:14]# 16..17: Diag8
)
PAT7_SQS_4 = [row[:7] for row in PAT_SQS_26[18:22]]  # 18..21: Diag7 (L=7)


def phase_buckets_6_torch(empties: torch.Tensor) -> torch.Tensor:
    """Exact match to phase_buckets_6_v19 in model_spec_v19.hpp: centers {52, 43, 35, 29, 23, 14}."""
    e = empties.float()
    K = (52.0, 43.0, 35.0, 29.0, 23.0, 14.0)
    b0 = torch.where(e >= K[0], torch.ones_like(e),
         torch.where(e >= K[1], (e - K[1]) / (K[0] - K[1]), torch.zeros_like(e)))
    b1 = torch.where((e < K[0]) & (e >= K[1]), (K[0] - e) / (K[0] - K[1]),
         torch.where((e < K[1]) & (e >= K[2]), (e - K[2]) / (K[1] - K[2]), torch.zeros_like(e)))
    b2 = torch.where((e < K[1]) & (e >= K[2]), (K[1] - e) / (K[1] - K[2]),
         torch.where((e < K[2]) & (e >= K[3]), (e - K[3]) / (K[2] - K[3]), torch.zeros_like(e)))
    b3 = torch.where((e < K[2]) & (e >= K[3]), (K[2] - e) / (K[2] - K[3]),
         torch.where((e < K[3]) & (e >= K[4]), (e - K[4]) / (K[3] - K[4]), torch.zeros_like(e)))
    b4 = torch.where((e < K[3]) & (e >= K[4]), (K[3] - e) / (K[3] - K[4]),
         torch.where((e < K[4]) & (e > K[5]),  (e - K[5]) / (K[4] - K[5]), torch.zeros_like(e)))
    b5 = torch.where(e <= K[5], torch.ones_like(e),
         torch.where(e < K[4],  (K[4] - e) / (K[4] - K[5]), torch.zeros_like(e)))
    return torch.stack([b0, b1, b2, b3, b4, b5], dim=1)


class Aoi64V19VOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.C = 32
        self.PW_HS = (64, 64, 48, 48)
        self.N_UNIQ = 4
        self.N_TICKS = 4
        self.N_PB = 6
        self.VAL_H = 32
        self.PAT_FAMS = 5
        self.VAL_IN = 3 * self.C + 33  # 129
        self.ORBITS = 10
        self.G_CTX = 6
        self.SE_R = 4
        self.N_SE = 3  # Ticks 1, 2, 3
        self.HDR_I16 = 104

        # 5-Family Pattern Tables (8,760 i16 = 17.52 KB)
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

        # 4 Untied C=32 Diag-Axial Blocks: [64, 64, 48, 48]
        self.blocks = nn.ModuleList([V17AxialDiagBlock(self.C, pw, la_dk=0) for pw in self.PW_HS])

        # 3 Rank-4 Bounded SE-FiLM Modules (Ticks 1, 2, 3)
        self.se_w1 = nn.ParameterList([
            nn.Parameter(torch.randn(self.SE_R, self.C + 8) * math.sqrt(2.0 / (self.C + 8)))
            for _ in range(self.N_SE)
        ])
        self.se_w2 = nn.ParameterList([
            nn.Parameter(torch.zeros(self.C, self.SE_R))
            for _ in range(self.N_SE)
        ])
        self.final_rms_g = nn.Parameter(torch.ones(self.C))

        # 6-Phase-Bucket Full-Wave32 Value + Win Head (ZERO runtime policy!)
        self.val_skip = nn.Parameter(torch.zeros(self.N_PB, self.PAT_FAMS))
        self.val_w1   = nn.Parameter(torch.randn(self.VAL_H, self.VAL_IN) * math.sqrt(2.0 / self.VAL_IN))
        self.val_b1   = nn.Parameter(torch.zeros(self.VAL_H))
        self.val_w2   = nn.Parameter(torch.randn(self.N_PB, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.val_b2   = nn.Parameter(torch.zeros(self.N_PB))
        self.win_w2   = nn.Parameter(torch.randn(self.N_PB, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.win_b2   = nn.Parameter(torch.zeros(self.N_PB))

        # Train-Time ONLY Auxiliary FP32 Policy Head (0 B exported! Regularizes C=32 trunk via SoftQ/KD!)
        self.aux_pol_w1 = nn.Parameter(torch.randn(24, self.C) * math.sqrt(2.0 / self.C))
        self.aux_pol_b1 = nn.Parameter(torch.zeros(self.ORBITS, 24))
        self.aux_pol_w2 = nn.Parameter(torch.randn(4, 24) * math.sqrt(1.0 / 24))
        self.aux_pol_b2 = nn.Parameter(torch.zeros(4))

        # Train-Time ONLY Auxiliary 2-Bucket 5-Family Endgame OLS Head (not exported in Q1.15)
        self.aux_eg_lo = nn.Parameter(torch.zeros(12))
        self.aux_eg_hi = nn.Parameter(torch.zeros(12))

        # Exact canonical LUTs (L=8 nosym, L=8 pal, L=7 pal)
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
            self.val_skip, self.val_w1, self.val_b1,
            self.val_w2, self.val_b2, self.win_w2, self.win_b2,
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
        ], dim=1)  # [B, 5]
        return p_sums, q24_sum, q24_max

    def forward(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat=False, need_aux=True):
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

        aux32 = torch.cat([glob24, p_sums, c24s_max, c24s_min, ph2.unsqueeze(1)], dim=1)  # [B, 32]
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
        for t_idx in range(self.N_TICKS):
            se1 = self.se_w1[t_idx - 1] if t_idx >= 1 else None
            se2 = self.se_w2[t_idx - 1] if t_idx >= 1 else None
            x = self.blocks[t_idx](
                x, ph, ph2, self.M4_flat, g_ctx,
                self.tick_rms_g[t_idx], self.tick_g[t_idx], self.tick_b[t_idx],
                se1, se2, qt
            )
            if t_idx == 1:
                x = x + mpb[0][self.orbit_map64].unsqueeze(0) + ph.view(B, 1, 1) * mpb[1][self.orbit_map64].unsqueeze(0)

        # Final RMSNorm
        inv_f = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        xf = x * inv_f * q115_ste_soft(self.final_rms_g, qt).view(1, 1, C)

        pb6 = phase_buckets_6_torch(empties)  # [B, 6]
        xm  = xf.mean(dim=1)
        xem = (xf * self.edge_mask64).sum(dim=1) * (1.0 / 28.0)
        xmx = xf.amax(dim=1)

        gl33 = torch.cat([glob24, p_sums, c24s_max, c24s_min, c24m_max, c24m_min], dim=1)  # [B, 33]
        vin = torch.cat([xm, xem, xmx, gl33], dim=1)  # [B, 129]
        vh = F.hardswish(F.linear(vin, q115_ste_soft(self.val_w1, qt), q115_ste_soft(self.val_b1, qt)))
        vb = F.linear(vh, q115_ste_soft(self.val_w2, qt), q115_ste_soft(self.val_b2, qt))
        vsk = F.linear(p_sums, q115_ste_soft(self.val_skip, qt))
        wb = F.linear(vh, q115_ste_soft(self.win_w2, qt), q115_ste_soft(self.win_b2, qt))
        val_out = 64.0 * torch.tanh(((vb + vsk) * pb6).sum(dim=1))
        win_out = (wb * pb6).sum(dim=1)

        if not need_aux:
            return val_out, win_out

        # Train-time Auxiliary FP32 Policy Head (0 B exported!)
        pb4 = phase_buckets_4(empties)
        phid = F.hardswish(F.linear(xf, self.aux_pol_w1) + self.aux_pol_b1[self.orbit_map64].unsqueeze(0))
        pw2_eff = torch.matmul(pb4, self.aux_pol_w2)
        pb2_eff = (pb4 * self.aux_pol_b2.unsqueeze(0)).sum(dim=1, keepdim=True)
        pol_logits = (phid * pw2_eff.unsqueeze(1)).sum(dim=-1) + pb2_eff

        # Train-time Auxiliary 2-Bucket 5-Fam Endgame OLS Head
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


def export_v19_q115_bin(model: Aoi64V19VOnly, out_path: str):
    tensors = model.export_tensor_list()
    n_scales = len(tensors)
    assert n_scales == 64 and n_scales <= 80, f"Scale count mismatch: {n_scales}"

    hdr = np.zeros(model.HDR_I16, dtype=np.int16)
    hdr[0] = np.int16(np.uint16(MAGIC_AOI64_V19 & 0xFFFF))
    hdr[1] = np.int16(np.uint16((MAGIC_AOI64_V19 >> 16) & 0xFFFF))
    hdr[2] = np.int16(VER_AOI64_V19)
    hdr[3] = np.int16(n_scales)

    chunks = [hdr]
    for sc_idx, t in enumerate(tensors):
        q, sc_bits = quantize_tensor_q115(t)
        hdr[16 + sc_idx] = np.int16(np.uint16(sc_bits))
        chunks.append(q)

    raw_i16 = sum(c.size for c in chunks)
    tot_i16 = ((raw_i16 + 7) // 8) * 8
    tot_bytes = tot_i16 * 2
    assert tot_bytes == 65184 and tot_bytes <= 65331 and (tot_bytes % 16 == 0), f"Bad size: {tot_bytes}"
    if tot_i16 > raw_i16:
        chunks.append(np.zeros(tot_i16 - raw_i16, dtype=np.int16))

    full = np.concatenate(chunks, axis=0)
    assert full.dtype == np.int16 and full.size * 2 == tot_bytes
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    full.tofile(out_path)
    return tot_bytes


@torch.no_grad()
def evaluate_v19(model: Aoi64V19VOnly, va18, qat=True, bs=2048):
    model.eval()
    N = va18["N"]
    pv, pw = [], []
    for s in range(0, N, bs):
        v, w = model(va18["planes"][s:s + bs].float(), va18["glob"][s:s + bs], va18["empties"][s:s + bs], qat=qat, need_aux=False)
        pv.append(v); pw.append(w)
    pv = torch.cat(pv); pw = torch.cat(pw)
    em = va18["empties"]; y = va18["value"]
    nz = y != 0
    out = {}
    for lo, hi, key in [(47, 60, "op"), (39, 46, "em"), (33, 38, "cm"), (28, 32, "lm"), (23, 27, "pe"), (19, 22, "s22"), (1, 18, "en")]:
        mk = (em >= lo) & (em <= hi)
        out[f"mae_{key}"]  = float((pv[mk] - y[mk]).abs().mean())
        out[f"rmse_{key}"] = float(((pv[mk] - y[mk]) ** 2).mean().sqrt())
        mknz = mk & nz
        out[f"sv_{key}"]   = float(((pv[mknz] > 0) == (y[mknz] > 0)).float().mean()) * 100.0
    m23 = em >= 23.0
    m23nz = m23 & nz
    yw23 = (y[m23nz] > 0).float()
    out["bce23"]  = float(F.binary_cross_entropy_with_logits(pw[m23nz], yw23))
    out["win23"]  = float(((pw[m23nz] > 0) == (y[m23nz] > 0)).float().mean()) * 100.0
    out["mae23"]  = float((pv[m23] - y[m23]).abs().mean())
    out["mid_r"]  = float(((pv[(em >= 23) & (em <= 46)] - y[(em >= 23) & (em <= 46)]) ** 2).mean().sqrt())
    out["la_r"]   = float(((pv[(em >= 15) & (em <= 32)] - y[(em >= 15) & (em <= 32)]) ** 2).mean().sqrt())
    out["all_r"]  = float(((pv - y) ** 2).mean().sqrt())
    # STRICT emp >= 23 selection score (ZERO weight on emp <= 18!)
    out["comp_v19"] = (
        0.15 * out["mae_op"]
        + 0.22 * out["mae_em"]
        + 0.23 * out["mae_cm"]
        + 0.20 * out["mae_lm"]
        + 0.20 * out["mae_pe"]
        + 1.80 * out["bce23"]
    )
    return out


@torch.no_grad()
def fit_ols_v19(model: Aoi64V19VOnly, recs, va18, raw_v18, device, masks):
    model.eval()
    em = recs["empties"]
    m = (em >= 10) & (em <= 26)
    sub = recs[m]
    raw_sub = {
        "P": torch.from_numpy(sub["P"].view(np.int64).copy()),
        "O": torch.from_numpy(sub["O"].view(np.int64).copy()),
        "move": torch.from_numpy(sub["move"].astype(np.int64)),
        "value": torch.from_numpy(sub["value"].astype(np.float32)),
        "empties": torch.from_numpy(sub["empties"].astype(np.float32)),
    }
    ds = prep_gpu_v4(raw_sub, device, masks)
    N = ds["N"]
    ps_list = []
    qt = torch.tensor(1.0, device=device)
    for s in range(0, N, 8192):
        ps, _, _ = model.compute_pat_sums(ds["planes"][s:s + 8192].float(), qt)
        ps_list.append(ps.cpu().numpy())
    ps_tr = np.concatenate(ps_list, axis=0)  # [N, 5]

    pl_tr = ds["planes"].cpu().numpy()
    def make_g7(pl_np, em_np):
        dd  = (pl_np[:, 0] - pl_np[:, 1]).sum(axis=(1, 2))
        md  = (pl_np[:, 3] - pl_np[:, 4]).sum(axis=(1, 2))
        st  = pl_np[:, 7].sum(axis=(1, 2))
        frd = (pl_np[:, 5] - pl_np[:, 6]).sum(axis=(1, 2))
        cor = (pl_np[:, 0] - pl_np[:, 1])[:, [0, 0, 7, 7], [0, 7, 0, 7]].sum(axis=1)
        par = np.where((em_np.astype(np.int64) & 1) == 1, 1.0, -1.0)
        return np.stack([dd, md, st, frd, cor, par, np.ones_like(dd)], axis=1).astype(np.float64)

    em_tr = ds["empties"].cpu().numpy()
    y_tr  = ds["value"].cpu().numpy().astype(np.float64)
    t_tr  = np.clip((em_tr - 10.0) / 16.0, 0.0, 1.0)
    g7_tr = make_g7(pl_tr, em_tr)

    # Validation features
    ps_va_l = []
    for s in range(0, va18["N"], 4096):
        ps, _, _ = model.compute_pat_sums(va18["planes"][s:s + 4096].float(), qt)
        ps_va_l.append(ps.cpu().numpy())
    ps_va = np.concatenate(ps_va_l, axis=0)
    em_va = va18["empties"].cpu().numpy()
    y_va  = va18["value"].cpu().numpy().astype(np.float64)
    t_va  = np.clip((em_va - 10.0) / 16.0, 0.0, 1.0)
    g7_va = make_g7(va18["planes"].cpu().numpy(), em_va)

    def solve_ols(ps_a, ps_b):
        Xtr = np.concatenate([ps_a.astype(np.float64), g7_tr], axis=1)
        Xva = np.concatenate([ps_b.astype(np.float64), g7_va], axis=1)
        Ftr = np.concatenate([(1.0 - t_tr[:, None]) * Xtr, t_tr[:, None] * Xtr], axis=1)
        Fva = np.concatenate([(1.0 - t_va[:, None]) * Xva, t_va[:, None] * Xva], axis=1)
        d = Ftr.shape[1]
        w = np.linalg.solve(Ftr.T @ Ftr + 1e-2 * np.eye(d), Ftr.T @ y_tr)
        pred = Fva @ w
        m_all = (em_va >= 10) & (em_va <= 26)
        m_18  = (em_va >= 18) & (em_va <= 21)
        m_22  = (em_va >= 22) & (em_va <= 26)
        r_all = float(np.sqrt(np.mean((pred[m_all] - y_va[m_all]) ** 2)))
        r_18  = float(np.sqrt(np.mean((pred[m_18]  - y_va[m_18])  ** 2)))
        r_22  = float(np.sqrt(np.mean((pred[m_22]  - y_va[m_22])  ** 2)))
        return w, r_all, r_18, r_22

    w24_5, r5_all, r5_18, r5_22 = solve_ols(ps_tr, ps_va)
    w20_3, r3_all, r3_18, r3_22 = solve_ols(ps_tr[:, :3], ps_va[:, :3])
    return (w24_5, r5_all, r5_18, r5_22), (w20_3, r3_all, r3_18, r3_22), N


def run_cpu_unit_tests(out_test_bin: str = ""):
    print("=== [Aoi-64 V19-5Fam-VOnly ('OX19') CPU Unit Tests: Bytes, Scales, 8-Way D4, Export] ===", flush=True)
    dev = torch.device("cpu")
    masks = build_extra_global_masks(dev)
    raw_v18 = load_corpus("data/val_d18.bin")
    sub = {k: v[:16] for k, v in raw_v18.items()}
    ds = prep_gpu_v4(sub, dev, masks)
    pl0, gl0, em0 = ds["planes"].float(), ds["glob"], ds["empties"]

    torch.manual_seed(777)
    m = Aoi64V19VOnly().to(dev).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().max() == 0:
                p.normal_(0.0, 0.05)

    nbytes, n_scales, raw_i16 = m.q115_byte_size()
    assert nbytes == 65184 and nbytes <= 65331 and (nbytes % 16 == 0), f"Bad bytes: {nbytes}"
    assert n_scales == 64 and n_scales <= 80, f"Bad scales: {n_scales}"

    with torch.no_grad():
        v0, w0 = m(pl0, gl0, em0, qat=True, need_aux=False)
        max_dv = max_dw = 0.0
        for sy in range(8):
            vs, ws = m(apply_d4(pl0, sy), gl0, em0, qat=True, need_aux=False)
            max_dv = max(max_dv, float((vs - v0).abs().max()))
            max_dw = max(max_dw, float((ws - w0).abs().max()))
        assert max_dv < 1e-4 and max_dw < 1e-4, f"D4 FAIL: {max_dv} {max_dw}"

    if out_test_bin:
        sz = export_v19_q115_bin(m, out_test_bin)
        print(f"  [Export Test] Wrote {out_test_bin} ({sz:,} B)", flush=True)

    print(f"  [PASS V19_5FAM_VONLY] bytes={nbytes:,} B ({nbytes/1024:.3f} KB <= 63.800 KB, 16B aligned) | "
          f"scales={n_scales}/80 | D4(v={max_dv:.1e}, w={max_dw:.1e})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=str, default="results/v9_p2/v9_train.v6train")
    ap.add_argument("--extra-corpus", type=str, default="", help="Optional 0-overlap Egaroucid l=14/l=12 midgame+offpol V5 .bin corpus")
    ap.add_argument("--offpol-bin", type=str, default="", help="Optional 0-overlap v9_offpol_children.bin for reg>=6 tactical blunder refutations")
    ap.add_argument("--out-bin", type=str, default="")
    ap.add_argument("--out-pt", type=str, default="")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--qat-start", type=int, default=62)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--bs-extra", type=int, default=1024)
    ap.add_argument("--bs-blunder", type=int, default=1024)
    ap.add_argument("--w-extra", type=float, default=0.80, help="Weight on fresh l=14/l=12 midgame+offpol batch")
    ap.add_argument("--w-blunder", type=float, default=0.22, help="Weight on reg>=6 tactical-blunder OOD refutation batch")
    ap.add_argument("--aux-pol-w", type=float, default=0.25, help="Train-time auxiliary FP32 policy regularization weight")
    ap.add_argument("--lr", type=float, default=9.5e-3)
    ap.add_argument("--pat-wd", type=float, default=5.0e-3)
    ap.add_argument("--oth-wd", type=float, default=2.0e-4)
    ap.add_argument("--end-downw", type=float, default=0.35)
    ap.add_argument("--mid-upw", type=float, default=1.45)
    ap.add_argument("--eg-weight", type=float, default=0.06)
    ap.add_argument("--ema-decay", type=float, default=0.9965)
    ap.add_argument("--swa-last", type=int, default=6)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--unit-test-only", action="store_true")
    args = ap.parse_args()

    if args.unit_test_only:
        run_cpu_unit_tests(out_test_bin=args.out_bin)
        return

    assert args.out_bin, "--out-bin is required"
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

    # Phase weighting: focus cleanly on emp=23..56 (GPU-PVS zone!) while keeping emp<=18 gentle for OLS & shared features
    em_all = tr["empties"]
    m_e1 = em_all <= 14.0
    m_e2 = (em_all > 14.0) & (em_all <= 18.0)
    tr["w_val"] = torch.where(m_e1, tr["w_val"] * args.end_downw, tr["w_val"])
    tr["w_val"] = torch.where(m_e2, tr["w_val"] * (0.5 * (1.0 + args.end_downw)), tr["w_val"])
    m_mid = em_all >= 23.0
    tr["w_val"] = torch.where(m_mid, tr["w_val"] * args.mid_upw, tr["w_val"])

    ex = None
    if args.extra_corpus and os.path.isfile(args.extra_corpus):
        raw_ex_np = np.fromfile(args.extra_corpus, dtype=np.dtype([
            ("P", "<u8"), ("O", "<u8"), ("move", "i1"), ("val", "i1"),
            ("empties", "u1"), ("game_res", "i1"), ("num_legal", "u1"), ("flags", "u1"), ("gid", "<u2"),
        ]))
        Ne = len(raw_ex_np)
        is_off = (raw_ex_np["flags"] & 8) != 0
        # Blend exact l=16/l=14 minimax eval with exact game outcome (low-variance minimax target!)
        v_eval = raw_ex_np["val"].astype(np.float32)
        v_res  = raw_ex_np["game_res"].astype(np.float32)
        y_ex = np.where(is_off, 0.85 * v_eval + 0.15 * v_res, 0.70 * v_eval + 0.30 * v_res).astype(np.float32)
        raw_ex = {
            "P": torch.from_numpy(raw_ex_np["P"].view(np.int64).copy()),
            "O": torch.from_numpy(raw_ex_np["O"].view(np.int64).copy()),
            "move": torch.from_numpy(raw_ex_np["move"].astype(np.int64)),
            "value": torch.from_numpy(y_ex),
            "empties": torch.from_numpy(raw_ex_np["empties"].astype(np.float32)),
        }
        ex = prep_gpu_v4(raw_ex, device, masks)
        ex["is_off"] = torch.from_numpy(is_off).to(device)
        ex["idx_on"] = torch.nonzero(~ex["is_off"], as_tuple=False).squeeze(1)
        ex["idx_off"] = torch.nonzero(ex["is_off"], as_tuple=False).squeeze(1)
        print(f"[V19 Extra Corpus] Loaded {Ne:,} 0-overlap l=14/l=12 recs (onpol={len(ex['idx_on']):,}, offpol={len(ex['idx_off']):,})", flush=True)

    bl = None
    if args.offpol_bin and args.bs_blunder > 0 and args.w_blunder > 0.0 and os.path.isfile(args.offpol_bin):
        # 8-byte uint64 count header + 20-byte OffpolChildRec (<QQbBBb) — audited 0 D4 eval overlap (#21)!
        with open(args.offpol_bin, "rb") as f:
            n_hdr = struct.unpack("<Q", f.read(8))[0]
            raw_bl = np.fromfile(f, dtype=np.dtype([
                ("P", "<u8"), ("O", "<u8"), ("val", "i1"), ("empties", "u1"), ("regret", "u1"), ("pad", "i1")
            ]), count=n_hdr)
        # Strictly filter to emp=21..50 tactical blunders (reg>=6) so d10 noise NEVER blurs near-optimal on-policy!
        m_bl = (raw_bl["empties"] >= 21) & (raw_bl["empties"] <= 50) & (raw_bl["regret"] >= 6)
        sub_bl = raw_bl[m_bl]
        raw_bl_t = {
            "P": torch.from_numpy(sub_bl["P"].view(np.int64).copy()),
            "O": torch.from_numpy(sub_bl["O"].view(np.int64).copy()),
            "move": torch.zeros(len(sub_bl), dtype=torch.int64),
            "value": torch.from_numpy(sub_bl["val"].astype(np.float32)),
            "empties": torch.from_numpy(sub_bl["empties"].astype(np.float32)),
        }
        bl = prep_gpu_v4(raw_bl_t, device, masks)
        print(f"[V19 Blunder OOD] Loaded {bl['N']:,} 0-overlap reg>=6 emp=21..50 tactical blunder refutations", flush=True)

    raw_v18 = load_corpus("data/val_d18.bin")
    va18 = prep_gpu_v4(raw_v18, device, masks)
    print(f"[V19-5Fam-VOnly Train] Loaded {N_all:,} v9_train recs in {time.time()-t0:.1f}s", flush=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = Aoi64V19VOnly().to(device)
    nb, nsc, _ = model.q115_byte_size()
    assert nb == 65184 and nb <= 65331 and nsc == 64

    model.eval()
    with torch.no_grad():
        pl0 = va18["planes"][:16].float(); gl0 = va18["glob"][:16]; em0 = va18["empties"][:16]
        v0, w0 = model(pl0, gl0, em0, qat=True, need_aux=False)
        dv = dw = 0.0
        for sy in range(1, 8):
            vs, ws = model(apply_d4(pl0, sy), gl0, em0, qat=True, need_aux=False)
            dv = max(dv, float((v0 - vs).abs().max()))
            dw = max(dw, float((w0 - ws).abs().max()))
        assert dv < 1e-3 and dw < 1e-3, f"D4 FAIL dv={dv} dw={dw}"
    print(f"=== [Aoi-64 V19-5Fam-VOnly ('OX19')] bytes={nb:,} B ({nb/1024:.3f} KB <= 63.80 KB, {nsc}/80 scales) | "
          f"D4 dv={dv:.1e} dw={dw:.1e} | ep={args.epochs} (QAT>={args.qat_start}) extra={ex['N'] if ex else 0:,} ===", flush=True)

    ema_model = copy.deepcopy(model)
    train_fn = torch.compile(model)
    qat_zero = torch.tensor(0.0, device=device, dtype=torch.float32)
    qat_one  = torch.tensor(1.0, device=device, dtype=torch.float32)

    pat_params = [p for n, p in model.named_parameters() if n.startswith("pat_")]
    oth_params = [p for n, p in model.named_parameters() if not n.startswith("pat_")]
    opt = torch.optim.AdamW([
        {"params": oth_params, "lr": args.lr, "weight_decay": args.oth_wd},
        {"params": pat_params, "lr": args.lr * 1.25, "weight_decay": args.pat_wd},
    ], betas=(0.9, 0.98))

    spe = max(1, N_all // args.bs)
    n_drop = spe * args.bs
    total_steps = args.epochs * spe
    min_lr = 8.0e-5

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

    for ep in range(1, args.epochs + 1):
        model.train()
        uq = qat_one if (ep >= args.qat_start) else qat_zero
        perm = torch.randperm(N_all, device=device)[:n_drop]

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
            pl_parts = [pl]; gl_parts = [gl]; em_parts = [em]
            Be = 0; Bb = 0
            if ex is not None:
                n_eoff = args.bs_extra // 2 if len(ex["idx_off"]) > 0 else 0
                n_eon  = args.bs_extra - n_eoff
                e_idx = torch.cat([
                    ex["idx_on"][torch.randint(0, len(ex["idx_on"]), (n_eon,), device=device)],
                    ex["idx_off"][torch.randint(0, len(ex["idx_off"]), (n_eoff,), device=device)],
                ], dim=0) if n_eoff > 0 else ex["idx_on"][torch.randint(0, len(ex["idx_on"]), (n_eon,), device=device)]
                epl = ex["planes"][e_idx].float(); egl = ex["glob"][e_idx]; eem = ex["empties"][e_idx]
                eyv = ex["value"][e_idx]; emv = ex["move"][e_idx]; eoff = ex["is_off"][e_idx]
                esym = torch.randint(0, 8, (epl.shape[0],), device=device)
                er, ec = emv // 8, emv % 8
                emt, emvf, emh = (esym & 4) != 0, (esym & 2) != 0, (esym & 1) != 0
                epl = torch.where(emt[:, None, None, None], epl.transpose(2, 3), epl)
                er, ec = torch.where(emt, ec, er), torch.where(emt, er, ec)
                epl = torch.where(emvf[:, None, None, None], epl.flip(2), epl)
                er = torch.where(emvf, 7 - er, er)
                epl = torch.where(emh[:, None, None, None], epl.flip(3), epl)
                ec = torch.where(emh, 7 - ec, ec)
                emv_aug = er * 8 + ec
                pl_parts.append(epl); gl_parts.append(egl); em_parts.append(eem)
                Be = epl.shape[0]
            if bl is not None:
                b_idx = torch.randint(0, bl["N"], (args.bs_blunder,), device=device)
                bpl = bl["planes"][b_idx].float(); bgl = bl["glob"][b_idx]; bem = bl["empties"][b_idx]
                byv = bl["value"][b_idx]
                bsym = torch.randint(0, 8, (bpl.shape[0],), device=device)
                bmt, bmvf, bmh = (bsym & 4) != 0, (bsym & 2) != 0, (bsym & 1) != 0
                bpl = torch.where(bmt[:, None, None, None], bpl.transpose(2, 3), bpl)
                bpl = torch.where(bmvf[:, None, None, None], bpl.flip(2), bpl)
                bpl = torch.where(bmh[:, None, None, None], bpl.flip(3), bpl)
                pl_parts.append(bpl); gl_parts.append(bgl); em_parts.append(bem)
                Bb = bpl.shape[0]

            pl_cat = torch.cat(pl_parts, dim=0) if len(pl_parts) > 1 else pl
            gl_cat = torch.cat(gl_parts, dim=0) if len(gl_parts) > 1 else gl
            em_cat = torch.cat(em_parts, dim=0) if len(em_parts) > 1 else em
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pv_all, wl_all, pol_all, peg_all = train_fn(pl_cat, gl_cat, em_cat, qat=uq, need_aux=True)
            pred_v, win_l, pol_l, pred_eg = pv_all[:Bp].float(), wl_all[:Bp].float(), pol_all[:Bp].float(), peg_all[:Bp].float()
            if Be > 0:
                epv, ewl, epol = pv_all[Bp:Bp + Be].float(), wl_all[Bp:Bp + Be].float(), pol_all[Bp:Bp + Be].float()
            if Bb > 0:
                bpv, bwl = pv_all[Bp + Be:].float(), wl_all[Bp + Be:].float()

            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * w_val).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * w_val).mean()
            loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * w_val * tr["t_val_w"][idx]).mean()
            loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * w_val * 0.22).mean()
            eg_m = ((em >= 10.0) & (em <= 26.0) & eg_ok).float()
            loss_eg = (F.smooth_l1_loss(pred_eg, yv, beta=2.0, reduction="none") * w_val * eg_m).sum() / (eg_m.sum() + 1e-6)

            # Auxiliary FP32 Policy + Soft-Q regularization (0 runtime bytes!)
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
            ce_raw = F.cross_entropy(ml, mv_aug, reduction="none")
            pol_per_b = is_d10.float() * (0.60 * kl_sq18 + 0.90 * kl_kd) + (~is_d10).float() * (1.00 * kl_kd) + is_deep.float() * (0.30 * ce_raw)
            loss_aux_pol = (pol_per_b * w_pol).mean()

            loss = loss_v + loss_kd_v + 1.25 * loss_w + loss_kd_w + args.aux_pol_w * loss_aux_pol + args.eg_weight * loss_eg

            if Be > 0:
                ey_win = torch.where(eyv > 0, torch.ones_like(eyv), torch.where(eyv < 0, torch.zeros_like(eyv), torch.full_like(eyv, 0.5)))
                ew_sample = torch.where(eoff, torch.full_like(eyv, 1.00), torch.full_like(eyv, 1.15))
                eloss_v = (F.smooth_l1_loss(epv, eyv, beta=1.5, reduction="none") * ew_sample).mean()
                eloss_w = (F.binary_cross_entropy_with_logits(ewl, ey_win, reduction="none") * ew_sample).mean()
                eleg_m = epl[:, 3].reshape(-1, 64) > 0.5
                eml = epol.masked_fill(~eleg_m, -1e9)
                eloss_p = F.cross_entropy(eml, emv_aug)
                loss = loss + args.w_extra * (eloss_v + 1.25 * eloss_w + 0.15 * args.aux_pol_w * eloss_p)
            if Bb > 0:
                by_win = torch.where(byv > 0, torch.ones_like(byv), torch.where(byv < 0, torch.zeros_like(byv), torch.full_like(byv, 0.5)))
                bloss_v = F.smooth_l1_loss(bpv, byv, beta=2.0)
                bloss_w = F.binary_cross_entropy_with_logits(bwl, by_win)
                loss = loss + args.w_blunder * (bloss_v + 1.25 * bloss_w)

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

        if ep in (1, 15, 30, 48, args.qat_start) or (ep >= args.qat_start + 2 and (ep % 3 == 0 or ep == args.epochs)):
            ev = evaluate_v19(ema_model, va18, qat=True)
            mark = ""
            if ep >= args.qat_start + 2 and ev["comp_v19"] < best_sel:
                best_sel = ev["comp_v19"]; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(f"  [V19] ep={ep:2d} ({(time.time()-t_loop)/60:.2f}m) | MAE>=23={ev['mae23']:.3f} "
                  f"[47+:{ev['mae_op']:.3f} 39-46:{ev['mae_em']:.3f} 33-38:{ev['mae_cm']:.3f} 28-32:{ev['mae_lm']:.3f} 23-27:{ev['mae_pe']:.3f}] | "
                  f"MID_R={ev['mid_r']:.3f} LA_R={ev['la_r']:.3f} | Win23={ev['win23']:.2f}% BCE23={ev['bce23']:.4f} | c19={ev['comp_v19']:.4f}{mark}", flush=True)

    train_min = (time.time() - t_loop) / 60.0
    if best_state is not None:
        ema_model.load_state_dict(best_state)
    if swa_sum is not None and swa_cnt >= 2:
        swa_state = {k: (v / float(swa_cnt)).to(ema_model.state_dict()[k].dtype) for k, v in swa_sum.items()}
        ema_model.load_state_dict(swa_state)
        ev_swa = evaluate_v19(ema_model, va18, qat=True)
        print(f"  [V19 Tail-SWA ({swa_cnt} snaps)] MAE>=23={ev_swa['mae23']:.3f} MID_R={ev_swa['mid_r']:.3f} LA_R={ev_swa['la_r']:.3f} Win23={ev_swa['win23']:.2f}% c19={ev_swa['comp_v19']:.4f} (vs best={best_sel:.4f})", flush=True)
        if ev_swa["comp_v19"] >= best_sel and best_state is not None:
            ema_model.load_state_dict(best_state)

    ev_q = evaluate_v19(ema_model, va18, qat=True)
    ev_f = evaluate_v19(ema_model, va18, qat=False)
    sz = export_v19_q115_bin(ema_model, args.out_bin)
    (w24_5, r5_all, r5_18, r5_22), (w20_3, r3_all, r3_18, r3_22), n_ols = fit_ols_v19(ema_model, recs, va18, raw_v18, device, masks)
    if args.out_pt:
        torch.save({"model": ema_model.state_dict(), "ev_q": ev_q, "ols5": w24_5, "ols3": w20_3, "best_ep": best_ep}, args.out_pt)

    print(f"\n=== [V19-5Fam-VOnly COMPLETE ({sz:,} B = {sz/1024:.3f} KB, {train_min:.2f}m, best_ep={best_ep})] ===", flush=True)
    print(f"  Exported: {args.out_bin}", flush=True)
    print(f"  val_d18 (Q1.15, emp>=23): MAE23={ev_q['mae23']:.3f} [47+:{ev_q['mae_op']:.3f}({ev_q['sv_op']:.1f}%) 39-46:{ev_q['mae_em']:.3f}({ev_q['sv_em']:.1f}%) "
          f"33-38:{ev_q['mae_cm']:.3f}({ev_q['sv_cm']:.1f}%) 28-32:{ev_q['mae_lm']:.3f}({ev_q['sv_lm']:.1f}%) 23-27:{ev_q['mae_pe']:.3f}({ev_q['sv_pe']:.1f}%)]", flush=True)
    print(f"  RMSE: ALL={ev_q['all_r']:.3f} MID={ev_q['mid_r']:.3f} LA={ev_q['la_r']:.3f} | Win23={ev_q['win23']:.2f}% BCE23={ev_q['bce23']:.4f} | FP32->Q1.15 dMAE23={ev_q['mae23']-ev_f['mae23']:+.4f}d", flush=True)
    print(f"  2-Bucket 5-Fam OLS (n={n_ols:,}): ALL={r5_all:.4f} (18..21:{r5_18:.3f}, 22..26:{r5_22:.3f})", flush=True)
    print(f"  2-Bucket 3-Fam OLS (n={n_ols:,}): ALL={r3_all:.4f} (18..21:{r3_18:.3f}, 22..26:{r3_22:.3f})", flush=True)
    print("[OLS5_LO] " + ",".join(f"{x:.5f}" for x in w24_5[:12]), flush=True)
    print("[OLS5_HI] " + ",".join(f"{x:.5f}" for x in w24_5[12:]), flush=True)
    print("[OLS3_LO] " + ",".join(f"{x:.5f}" for x in w20_3[:10]), flush=True)
    print("[OLS3_HI] " + ",".join(f"{x:.5f}" for x in w20_3[10:]), flush=True)


if __name__ == "__main__":
    main()
