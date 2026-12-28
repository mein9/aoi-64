#!/usr/bin/env python3
"""
Fast GPU Trainer & Q1.15 Exporter for OthelloSuperAxial-v5 (V5-A, V5-B, V5-C):
Keeps ALL 3 proven v4 pillars (6 calc_flip planes, 32-ch DW3x3+Axial, full x.amax ValH=32)
and adds SiLU + Multiplicative Phase FiLM + emp 16..30 1.5x upweight + 140ep bf16+torch.compile:
  - v5a (3-Block SuperAxial-v5, 63,952 B = 62.453 KB <= 63.80 KB):
      3 Blocks (C=32, PW_H=48), SiLU+FiLM, 26 pats (drop Row3), 130->32 x.amax Value!
  - v5b (2-Block 2-Phase-Pattern SuperAxial-v5, 65,072 B = 63.547 KB <= 63.80 KB):
      2 Blocks (C=32, PW_H=48), SiLU+FiLM, 1-Phase C33 + 2-Phase interleaved {C24, Edge8, Diag8},
      128->32 x.amax Value!
  - v5c (2-Block Wide SuperAxial-v5, 64,000 B = 62.500 KB <= 63.80 KB):
      2 Blocks (C=32, PW_H=64), SiLU+FiLM, full 30 pats (v4 skeleton), 131->32 x.amax Value!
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

sys.path.insert(0, "src")
sys.path.insert(0, "src/v2")
sys.path.insert(0, "src/v3")
sys.path.insert(0, "src/v4")

from train_q115 import (
    unpack_u64_to_8x8, extract_features, build_d4_orbit_map,
    build_edge_mask, q115_ste, quantize_tensor_q115
)
from train_v2 import load_corpus, build_exact_canon_tables
from train_v3 import build_extra_global_masks, compute_glob24, phase_buckets_4
from train_v4 import PAT_SQS_26, PAT_C33_4, build_c3x3_canon_table, compute_flip_planes_v4, prep_gpu_v4

MAGIC_MAP = {
    "v5a": 0x4135584F,  # "OX5A"
    "v5b": 0x4235584F,  # "OX5B"
    "v5c": 0x4335584F,  # "OX5C"
    "v5d": 0x4435584F,  # "OX5D" (Zero-SFU HardSwish + FiLM!)
}
MODEL_VERSION_AX5 = 5
C_IN   = 16
C_MID  = 32
POL_H  = 32
VAL_H  = 32
ORBITS = 10
SZ_HDR = 80


class AxialFiLMBlockV5(nn.Module):
    def __init__(self, pw_h: int, n_blocks: int, use_hswish: bool = False):
        super().__init__()
        self.pw_h = pw_h
        self.use_hswish = use_hswish
        self.rms_g  = nn.Parameter(torch.ones(C_MID))
        self.dw_w   = nn.Parameter(torch.randn(C_MID, 9) * (1.0 / 3.0))
        self.ax_w   = nn.Parameter(torch.zeros(3, C_MID))
        self.dw_b   = nn.Parameter(torch.zeros(C_MID))
        self.ph_w   = nn.Parameter(torch.zeros(2, C_MID))
        self.film_g = nn.Parameter(torch.zeros(2, C_MID))  # multiplicative phase FiLM: (1 + g)*u + b
        self.pw1_w  = nn.Parameter(torch.randn(pw_h, C_MID) * math.sqrt(2.0 / C_MID))
        self.pw1_b  = nn.Parameter(torch.zeros(pw_h))
        self.pw2_w  = nn.Parameter(torch.randn(pw_h, C_MID) * math.sqrt(1.0 / (pw_h * n_blocks)))
        self.pw2_b  = nn.Parameter(torch.zeros(C_MID))

    def forward(self, x, ph, ph2, qat: bool = True):
        rms_g  = q115_ste(self.rms_g, qat)
        dw_w   = q115_ste(self.dw_w, qat)
        ax_w   = q115_ste(self.ax_w, qat)
        dw_b   = q115_ste(self.dw_b, qat)
        ph_w   = q115_ste(self.ph_w, qat)
        film_g = q115_ste(self.film_g, qat)
        pw1_w  = q115_ste(self.pw1_w, qat)
        pw1_b  = q115_ste(self.pw1_b, qat)
        pw2_w  = q115_ste(self.pw2_w, qat)
        pw2_b  = q115_ste(self.pw2_b, qat)

        xn = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * rms_g.view(1, C_MID, 1, 1)
        # 9-slice fused DW3x3 (ZERO MIOpen groups=32 slow path; Triton fuses all 9 taps + axial + FiLM into 1 kernel!)
        xp = F.pad(xn, (1, 1, 1, 1))
        w = dw_w.view(1, C_MID, 9, 1, 1)
        dw = (
            xp[:, :, 0:8, 0:8] * w[:, :, 0] + xp[:, :, 0:8, 1:9] * w[:, :, 1] + xp[:, :, 0:8, 2:10] * w[:, :, 2] +
            xp[:, :, 1:9, 0:8] * w[:, :, 3] + xp[:, :, 1:9, 1:9] * w[:, :, 4] + xp[:, :, 1:9, 2:10] * w[:, :, 5] +
            xp[:, :, 2:10,0:8] * w[:, :, 6] + xp[:, :, 2:10,1:9] * w[:, :, 7] + xp[:, :, 2:10,2:10] * w[:, :, 8]
        )
        rs = xn.sum(dim=3, keepdim=True) * 0.125
        cs = xn.sum(dim=2, keepdim=True) * 0.125
        gs = xn.mean(dim=(2, 3), keepdim=True)

        u = dw + rs * ax_w[0].view(1, C_MID, 1, 1) + cs * ax_w[1].view(1, C_MID, 1, 1) \
               + gs * ax_w[2].view(1, C_MID, 1, 1) + dw_b.view(1, C_MID, 1, 1)
        gamma = (1.0 + ph.unsqueeze(1) * film_g[0] + ph2.unsqueeze(1) * film_g[1]).view(-1, C_MID, 1, 1)
        beta  = (ph.unsqueeze(1) * ph_w[0] + ph2.unsqueeze(1) * ph_w[1]).view(-1, C_MID, 1, 1)
        u = u * gamma + beta

        # Pure 2D GEMM PW1+PW2 via channels-last F.linear (zero MIOpen 1x1 conv overhead!)
        ut = u.permute(0, 2, 3, 1).contiguous()
        act = F.hardswish if self.use_hswish else F.silu
        h = act(F.linear(ut, pw1_w, pw1_b))
        out = F.linear(h, pw2_w.t().contiguous(), pw2_b).permute(0, 3, 1, 2)
        return x + out


class OthelloSuperAxialV5(nn.Module):
    def __init__(self, arch: str = "v5a"):
        super().__init__()
        assert arch in ("v5a", "v5b", "v5c", "v5d")
        self.arch = arch
        self.use_hswish = (arch == "v5d")
        if arch == "v5a":
            self.n_blocks, self.pw_h, self.pat_fams = 3, 48, 6
        elif arch == "v5b":
            self.n_blocks, self.pw_h, self.pat_fams = 2, 48, 4
        else:
            self.n_blocks, self.pw_h, self.pat_fams = 2, 64, 7
        self.val_in = 3 * C_MID + 24 + self.pat_fams + 4

        # Pattern tables
        self.pat_c33 = nn.Parameter(torch.randn(5096) * 0.02)
        if arch == "v5b":
            # 2-Phase interleaved [N, 2] tables -> 1 single ds_read_b32 on GPU!
            self.pat_c24_2p   = nn.Parameter(torch.randn(3280, 2) * 0.02)
            self.pat_edge_2p  = nn.Parameter(torch.randn(1640, 2) * 0.02)
            self.pat_diag8_2p = nn.Parameter(torch.randn(1640, 2) * 0.02)
        else:
            self.pat_c24   = nn.Parameter(torch.randn(3280) * 0.02)
            self.pat_edge  = nn.Parameter(torch.randn(1640) * 0.02)
            self.pat_diag8 = nn.Parameter(torch.randn(1640) * 0.02)
            self.pat_row2  = nn.Parameter(torch.randn(1640) * 0.02)
            self.pat_diag7 = nn.Parameter(torch.randn(560)  * 0.02)
            if arch in ("v5c", "v5d"):
                self.pat_row3 = nn.Parameter(torch.randn(1640) * 0.02)

        # Stem 16 -> 32
        self.stem_w     = nn.Parameter(torch.randn(C_MID, C_IN) * math.sqrt(2.0 / C_IN))
        self.stem_pat_g = nn.Parameter(torch.randn(C_MID) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(ORBITS, C_MID))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, C_MID))

        self.blocks = nn.ModuleList([AxialFiLMBlockV5(self.pw_h, self.n_blocks, use_hswish=self.use_hswish) for _ in range(self.n_blocks)])
        self.final_rms_g = nn.Parameter(torch.ones(C_MID))

        # Policy Head 32 -> 32 -> 1
        self.pol_w1     = nn.Parameter(torch.randn(POL_H, C_MID) * math.sqrt(2.0 / C_MID))
        self.pol_pos_b1 = nn.Parameter(torch.zeros(ORBITS, POL_H))
        self.pol_ph_w1  = nn.Parameter(torch.zeros(POL_H))
        self.pol_w2     = nn.Parameter(torch.randn(POL_H) * math.sqrt(1.0 / POL_H))
        self.pol_b2     = nn.Parameter(torch.zeros(1))

        # Full x.amax Value Head (val_in -> 32 -> 4+4)
        self.val_skip = nn.Parameter(torch.zeros(4, self.pat_fams))
        self.val_w1   = nn.Parameter(torch.randn(VAL_H, self.val_in) * math.sqrt(2.0 / self.val_in))
        self.val_b1   = nn.Parameter(torch.zeros(VAL_H))
        self.val_w2   = nn.Parameter(torch.randn(4, VAL_H) * math.sqrt(1.0 / VAL_H))
        self.val_b2   = nn.Parameter(torch.zeros(4))
        self.win_w2   = nn.Parameter(torch.randn(4, VAL_H) * math.sqrt(1.0 / VAL_H))
        self.win_b2   = nn.Parameter(torch.zeros(4))
        # H8.1 Auxiliary Endgame Linear Pattern Head (NOT exported -> 0 extra model bytes!)
        # Jointly trains the 30 Q1.15 pattern tables to be BOTH an elite CNN stem AND <=5.0-RMSE CPU MPC eval!
        self.aux_eg_lo = nn.Parameter(torch.zeros(self.pat_fams + 7))
        self.aux_eg_hi = nn.Parameter(torch.zeros(self.pat_fams + 7))

        # Static tables & masks
        (lc, sc), (lp8, sp8), (lp7, sp7) = build_exact_canon_tables()
        l33, s33 = build_c3x3_canon_table()
        self.register_buffer("lut_c33", torch.from_numpy(l33)); self.register_buffer("sgn_c33", torch.from_numpy(s33))
        self.register_buffer("lut_c24", torch.from_numpy(lc));  self.register_buffer("sgn_c24", torch.from_numpy(sc))
        self.register_buffer("lut_p8",  torch.from_numpy(lp8)); self.register_buffer("sgn_p8",  torch.from_numpy(sp8))
        self.register_buffer("lut_p7",  torch.from_numpy(lp7)); self.register_buffer("sgn_p7",  torch.from_numpy(sp7))
        self.register_buffer("pat_sqs", torch.tensor(PAT_SQS_26, dtype=torch.long))
        self.register_buffer("c33_sqs", torch.tensor(PAT_C33_4, dtype=torch.long))
        p8 = [3 ** (7 - k) for k in range(8)]
        p7 = [3 ** (6 - k) for k in range(7)] + [0]
        p9 = [3 ** (8 - k) for k in range(9)]
        self.register_buffer("pat_pows", torch.tensor([p8] * 18 + [p7] * 4 + [p8] * 4, dtype=torch.long))
        self.register_buffer("c33_pows", torch.tensor([p9] * 4, dtype=torch.long))
        self.register_buffer("sq_q", torch.tensor([((sq // 8 >= 4) * 2 + (sq % 8 >= 4)) for sq in range(64)], dtype=torch.long))
        self.register_buffer("orbit_map", build_d4_orbit_map())
        self.register_buffer("edge_mask", build_edge_mask().view(1, 1, 8, 8))

    def compute_pat_sums(self, planes14: torch.Tensor, empties: torch.Tensor, qat: bool = True):
        B = planes14.shape[0]
        dev = planes14.device
        trits = planes14[:, 0].reshape(B, 64).long() + 2 * planes14[:, 1].reshape(B, 64).long()
        raw33 = (trits[:, self.c33_sqs] * self.c33_pows.unsqueeze(0)).sum(dim=-1)
        z1 = torch.zeros(1, device=dev)
        def lk1(tbl, lut, sgn, r):
            return torch.cat([z1, q115_ste(tbl, qat)])[lut[r]] * sgn[r]

        q33 = lk1(self.pat_c33, self.lut_c33, self.sgn_c33, raw33)

        if self.arch == "v5b":
            raw = (trits[:, self.pat_sqs[:14]] * self.pat_pows[:14].unsqueeze(0)).sum(dim=-1)
            z2 = torch.zeros((1, 2), device=dev)
            w_late = torch.clamp((48.0 - empties) * (1.0 / 36.0), 0.0, 1.0).unsqueeze(1)
            w_early = 1.0 - w_late
            def lk2(tbl, lut, sgn, r):
                t = torch.cat([z2, q115_ste(tbl, qat)], dim=0)[lut[r]]  # [B, K, 2]
                return (t[:, :, 0] * w_early + t[:, :, 1] * w_late) * sgn[r]
            v0 = lk2(self.pat_c24_2p,   self.lut_c24, self.sgn_c24, raw[:, 0:8])
            v1 = lk2(self.pat_edge_2p,  self.lut_p8,  self.sgn_p8,  raw[:, 8:12])
            v2 = lk2(self.pat_diag8_2p, self.lut_p8,  self.sgn_p8,  raw[:, 12:14])
            q24 = v0[:, 0:4] + v0[:, 4:8]
            p_sums = torch.stack([q24.sum(1), v1.sum(1), v2.sum(1), q33.sum(1)], dim=1)
            return p_sums, q24, q33

        n_pat = 26 if self.arch in ("v5c", "v5d") else 22
        raw = (trits[:, self.pat_sqs[:n_pat]] * self.pat_pows[:n_pat].unsqueeze(0)).sum(dim=-1)
        v0 = lk1(self.pat_c24,   self.lut_c24, self.sgn_c24, raw[:, 0:8])
        v1 = lk1(self.pat_edge,  self.lut_p8,  self.sgn_p8,  raw[:, 8:12])
        v2 = lk1(self.pat_diag8, self.lut_p8,  self.sgn_p8,  raw[:, 12:14])
        v3 = lk1(self.pat_row2,  self.lut_p8,  self.sgn_p8,  raw[:, 14:18])
        v4 = lk1(self.pat_diag7, self.lut_p7,  self.sgn_p7,  raw[:, 18:22])
        q24 = v0[:, 0:4] + v0[:, 4:8]
        if self.arch in ("v5c", "v5d"):
            v5 = lk1(self.pat_row3, self.lut_p8, self.sgn_p8, raw[:, 22:26])
            p_sums = torch.stack([q24.sum(1), v1.sum(1), v2.sum(1), v3.sum(1), v4.sum(1), v5.sum(1), q33.sum(1)], dim=1)
        else:
            p_sums = torch.stack([q24.sum(1), v1.sum(1), v2.sum(1), v3.sum(1), v4.sum(1), q33.sum(1)], dim=1)
        return p_sums, q24, q33

    def forward(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat: bool = True):
        B = planes14.shape[0]
        act = F.hardswish if self.use_hswish else F.silu
        p_sums, q24, q33 = self.compute_pat_sums(planes14, empties, qat=qat)
        pat_tot = p_sums.sum(dim=1)

        pl16 = torch.cat([
            planes14[:, :8],
            planes14[:, 8:9]   * (1.0 / 16.0),
            planes14[:, 9:10]  * (1.0 / 8.0),
            planes14[:, 10:11] * (1.0 / 16.0),
            planes14[:, 11:12] * (1.0 / 8.0),
            planes14[:, 12:13] * (1.0 / 8.0),
            planes14[:, 13:14] * (1.0 / 8.0),
            q24[:, self.sq_q].view(B, 1, 8, 8),
            q33[:, self.sq_q].view(B, 1, 8, 8),
        ], dim=1)

        ph = glob24[:, 1]
        ph2 = ph * ph
        sw = q115_ste(self.stem_w, qat)
        x = F.linear(pl16.permute(0, 2, 3, 1).contiguous(), sw).permute(0, 3, 1, 2)
        x = x + pat_tot.view(B, 1, 1, 1) * q115_ste(self.stem_pat_g, qat).view(1, C_MID, 1, 1)
        x = x + q115_ste(self.stem_pos_b, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        sph = q115_ste(self.stem_ph_w, qat)
        x = act(x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, C_MID, 1, 1))

        for blk in self.blocks:
            x = blk(x, ph, ph2, qat=qat)
        x = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * q115_ste(self.final_rms_g, qat).view(1, C_MID, 1, 1)

        pw1 = q115_ste(self.pol_w1, qat)
        p1 = F.linear(x.permute(0, 2, 3, 1).contiguous(), pw1).permute(0, 3, 1, 2)
        p1 = p1 + q115_ste(self.pol_pos_b1, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        p1 = act(p1 + (ph.unsqueeze(1) * q115_ste(self.pol_ph_w1, qat)).view(B, POL_H, 1, 1))
        pol_logits = F.linear(
            p1.permute(0, 2, 3, 1).contiguous(), q115_ste(self.pol_w2, qat).view(1, POL_H), q115_ste(self.pol_b2, qat)
        ).reshape(B, 64)

        vin = torch.cat([
            x.mean(dim=(2, 3)),
            (x * self.edge_mask).sum(dim=(2, 3)) * (1.0 / 28.0),
            x.amax(dim=(2, 3)),
            glob24,
            p_sums,
            q24.amax(dim=1, keepdim=True),
            q24.amin(dim=1, keepdim=True),
            q33.amax(dim=1, keepdim=True),
            q33.amin(dim=1, keepdim=True),
        ], dim=1)
        vh = act(F.linear(vin, q115_ste(self.val_w1, qat), q115_ste(self.val_b1, qat)))
        vb = F.linear(vh, q115_ste(self.val_w2, qat), q115_ste(self.val_b2, qat)) + F.linear(p_sums, q115_ste(self.val_skip, qat))
        wb = F.linear(vh, q115_ste(self.win_w2, qat), q115_ste(self.win_b2, qat))
        pbw = phase_buckets_4(empties)
        val_out = 64.0 * torch.tanh((vb * pbw).sum(1))
        win_out = (wb * pbw).sum(1)

        # H8.1 Auxiliary 2-Bucket Phase-Lerped Endgame Linear Eval (uses exact QAT p_sums + bitboard scalars)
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

    def export_q115_bin(self, path: str, ols_w: np.ndarray = None) -> int:
        if self.arch == "v5b":
            tensors = [self.pat_c33, self.pat_c24_2p, self.pat_edge_2p, self.pat_diag8_2p]
        elif self.arch == "v5a":
            tensors = [self.pat_c33, self.pat_c24, self.pat_edge, self.pat_diag8, self.pat_row2, self.pat_diag7]
        else:
            tensors = [self.pat_c33, self.pat_c24, self.pat_edge, self.pat_diag8, self.pat_row2, self.pat_row3, self.pat_diag7]

        tensors.extend([self.stem_w, self.stem_pat_g, self.stem_pos_b, self.stem_ph_w])
        for blk in self.blocks:
            tensors.extend([
                blk.rms_g, blk.dw_w, blk.ax_w, blk.dw_b, blk.ph_w, blk.film_g,
                blk.pw1_w, blk.pw1_b, blk.pw2_w, blk.pw2_b,
            ])
        tensors.extend([
            self.final_rms_g,
            self.pol_w1, self.pol_pos_b1, self.pol_ph_w1, self.pol_w2, self.pol_b2,
            self.val_skip, self.val_w1, self.val_b1, self.val_w2, self.val_b2, self.win_w2, self.win_b2,
        ])

        scales, payload = [], []
        for t in tensors:
            q, s = quantize_tensor_q115(t)
            scales.append(s)
            payload.append(q)

        n_scales = len(scales)
        assert n_scales <= 56, f"Too many scales ({n_scales})!"
        raw_i16 = SZ_HDR + sum(p.size for p in payload)
        tot_i16 = ((raw_i16 + 7) // 8) * 8
        assert tot_i16 * 2 <= 65331, f"Model {tot_i16*2} B > 65,331 B cap!"

        header = np.zeros(SZ_HDR, dtype=np.int16)
        magic = MAGIC_MAP[self.arch]
        header[0]  = np.int16(magic & 0xFFFF)
        header[1]  = np.int16((magic >> 16) & 0xFFFF)
        header[2]  = np.int16(MODEL_VERSION_AX5)
        header[3]  = np.int16(tot_i16)
        header[4]  = np.int16(C_IN)
        header[5]  = np.int16(C_MID)
        header[6]  = np.int16(self.n_blocks)
        header[7]  = np.int16(self.pw_h)
        header[8]  = np.int16(POL_H)
        header[9]  = np.int16(VAL_H)
        header[10] = np.int16(n_scales)
        header[11] = np.int16(self.pat_fams)
        for i, sc in enumerate(scales):
            header[12 + i] = np.int16(sc)
        if ols_w is not None:
            header[69] = np.int16(0x4F4C)
            header[70:70 + len(ols_w)] = np.asarray(ols_w, dtype=np.float16).view(np.int16)

        full = np.concatenate([header] + payload)
        full_padded = np.concatenate([full, np.zeros(tot_i16 - raw_i16, dtype=np.int16)])
        raw_bytes = full_padded.astype("<i2").tobytes()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(raw_bytes)
        return len(raw_bytes)


@torch.no_grad()
def evaluate_ax5(model: OthelloSuperAxialV5, va: dict, bs: int = 4096):
    model.eval()
    sq_e = abs_e = pol_ce = mid_sq = eg_sq = 0.0
    t1 = t3 = wc = wt_n = mid_n = eg_n = 0
    for s in range(0, va["N"], bs):
        e = min(va["N"], s + bs)
        pl, em = va["planes"][s:e].float(), va["empties"][s:e]
        pred, win_l, logits, pred_eg = model(pl, va["glob"][s:e], em, qat=True)
        yv, mv = va["value"][s:e], va["move"][s:e]
        diff = pred - yv
        sq_e += float(diff.pow(2).sum()); abs_e += float(diff.abs().sum())
        mid = (em >= 14) & (em <= 44)
        if mid.any(): mid_sq += float(diff[mid].pow(2).sum()); mid_n += int(mid.sum())
        egm = (em >= 10) & (em <= 26)
        if egm.any(): eg_sq += float((pred_eg[egm] - yv[egm]).pow(2).sum()); eg_n += int(egm.sum())
        lm = pl[:, 3].reshape(-1, 64) > 0.5
        ml = logits.masked_fill(~lm, -1e9)
        pol_ce += float(F.cross_entropy(ml, mv, reduction="sum"))
        t1 += int((ml.argmax(1) == mv).sum())
        t3 += int((ml.topk(3, dim=1).indices == mv.unsqueeze(1)).any(1).sum())
        nz = yv != 0
        wc += int(((win_l[nz] > 0) == (yv[nz] > 0)).sum()); wt_n += int(nz.sum())
    Nv = va["N"]
    return {
        "rmse": math.sqrt(sq_e / Nv), "mid_rmse": math.sqrt(mid_sq / max(1, mid_n)),
        "eg_rmse": math.sqrt(eg_sq / max(1, eg_n)),
        "mae": abs_e / Nv, "win_acc": 100.0 * wc / max(1, wt_n),
        "pol_ce": pol_ce / Nv, "pol_top1": 100.0 * t1 / Nv, "pol_top3": 100.0 * t3 / Nv,
    }


@torch.no_grad()
def fit_ols_endgame_weights_ax5(model: OthelloSuperAxialV5, tr: dict, bs: int = 8192) -> np.ndarray:
    model.eval()
    eg = tr["empties"] <= 24
    pl = tr["planes"][eg]; em = tr["empties"][eg]; yv = tr["value"][eg]
    ps_list = []
    for s in range(0, pl.shape[0], bs):
        p_sums, _, _ = model.compute_pat_sums(pl[s:s+bs].float(), em[s:s+bs], qat=True)
        ps_list.append(p_sums.cpu())
    PS = torch.cat(ps_list, dim=0)
    return torch.linalg.lstsq(PS, yv.cpu()).solution.numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, default="v5a", choices=["v5a", "v5b", "v5c", "v5d"])
    ap.add_argument("--out-name", type=str, default="")
    ap.add_argument("--aux-eg-lambda", type=float, default=0.0)
    ap.add_argument("--d12-data", type=str, default="data/corpus_d12.bin")
    ap.add_argument("--d18-data", type=str, default="data/corpus_d18.bin")
    ap.add_argument("--d20-data", type=str, default="data/corpus_d20.bin")
    ap.add_argument("--val-d12",  type=str, default="data/val_corpus.bin")
    ap.add_argument("--val-d18",  type=str, default="data/val_d18.bin")
    ap.add_argument("--teacher-cache", type=str, default="artifacts/v5/teacher_v4_tta8.pt")
    ap.add_argument("--out-dir", type=str, default="artifacts/v5")
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.0e-2)
    ap.add_argument("--min-lr", type=float, default=1.0e-4)
    ap.add_argument("--max-minutes", type=float, default=6.0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    masks = build_extra_global_masks(device)

    raw_d12, raw_d18, raw_d20 = load_corpus(args.d12_data), load_corpus(args.d18_data), load_corpus(args.d20_data)
    raw_v12, raw_v18 = load_corpus(args.val_d12), load_corpus(args.val_d18)
    d12, d18, d20 = prep_gpu_v4(raw_d12, device, masks), prep_gpu_v4(raw_d18, device, masks), prep_gpu_v4(raw_d20, device, masks)
    va12, va18 = prep_gpu_v4(raw_v12, device, masks), prep_gpu_v4(raw_v18, device, masks)

    emp_all = torch.cat([d12["empties"], d18["empties"], d20["empties"]], dim=0)
    d12_w = 1.35 if args.arch == "v5d" else 1.0
    lm_w  = 1.35 if args.arch == "v5d" else 1.5
    base_w = torch.cat([
        torch.full((d12["N"],), d12_w, device=device),
        torch.full((d18["N"],), 2.5, device=device),
        torch.full((d20["N"],), 4.0, device=device),
    ], dim=0)
    # Upweight late-midgame emp 16..30 while keeping d12+d18+d20 balanced!
    late_mid_boost = torch.where((emp_all >= 16.0) & (emp_all <= 30.0), lm_w, 1.0)
    tr = {
        "planes":  torch.cat([d12["planes"],  d18["planes"],  d20["planes"]],  dim=0),
        "glob":    torch.cat([d12["glob"],    d18["glob"],    d20["glob"]],    dim=0),
        "empties": emp_all,
        "move":    torch.cat([d12["move"],    d18["move"],    d20["move"]],    dim=0),
        "value":   torch.cat([d12["value"],   d18["value"],   d20["value"]],   dim=0),
        "weight":  base_w * late_mid_boost,
        "t_val_w": torch.cat([
            torch.full((d12["N"],), 0.25, device=device),
            torch.full((d18["N"],), 0.14, device=device),
            torch.full((d20["N"],), 0.08, device=device),
        ], dim=0),
        "N": d12["N"] + d18["N"] + d20["N"],
    }

    tc = torch.load(args.teacher_cache, map_location=device, weights_only=True)
    t_val, t_win, t_pol = tc["tr_v"], tc["tr_w"], tc["tr_p"]

    model = OthelloSuperAxialV5(arch=args.arch).to(device)
    tmp_bin = os.path.join(args.out_dir, f"{args.arch}_check.bin")
    nbytes = model.export_q115_bin(tmp_bin)
    os.remove(tmp_bin)
    print(f"[train-ax5:{args.arch}] Prepped {tr['N']:,} pos in {time.time()-t_start:.1f}s | bytes={nbytes:,} ({nbytes/1024:.3f} KB <= 63.80 KB)", flush=True)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = 0.9965

    train_fn = model if args.no_compile else torch.compile(model)
    pat_params = [p for n, p in model.named_parameters() if n.startswith("pat_")]
    oth_params = [p for n, p in model.named_parameters() if not n.startswith("pat_")]
    opt = torch.optim.AdamW([
        {"params": pat_params, "lr": args.lr * 1.25, "weight_decay": 4.0e-3},
        {"params": oth_params, "lr": args.lr,        "weight_decay": 2.0e-4},
    ], betas=(0.9, 0.98))

    N_train = tr["N"]
    steps_per_epoch = max(1, N_train // args.batch_size)
    n_drop = steps_per_epoch * args.batch_size
    total_steps = args.epochs * steps_per_epoch

    def lr_lambda(step):
        warmup = min(400, max(30, total_steps // 18))
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return (args.min_lr / args.lr) + (1.0 - args.min_lr / args.lr) * cos

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_score, best_state, global_step, T_kl = 1e9, None, 0, 1.5
    t_loop = time.time()

    for epoch in range(1, args.epochs + 1):
        if (time.time() - t_loop) / 60.0 >= args.max_minutes:
            print(f"[train-ax5:{args.arch}] Hit max_minutes={args.max_minutes:.1f}m at epoch {epoch}.", flush=True)
            break

        model.train()
        use_qat = (epoch > 10)
        perm = torch.randperm(N_train, device=device)[:n_drop]

        for start in range(0, n_drop, args.batch_size):
            idx = perm[start:start + args.batch_size]
            pl = tr["planes"][idx].float(); gl = tr["glob"][idx]; em = tr["empties"][idx]
            mv = tr["move"][idx]; yv = tr["value"][idx]; ws = tr["weight"][idx]

            sym = torch.randint(0, 8, (pl.shape[0],), device=device)
            r, c = mv // 8, mv % 8
            mt, mv_f, mh = (sym & 4) != 0, (sym & 2) != 0, (sym & 1) != 0
            pl = torch.where(mt[:, None, None, None], pl.transpose(2, 3), pl); r, c = torch.where(mt, c, r), torch.where(mt, r, c)
            pl = torch.where(mv_f[:, None, None, None], pl.flip(2), pl); r = torch.where(mv_f, 7 - r, r)
            pl = torch.where(mh[:, None, None, None], pl.flip(3), pl); c = torch.where(mh, 7 - c, c)
            mv_aug = r * 8 + c

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_v, win_l, pol_l, pred_eg = train_fn(pl, gl, em, qat=use_qat)
            pred_v, win_l, pol_l, pred_eg = pred_v.float(), win_l.float(), pol_l.float(), pred_eg.float()

            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * ws).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * ws).mean()
            legal_m = pl[:, 3].reshape(-1, 64) > 0.5
            ml = pol_l.masked_fill(~legal_m, -1e9)
            loss_p = (F.cross_entropy(ml, mv_aug, reduction="none") * ws).mean()

            tv, tw, tp = t_val[idx].float(), t_win[idx].float(), t_pol[idx].float()
            tp = torch.where(mt[:, None, None], tp.transpose(1, 2), tp)
            tp = torch.where(mv_f[:, None, None], tp.flip(1), tp)
            tp = torch.where(mh[:, None, None], tp.flip(2), tp)
            tp_m = tp.reshape(-1, 64).masked_fill(~legal_m, -1e9)
            loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * ws * tr["t_val_w"][idx]).mean()
            loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * ws * 0.20).mean()
            log_p_s = F.log_softmax(ml / T_kl, dim=1)
            p_t = F.softmax(tp_m / T_kl, dim=1)
            kl = torch.where(legal_m, p_t * (torch.log(p_t.clamp_min(1e-8)) - log_p_s), torch.zeros_like(p_t)).sum(dim=1)
            loss_kd_p = (kl * (T_kl * T_kl) * ws).mean()
            loss = loss_v + loss_kd_v + 1.15 * loss_w + loss_kd_w + 0.65 * loss_p + 0.60 * loss_kd_p
            if args.aux_eg_lambda > 0.0:
                eg_m = ((em >= 10.0) & (em <= 26.0)).float()
                loss_eg = (F.smooth_l1_loss(pred_eg, yv, beta=2.0, reduction="none") * ws * eg_m).sum() / (eg_m.sum() + 1e-6)
                loss = loss + args.aux_eg_lambda * loss_eg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()

            global_step += 1
            d = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(d).add_(pm.data, alpha=1.0 - d)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            m18 = evaluate_ax5(ema_model, va18)
            comp = 0.65 * m18["rmse"] + 0.35 * m18["mid_rmse"] + 0.45 * m18["pol_ce"]
            mark = ""
            if epoch >= 15 and comp < best_score:
                best_score = comp
                best_state = copy.deepcopy(ema_model.state_dict())
                mark = " *BEST*"
            print(
                f"ep={epoch:3d} ({(time.time()-t_loop)/60:.2f}m) | "
                f"val_d18: RMSE={m18['rmse']:.3f} mid={m18['mid_rmse']:.3f} "
                f"Win={m18['win_acc']:.2f}% CE={m18['pol_ce']:.3f} Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}% aux_eg={m18['eg_rmse']:.3f}{mark}",
                flush=True
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    m18 = evaluate_ax5(ema_model, va18)
    m12 = evaluate_ax5(ema_model, va12)
    ols_w = fit_ols_endgame_weights_ax5(ema_model, tr)
    out_tag = args.out_name if args.out_name else args.arch
    out_bin = os.path.join(args.out_dir, f"{out_tag}_q115.bin")
    out_pt  = os.path.join(args.out_dir, f"{out_tag}_q115.pt")
    nbytes = ema_model.export_q115_bin(out_bin, ols_w=ols_w)
    torch.save({"model": ema_model.state_dict(), "arch": args.arch, "ols_w": ols_w, "val_d18": m18}, out_pt)
    print(
        f"[DONE:{out_tag}] train_min={(time.time()-t_loop)/60:.2f}m total_min={(time.time()-t_start)/60:.2f}m | "
        f"bytes={nbytes:,} ({nbytes/1024:.3f} KB <= 63.80 KB) | "
        f"val_d18: RMSE={m18['rmse']:.3f} mid={m18['mid_rmse']:.3f} Win={m18['win_acc']:.2f}% "
        f"Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}% aux_eg={m18['eg_rmse']:.3f} | "
        f"val_d12: RMSE={m12['rmse']:.3f} Top1={m12['pol_top1']:.2f}% | saved={out_bin}",
        flush=True
    )


if __name__ == "__main__":
    main()
