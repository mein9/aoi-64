#!/usr/bin/env python3
"""
Fast GPU Trainer & Q1.15 Exporter for OthelloHyperWMMA-v5 (OSR5-A & OSR5-B):
- Strictly <= 65,331 B (63.80 KB) Q1.15 int16 CU-LDS-resident!
- Zero 4x calc_flip planes (16 fast planes: 8 base bitboard + adj_p/adj_o + 4 local
  pattern planes q24/q33/edge_loc/diag_loc + phase + mob_diff; optional --flip2).
- Replaces 2x(DW3x3+Axial) with Exact D4-Equivariant Full-Rank 64x64 WMMA Spatial Mixing:
    * OSR5-A: Shared D4 S_full[64,64] + 2 Blks (C=32, PW_H=64) -> 65,072 B (63.547 KB)
    * OSR5-B: 2-Head D4 Spatial (S_full[64,64] ch 0..15 + D4 low-rank U[64,16]@V[16,64]
      ch 16..31) + 2 Blks (C=32, PW_H=48) -> 65,008 B (63.484 KB)
- Compact WMMA-aligned Value Head (96 -> 16 -> 4+4).
- Fast training (#113): batch=16384 + torch.compile + precomputed GPU tensors + cached
  v4 8x D4-TTA teacher predictions -> < 3-4 min per model on RX 9070 XT!
"""

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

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
from train_v2 import load_corpus, build_exact_canon_tables, PAT_SQS_22
from train_v3 import (
    build_extra_global_masks, compute_glob24, phase_buckets_4,
    apply_d4_planes, invert_d4_planes
)
from train_v4 import (
    PAT_SQS_26, PAT_C33_4, build_c3x3_canon_table,
    compute_flip_planes_v4, OthelloSuperAxialV4
)

MODEL_MAGIC_V5A = 0x4135534F  # "OS5A"
MODEL_MAGIC_V5B = 0x4235534F  # "OS5B"
MODEL_VERSION_V5 = 5

M5_C_IN     = 16
M5_C        = 32
M5_BLOCKS   = 2
M5_POL_H    = 32
M5_VAL_H    = 16
M5_ORBITS   = 10
M5_PAT_FAMS = 7
M5_VAL_IN   = 2 * M5_C + 21 + M5_PAT_FAMS + 4  # 96 (exact multiple of 16!)
SZ5_HEADER  = 80

GLOB21_IDX = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]


def d4_transform_sq(sq: int, sym: int) -> int:
    r, c = divmod(sq, 8)
    if sym & 4:
        r, c = c, r
    if sym & 2:
        r = 7 - r
    if sym & 1:
        c = 7 - c
    return r * 8 + c


def build_d4_sq_perms() -> torch.Tensor:
    perms = torch.zeros((8, 64), dtype=torch.long)
    for g in range(8):
        for sq in range(64):
            perms[g, sq] = d4_transform_sq(sq, g)
    return perms


def build_d4_pair_orbit_map():
    """Map every ordered pair (i, j) in [0..63]x[0..63] to its exact D4 orbit id."""
    perms = build_d4_sq_perms().numpy()
    canon_to_id = {}
    orbit_map = np.zeros((64, 64), dtype=np.int64)
    is_local3x3 = []
    for i in range(64):
        ri, ci = divmod(i, 8)
        for j in range(64):
            rj, cj = divmod(j, 8)
            best = min((int(perms[g, i]), int(perms[g, j])) for g in range(8))
            if best not in canon_to_id:
                canon_to_id[best] = len(canon_to_id)
                is_local3x3.append(max(abs(ri - rj), abs(ci - cj)) <= 1)
            orbit_map[i, j] = canon_to_id[best]
    return torch.from_numpy(orbit_map), len(canon_to_id), torch.tensor(is_local3x3, dtype=torch.bool)


def build_line_diag_incidence():
    """Exact D4-equivariant incidence matrices mapping line & diagonal patterns to 64 squares."""
    # Line patterns: Edge8 (8..11), Row2 (14..17), Row3 (22..25) -> 12 instances
    line_ids = [8, 9, 10, 11, 14, 15, 16, 17, 22, 23, 24, 25]
    m_edge = torch.zeros((12, 64), dtype=torch.float32)
    for k, pid in enumerate(line_ids):
        for sq in PAT_SQS_26[pid]:
            m_edge[k, sq] = 1.0
    # Diag patterns: Diag8 (12..13, len 8), Diag7 (18..21, len 7 - skip dummy 8th slot!) -> 6 instances
    diag_ids = [12, 13, 18, 19, 20, 21]
    m_diag = torch.zeros((6, 64), dtype=torch.float32)
    for k, pid in enumerate(diag_ids):
        sqs = PAT_SQS_26[pid][:7] if pid >= 18 else PAT_SQS_26[pid]
        for sq in sqs:
            m_diag[k, sq] = 1.0
    return m_edge, m_diag


@torch.no_grad()
def compute_adj_counts(P: torch.Tensor, O: torch.Tensor):
    """3x3 neighbor disc counts (excluding self) via fast conv2d — 8 bitshifts on GPU!"""
    k3 = torch.ones((1, 1, 3, 3), device=P.device, dtype=torch.float32)
    k3[0, 0, 1, 1] = 0.0
    adj_p = F.conv2d(P.unsqueeze(1), k3, padding=1).squeeze(1)
    adj_o = F.conv2d(O.unsqueeze(1), k3, padding=1).squeeze(1)
    return adj_p, adj_o


class SpatialBlockV5(nn.Module):
    def __init__(self, pw_h: int):
        super().__init__()
        self.pw_h = pw_h
        self.rms_g  = nn.Parameter(torch.ones(M5_C))
        self.g_self = nn.Parameter(torch.ones(M5_C) * 0.5)
        self.g_sp   = nn.Parameter(torch.ones(M5_C) * 0.5)
        self.sp_b   = nn.Parameter(torch.zeros(M5_C))
        self.ph_w   = nn.Parameter(torch.zeros(2, M5_C))
        self.pw1_w  = nn.Parameter(torch.randn(pw_h, M5_C) * math.sqrt(2.0 / M5_C))
        self.pw1_b  = nn.Parameter(torch.zeros(pw_h))
        self.pw2_w  = nn.Parameter(torch.randn(pw_h, M5_C) * math.sqrt(1.0 / (pw_h * M5_BLOCKS)))
        self.pw2_b  = nn.Parameter(torch.zeros(M5_C))

    def forward(self, x, ph, ph2, S_full, U=None, V=None, qat=True):
        # x: [B, 64, 32] (channels-last -> ALL ops are pure 2D GEMMs, 0 batched-GEMM bugs, 2x faster!)
        B = x.shape[0]
        rms_g  = q115_ste(self.rms_g, qat)
        g_self = q115_ste(self.g_self, qat)
        g_sp   = q115_ste(self.g_sp, qat)
        sp_b   = q115_ste(self.sp_b, qat)
        ph_w   = q115_ste(self.ph_w, qat)
        pw1_w  = q115_ste(self.pw1_w, qat)
        pw1_b  = q115_ste(self.pw1_b, qat)
        pw2_w  = q115_ste(self.pw2_w, qat)
        pw2_b  = q115_ste(self.pw2_b, qat)

        xn = x * torch.rsqrt(x.pow(2).mean(dim=2, keepdim=True) + 1e-5) * rms_g.view(1, 1, M5_C)

        # Pure 2D GEMM spatial mixing on [B*C, 64]
        xnt = xn.transpose(1, 2).contiguous()  # [B, 32, 64]
        if U is None:
            sp = (xnt.reshape(B * M5_C, 64) @ S_full.t()).reshape(B, M5_C, 64).transpose(1, 2)
        else:
            sp0 = (xnt[:, :16, :].reshape(B * 16, 64) @ S_full.t()).reshape(B, 16, 64)
            z1  = (xnt[:, 16:, :].reshape(B * 16, 64) @ V.t())          # [B*16, 16]
            sp1 = (z1 @ U.t()).reshape(B, 16, 64)
            sp  = torch.cat([sp0, sp1], dim=1).transpose(1, 2)

        ph_b = (ph.unsqueeze(1) * ph_w[0] + ph2.unsqueeze(1) * ph_w[1]).unsqueeze(1)  # [B, 1, 32]
        u = xn * g_self.view(1, 1, M5_C) + sp * g_sp.view(1, 1, M5_C) + sp_b.view(1, 1, M5_C) + ph_b

        # Pure 2D GEMM Pointwise MLP: [B, 64, 32] -> [B, 64, pw_h] -> [B, 64, 32]
        h = F.relu(F.linear(u, pw1_w, pw1_b))
        out = F.linear(h, pw2_w.t().contiguous(), pw2_b)
        return x + out


class OthelloHyperWMMAV5(nn.Module):
    def __init__(self, arch: str = "osr5a", use_flip2: bool = False):
        super().__init__()
        assert arch in ("osr5a", "osr5b")
        self.arch = arch
        self.use_flip2 = use_flip2
        self.pw_h = 64 if arch == "osr5a" else 48

        # 30-instance, 7-family D4+ColorSwap patterns (15,496 int16s)
        self.pat_c33   = nn.Parameter(torch.randn(5096) * 0.02)
        self.pat_c24   = nn.Parameter(torch.randn(3280) * 0.02)
        self.pat_edge  = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_diag8 = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_row2  = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_row3  = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_diag7 = nn.Parameter(torch.randn(560)  * 0.02)

        # Stem 16 -> 32
        self.stem_w     = nn.Parameter(torch.randn(M5_C, M5_C_IN) * math.sqrt(2.0 / M5_C_IN))
        self.stem_pat_g = nn.Parameter(torch.randn(M5_C) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(M5_ORBITS, M5_C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, M5_C))

        # Exact D4-Equivariant Full-Rank 64x64 Spatial Mixing S_full
        pair_map, n_orbits, is_loc = build_d4_pair_orbit_map()
        self.register_buffer("d4_pair_map", pair_map)
        s_init = torch.randn(n_orbits) * 0.03
        s_init[is_loc] = torch.randn(int(is_loc.sum())) * 0.18
        self.s_orb = nn.Parameter(s_init)

        # Optional 2nd Head D4 Low-Rank Spatial Mixing (OSR5-B)
        self.register_buffer("d4_sq_perms", build_d4_sq_perms())
        if arch == "osr5b":
            self.u_base = nn.Parameter(torch.randn(2, 64) * 0.12)
            self.v_base = nn.Parameter(torch.randn(2, 64) * 0.12)

        self.blocks = nn.ModuleList([SpatialBlockV5(self.pw_h) for _ in range(M5_BLOCKS)])
        self.final_rms_g = nn.Parameter(torch.ones(M5_C))

        # Policy Head 32 -> 32 -> 1
        self.pol_w1     = nn.Parameter(torch.randn(M5_POL_H, M5_C) * math.sqrt(2.0 / M5_C))
        self.pol_pos_b1 = nn.Parameter(torch.zeros(M5_ORBITS, M5_POL_H))
        self.pol_ph_w1  = nn.Parameter(torch.zeros(M5_POL_H))
        self.pol_w2     = nn.Parameter(torch.randn(M5_POL_H) * math.sqrt(1.0 / M5_POL_H))
        self.pol_b2     = nn.Parameter(torch.zeros(1))

        # Compact WMMA-aligned Value Head 96 -> 16 -> 4+4
        self.val_skip = nn.Parameter(torch.zeros(4, M5_PAT_FAMS))
        self.val_w1   = nn.Parameter(torch.randn(M5_VAL_H, M5_VAL_IN) * math.sqrt(2.0 / M5_VAL_IN))
        self.val_b1   = nn.Parameter(torch.zeros(M5_VAL_H))
        self.val_w2   = nn.Parameter(torch.randn(4, M5_VAL_H) * math.sqrt(1.0 / M5_VAL_H))
        self.val_b2   = nn.Parameter(torch.zeros(4))
        self.win_w2   = nn.Parameter(torch.randn(4, M5_VAL_H) * math.sqrt(1.0 / M5_VAL_H))
        self.win_b2   = nn.Parameter(torch.zeros(4))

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
        self.register_buffer("orbit_flat", build_d4_orbit_map().reshape(64))
        self.register_buffer("edge_mask_flat", build_edge_mask().reshape(1, 1, 64))
        m_edge, m_diag = build_line_diag_incidence()
        self.register_buffer("m_edge", m_edge)  # [12, 64]
        self.register_buffer("m_diag", m_diag)  # [6, 64]
        self.register_buffer("glob21_idx", torch.tensor(GLOB21_IDX, dtype=torch.long))

    def materialize_spatial(self, qat: bool = True):
        S_full = q115_ste(self.s_orb[self.d4_pair_map], qat)  # [64, 64]
        if self.arch == "osr5a":
            return S_full, None, None
        # Exact D4 regular-rep low-rank U[64, 16], V[16, 64]
        # U[sq, 8*k + g] = u_base[k, d4_sq_perms[g, sq]]
        u_cols = self.u_base[:, self.d4_sq_perms]  # [2, 8, 64]
        v_rows = self.v_base[:, self.d4_sq_perms]  # [2, 8, 64]
        U = q115_ste(u_cols.reshape(16, 64).t().contiguous(), qat)  # [64, 16]
        V = q115_ste(v_rows.reshape(16, 64).contiguous(), qat)      # [16, 64]
        return S_full, U, V

    def compute_pat_features(self, pl_base: torch.Tensor, qat: bool = True):
        B = pl_base.shape[0]
        trits = pl_base[:, 0].reshape(B, 64).long() + 2 * pl_base[:, 1].reshape(B, 64).long()
        raw = (trits[:, self.pat_sqs] * self.pat_pows.unsqueeze(0)).sum(dim=-1)
        raw33 = (trits[:, self.c33_sqs] * self.c33_pows.unsqueeze(0)).sum(dim=-1)
        z = torch.zeros(1, device=pl_base.device)
        def lk(tbl, lut, sgn, r):
            return torch.cat([z, q115_ste(tbl, qat)])[lut[r]] * sgn[r]
        v0 = lk(self.pat_c24,   self.lut_c24, self.sgn_c24, raw[:, 0:8])
        v1 = lk(self.pat_edge,  self.lut_p8,  self.sgn_p8,  raw[:, 8:12])
        v2 = lk(self.pat_diag8, self.lut_p8,  self.sgn_p8,  raw[:, 12:14])
        v3 = lk(self.pat_row2,  self.lut_p8,  self.sgn_p8,  raw[:, 14:18])
        v4 = lk(self.pat_diag7, self.lut_p7,  self.sgn_p7,  raw[:, 18:22])
        v5 = lk(self.pat_row3,  self.lut_p8,  self.sgn_p8,  raw[:, 22:26])
        v6 = lk(self.pat_c33,   self.lut_c33, self.sgn_c33, raw33)
        q24 = v0[:, 0:4] + v0[:, 4:8]
        q33 = v6
        p_sums = torch.stack([q24.sum(1), v1.sum(1), v2.sum(1), v3.sum(1), v4.sum(1), v5.sum(1), q33.sum(1)], dim=1)
        # Local line & diagonal pattern planes [B, 64]
        line_vals = torch.cat([v1, v3, v5], dim=1)  # [B, 12]
        diag_vals = torch.cat([v2, v4], dim=1)      # [B, 6]
        edge_loc = torch.matmul(line_vals, self.m_edge)  # [B, 64]
        diag_loc = torch.matmul(diag_vals, self.m_diag)  # [B, 64]
        return p_sums, q24, q33, edge_loc, diag_loc

    def forward(self, pl_in: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat: bool = True):
        # pl_in: [B, 10 or 12, 8, 8] -> 0..7 base, 8..9 adj_p/adj_o, (opt 10..11 fp_cnt/fo_cnt)
        B = pl_in.shape[0]
        p_sums, q24, q33, edge_loc, diag_loc = self.compute_pat_features(pl_in, qat=qat)
        pat_tot = p_sums.sum(dim=1)

        ph = glob24[:, 1]
        ph2 = ph * ph
        mob_diff = glob24[:, 5]

        pl_flat = pl_in.reshape(B, -1, 64)
        if self.use_flip2:
            c14 = pl_flat[:, 10:11] * (1.0 / 16.0)
            c15 = pl_flat[:, 11:12] * (1.0 / 16.0)
        else:
            c14 = ph.view(B, 1, 1).expand(B, 1, 64)
            c15 = mob_diff.view(B, 1, 1).expand(B, 1, 64)

        x16 = torch.cat([
            pl_flat[:, :8],
            pl_flat[:, 8:10] * 0.125,
            q24[:, self.sq_q].unsqueeze(1),
            q33[:, self.sq_q].unsqueeze(1),
            edge_loc.unsqueeze(1),
            diag_loc.unsqueeze(1),
            c14,
            c15,
        ], dim=1).transpose(1, 2).contiguous()  # [B, 64, 16]

        # Stem 16 -> 32 (Pure 2D GEMM!)
        sw = q115_ste(self.stem_w, qat)
        x = F.linear(x16, sw)  # [B, 64, 32]
        x = x + pat_tot.view(B, 1, 1) * q115_ste(self.stem_pat_g, qat).view(1, 1, M5_C)
        x = x + q115_ste(self.stem_pos_b, qat)[self.orbit_flat].unsqueeze(0)
        sph = q115_ste(self.stem_ph_w, qat)
        x = F.relu(x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).unsqueeze(1))

        # Shared Exact D4 Spatial Matrices
        S_full, U, V = self.materialize_spatial(qat=qat)
        for blk in self.blocks:
            x = blk(x, ph, ph2, S_full, U, V, qat=qat)

        x = x * torch.rsqrt(x.pow(2).mean(dim=2, keepdim=True) + 1e-5) * q115_ste(self.final_rms_g, qat).view(1, 1, M5_C)

        # Policy Head 32 -> 32 -> 1 (Pure 2D GEMM!)
        pw1 = q115_ste(self.pol_w1, qat)
        p1 = F.linear(x, pw1)  # [B, 64, 32]
        p1 = p1 + q115_ste(self.pol_pos_b1, qat)[self.orbit_flat].unsqueeze(0)
        p1 = F.relu(p1 + (ph.unsqueeze(1) * q115_ste(self.pol_ph_w1, qat)).unsqueeze(1))
        pol_logits = F.linear(p1, q115_ste(self.pol_w2, qat).view(1, M5_POL_H), q115_ste(self.pol_b2, qat)).squeeze(-1)

        # Compact WMMA-aligned Value Head (96 -> 16 -> 4+4)
        gl21 = glob24[:, self.glob21_idx]
        vin = torch.cat([
            x.mean(dim=1),
            (x * self.edge_mask_flat.transpose(1, 2)).sum(dim=1) * (1.0 / 28.0),
            gl21,
            p_sums,
            q24.amax(dim=1, keepdim=True),
            q24.amin(dim=1, keepdim=True),
            q33.amax(dim=1, keepdim=True),
            q33.amin(dim=1, keepdim=True),
        ], dim=1)  # [B, 96]
        vh = F.relu(F.linear(vin, q115_ste(self.val_w1, qat), q115_ste(self.val_b1, qat)))
        vb = F.linear(vh, q115_ste(self.val_w2, qat), q115_ste(self.val_b2, qat)) + F.linear(p_sums, q115_ste(self.val_skip, qat))
        wb = F.linear(vh, q115_ste(self.win_w2, qat), q115_ste(self.win_b2, qat))
        pbw = phase_buckets_4(empties)
        return 64.0 * torch.tanh((vb * pbw).sum(1)), (wb * pbw).sum(1), pol_logits

    def export_q115_bin(self, path: str, ols_w: np.ndarray = None) -> int:
        S_full, U, V = self.materialize_spatial(qat=False)
        tensors = [
            self.pat_c33, self.pat_c24, self.pat_edge, self.pat_diag8,
            self.pat_row2, self.pat_row3, self.pat_diag7,
            self.stem_w, self.stem_pat_g, self.stem_pos_b, self.stem_ph_w,
            S_full,
        ]
        if self.arch == "osr5b":
            tensors.extend([U, V])
        for blk in self.blocks:
            tensors.extend([
                blk.rms_g, blk.g_self, blk.g_sp, blk.sp_b, blk.ph_w,
                blk.pw1_w, blk.pw1_b, blk.pw2_w, blk.pw2_b,
            ])
        tensors.extend([
            self.final_rms_g,
            self.pol_w1, self.pol_pos_b1, self.pol_ph_w1, self.pol_w2, self.pol_b2,
            self.val_skip, self.val_w1, self.val_b1, self.val_w2, self.val_b2, self.win_w2, self.win_b2,
        ])

        scales, payload = [], []
        for idx, t in enumerate(tensors):
            q, s = quantize_tensor_q115(t)
            scales.append(s)
            payload.append(q)
            # Pad pol_b2 (1 int16) with 7 zeros so val_skip/val_w1 stay aligned
            if t is self.pol_b2:
                payload.append(np.zeros(7, dtype=np.int16))

        n_scales = len(scales)
        assert n_scales <= 52, f"Too many scales ({n_scales}) for header!"
        header = np.zeros(SZ5_HEADER, dtype=np.int16)
        magic = MODEL_MAGIC_V5A if self.arch == "osr5a" else MODEL_MAGIC_V5B
        header[0]  = np.int16(magic & 0xFFFF)
        header[1]  = np.int16((magic >> 16) & 0xFFFF)
        header[2]  = np.int16(MODEL_VERSION_V5)
        raw_i16 = SZ5_HEADER + sum(p.size for p in payload)
        tot_i16 = ((raw_i16 + 7) // 8) * 8
        header[3]  = np.int16(tot_i16)
        header[4]  = np.int16(M5_C_IN)
        header[5]  = np.int16(M5_C)
        header[6]  = np.int16(M5_BLOCKS)
        header[7]  = np.int16(self.pw_h)
        header[8]  = np.int16(M5_POL_H)
        header[9]  = np.int16(M5_VAL_H)
        header[10] = np.int16(n_scales)
        header[11] = np.int16(1 if self.use_flip2 else 0)
        for i, sc in enumerate(scales):
            header[12 + i] = np.int16(sc)
        if ols_w is not None:
            header[68] = np.int16(0x4F4C)
            header[69:76] = np.asarray(ols_w, dtype=np.float16).view(np.int16)

        full = np.concatenate([header] + payload)
        assert full.size == raw_i16
        full_padded = np.concatenate([full, np.zeros(tot_i16 - raw_i16, dtype=np.int16)])
        raw_bytes = full_padded.astype("<i2").tobytes()
        assert len(raw_bytes) <= 65331, f"Model {len(raw_bytes)} B > 65,331 B cap!"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(raw_bytes)
        return len(raw_bytes)


@torch.no_grad()
def prep_gpu_v5(raw: dict, device: torch.device, masks, need_flip2: bool = False, chunk: int = 16384):
    N = raw["P"].shape[0]
    C_raw = 12 if need_flip2 else 10
    pl_all = torch.empty((N, C_raw, 8, 8), dtype=torch.int8, device=device)
    gl_all = torch.empty((N, 24), dtype=torch.float32, device=device)
    em_all = torch.empty((N,), dtype=torch.float32, device=device)
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        P = unpack_u64_to_8x8(raw["P"][i:j].to(device))
        O = unpack_u64_to_8x8(raw["O"][i:j].to(device))
        pl8, gl16, em = extract_features(P, O)
        adj_p, adj_o = compute_adj_counts(P, O)
        pl_all[i:j, :8] = pl8.to(torch.int8)
        pl_all[i:j, 8]  = adj_p.to(torch.int8)
        pl_all[i:j, 9]  = adj_o.to(torch.int8)
        if need_flip2:
            fp_cnt, _, _ = compute_flip_planes_v4(P, O, pl8[:, 6])
            fo_cnt, _, _ = compute_flip_planes_v4(O, P, pl8[:, 5])
            pl_all[i:j, 10] = fp_cnt.to(torch.int8)
            pl_all[i:j, 11] = fo_cnt.to(torch.int8)
        gl_all[i:j] = compute_glob24(pl8, gl16, masks)
        em_all[i:j] = em
    return {
        "planes": pl_all, "glob": gl_all, "empties": em_all,
        "move": raw["move"].to(device), "value": raw["value"].to(device), "N": N
    }


@torch.no_grad()
def get_or_build_v4_teacher_tta(teacher_pt: str, cache_pt: str, raw_tr_list, raw_va18, device, masks, n_tta=8, bs=8192):
    if os.path.exists(cache_pt):
        t0 = time.time()
        c = torch.load(cache_pt, map_location=device, weights_only=True)
        print(f"[teacher-v4] Loaded cached {n_tta}x D4-TTA from {cache_pt} in {time.time()-t0:.2f}s", flush=True)
        return c["tr_v"], c["tr_w"], c["tr_p"]

    t0 = time.time()
    teacher = OthelloSuperAxialV4().to(device)
    ckpt = torch.load(teacher_pt, map_location=device, weights_only=False)
    teacher.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    teacher.eval()

    def run_raw_list(rlist):
        P_all = torch.cat([r["P"] for r in rlist], dim=0)
        O_all = torch.cat([r["O"] for r in rlist], dim=0)
        N = P_all.shape[0]
        tv = torch.zeros(N, dtype=torch.float16, device=device)
        tw = torch.zeros(N, dtype=torch.float16, device=device)
        tp = torch.zeros((N, 8, 8), dtype=torch.float16, device=device)
        inv_k = 1.0 / n_tta
        for s in range(0, N, bs):
            e = min(N, s + bs)
            P = unpack_u64_to_8x8(P_all[s:e].to(device))
            O = unpack_u64_to_8x8(O_all[s:e].to(device))
            pl8, gl16, em = extract_features(P, O)
            fp_c, fp_e, fp_f = compute_flip_planes_v4(P, O, pl8[:, 6])
            fo_c, fo_e, fo_f = compute_flip_planes_v4(O, P, pl8[:, 5])
            pl14 = torch.cat([pl8, fp_c[:, None], fp_e[:, None], fo_c[:, None], fo_e[:, None], fp_f[:, None], fo_f[:, None]], dim=1)
            gl24 = compute_glob24(pl8, gl16, masks)
            va = torch.zeros(e - s, device=device)
            wa = torch.zeros(e - s, device=device)
            pa = torch.zeros((e - s, 8, 8), device=device)
            for sym in range(n_tta):
                pv, pw, pp = teacher(apply_d4_planes(pl14, sym), gl24, em, qat=True)
                va += pv; wa += pw; pa += invert_d4_planes(pp.view(-1, 8, 8), sym)
            tv[s:e] = (va * inv_k).half(); tw[s:e] = (wa * inv_k).half(); tp[s:e] = (pa * inv_k).half()
        return tv, tw, tp

    vv, vw, vp = run_raw_list([raw_va18])
    va_y = raw_va18["value"].to(device)
    va_m = raw_va18["move"].to(device)
    P_v = unpack_u64_to_8x8(raw_va18["P"].to(device))
    O_v = unpack_u64_to_8x8(raw_va18["O"].to(device))
    pl8_v, _, _ = extract_features(P_v, O_v)
    lm = pl8_v[:, 3].reshape(-1, 64) > 0.5
    t1 = float((vp.float().reshape(-1, 64).masked_fill(~lm, -1e9).argmax(1) == va_m).float().mean()) * 100.0
    nz = va_y != 0
    wacc = float(((vw.float()[nz] > 0) == (va_y[nz] > 0)).float().mean()) * 100.0
    rmse = math.sqrt(float((vv.float() - va_y).pow(2).mean()))
    print(f"[teacher-v4] {n_tta}x D4-TTA val_d18: RMSE={rmse:.3f}, Win={wacc:.2f}%, Top-1={t1:.2f}%", flush=True)

    tr_v, tr_w, tr_p = run_raw_list(raw_tr_list)
    os.makedirs(os.path.dirname(cache_pt) or ".", exist_ok=True)
    torch.save({"tr_v": tr_v.cpu(), "tr_w": tr_w.cpu(), "tr_p": tr_p.cpu()}, cache_pt)
    del teacher
    torch.cuda.empty_cache()
    print(f"[teacher-v4] Built & cached {n_tta}x D4-TTA for {tr_v.shape[0]:,} pos in {time.time()-t0:.1f}s -> {cache_pt}", flush=True)
    return tr_v, tr_w, tr_p


@torch.no_grad()
def evaluate_v5(model: OthelloHyperWMMAV5, va: dict, bs: int = 8192):
    model.eval()
    sq_e = abs_e = pol_ce = mid_sq = 0.0
    t1 = t3 = wc = wt_n = mid_n = 0
    for s in range(0, va["N"], bs):
        e = min(va["N"], s + bs)
        pl, em = va["planes"][s:e].float(), va["empties"][s:e]
        pred, win_l, logits = model(pl, va["glob"][s:e], em, qat=True)
        yv, mv = va["value"][s:e], va["move"][s:e]
        diff = pred - yv
        sq_e += float(diff.pow(2).sum()); abs_e += float(diff.abs().sum())
        mid = (em >= 14) & (em <= 44)
        if mid.any(): mid_sq += float(diff[mid].pow(2).sum()); mid_n += int(mid.sum())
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
        "mae": abs_e / Nv, "win_acc": 100.0 * wc / max(1, wt_n),
        "pol_ce": pol_ce / Nv, "pol_top1": 100.0 * t1 / Nv, "pol_top3": 100.0 * t3 / Nv,
    }


@torch.no_grad()
def fit_ols_endgame_weights_v5(model: OthelloHyperWMMAV5, tr: dict, bs: int = 16384) -> np.ndarray:
    model.eval()
    eg = tr["empties"] <= 24
    pl = tr["planes"][eg]; yv = tr["value"][eg]
    ps_list = []
    for s in range(0, pl.shape[0], bs):
        p_sums, _, _, _, _ = model.compute_pat_features(pl[s:s+bs].float(), qat=True)
        ps_list.append(p_sums.cpu())
    PS = torch.cat(ps_list, dim=0)
    w = torch.linalg.lstsq(PS, yv.cpu()).solution.numpy().astype(np.float32)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, default="osr5a", choices=["osr5a", "osr5b"])
    ap.add_argument("--flip2", action="store_true")
    ap.add_argument("--d12-data", type=str, default="data/corpus_d12.bin")
    ap.add_argument("--d18-data", type=str, default="data/corpus_d18.bin")
    ap.add_argument("--d20-data", type=str, default="data/corpus_d20.bin")
    ap.add_argument("--val-d12",  type=str, default="data/val_corpus.bin")
    ap.add_argument("--val-d18",  type=str, default="data/val_d18.bin")
    ap.add_argument("--teacher-pt", type=str, default="artifacts/othello_v4_64kb_q115.pt")
    ap.add_argument("--teacher-cache", type=str, default="artifacts/v5/teacher_v4_tta8.pt")
    ap.add_argument("--out-dir", type=str, default="artifacts/v5")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1.4e-2)
    ap.add_argument("--min-lr", type=float, default=1.5e-4)
    ap.add_argument("--max-minutes", type=float, default=3.8)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tag = args.tag or (args.arch + ("_flip2" if args.flip2 else ""))
    t_start = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    masks = build_extra_global_masks(device)

    raw_d12, raw_d18, raw_d20 = load_corpus(args.d12_data), load_corpus(args.d18_data), load_corpus(args.d20_data)
    raw_v12, raw_v18 = load_corpus(args.val_d12), load_corpus(args.val_d18)

    t_val, t_win, t_pol = get_or_build_v4_teacher_tta(
        args.teacher_pt, args.teacher_cache, [raw_d12, raw_d18, raw_d20], raw_v18, device, masks
    )

    t_prep0 = time.time()
    d12 = prep_gpu_v5(raw_d12, device, masks, need_flip2=args.flip2)
    d18 = prep_gpu_v5(raw_d18, device, masks, need_flip2=args.flip2)
    d20 = prep_gpu_v5(raw_d20, device, masks, need_flip2=args.flip2)
    va12 = prep_gpu_v5(raw_v12, device, masks, need_flip2=args.flip2)
    va18 = prep_gpu_v5(raw_v18, device, masks, need_flip2=args.flip2)

    tr = {
        "planes":  torch.cat([d12["planes"],  d18["planes"],  d20["planes"]],  dim=0),
        "glob":    torch.cat([d12["glob"],    d18["glob"],    d20["glob"]],    dim=0),
        "empties": torch.cat([d12["empties"], d18["empties"], d20["empties"]], dim=0),
        "move":    torch.cat([d12["move"],    d18["move"],    d20["move"]],    dim=0),
        "value":   torch.cat([d12["value"],   d18["value"],   d20["value"]],   dim=0),
        "weight":  torch.cat([
            torch.ones(d12["N"], device=device),
            torch.full((d18["N"],), 2.5, device=device),
            torch.full((d20["N"],), 4.0, device=device),
        ], dim=0),
        "t_val_w": torch.cat([
            torch.full((d12["N"],), 0.28, device=device),
            torch.full((d18["N"],), 0.16, device=device),
            torch.full((d20["N"],), 0.10, device=device),
        ], dim=0),
        "N": d12["N"] + d18["N"] + d20["N"],
    }
    print(f"[train-v5:{tag}] Prepped {tr['N']:,} pos in {time.time()-t_prep0:.1f}s | batch={args.batch_size}", flush=True)

    model = OthelloHyperWMMAV5(arch=args.arch, use_flip2=args.flip2).to(device)
    tmp_bin = os.path.join(args.out_dir, f"{tag}_check.bin")
    nbytes = model.export_q115_bin(tmp_bin)
    os.remove(tmp_bin)
    print(f"[train-v5:{tag}] Verified Q1.15 binary size = {nbytes:,} B ({nbytes/1024:.3f} KB <= 63.80 KB)", flush=True)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = 0.996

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
        warmup = min(150, max(20, total_steps // 20))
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
            print(f"[train-v5:{tag}] Hit max_minutes={args.max_minutes:.1f}m at epoch {epoch}.", flush=True)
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
                pred_v, win_l, pol_l = train_fn(pl, gl, em, qat=use_qat)
            pred_v, win_l, pol_l = pred_v.float(), win_l.float(), pol_l.float()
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
            loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * ws * 0.22).mean()
            log_p_s = F.log_softmax(ml / T_kl, dim=1)
            p_t = F.softmax(tp_m / T_kl, dim=1)
            kl = torch.where(legal_m, p_t * (torch.log(p_t.clamp_min(1e-8)) - log_p_s), torch.zeros_like(p_t)).sum(dim=1)
            loss_kd_p = (kl * (T_kl * T_kl) * ws).mean()
            loss = loss_v + loss_kd_v + 1.15 * loss_w + loss_kd_w + 0.65 * loss_p + 0.60 * loss_kd_p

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
            m18 = evaluate_v5(ema_model, va18)
            comp = 0.65 * m18["rmse"] + 0.35 * m18["mid_rmse"] + 0.45 * m18["pol_ce"]
            mark = ""
            if epoch >= 12 and comp < best_score:
                best_score = comp
                best_state = copy.deepcopy(ema_model.state_dict())
                mark = " *BEST*"
            print(
                f"ep={epoch:3d} ({(time.time()-t_loop)/60:.2f}m) | "
                f"val_d18: RMSE={m18['rmse']:.3f} mid={m18['mid_rmse']:.3f} "
                f"Win={m18['win_acc']:.2f}% CE={m18['pol_ce']:.3f} Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}%{mark}",
                flush=True
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    m18 = evaluate_v5(ema_model, va18)
    m12 = evaluate_v5(ema_model, va12)
    ols_w = fit_ols_endgame_weights_v5(ema_model, tr)
    out_bin = os.path.join(args.out_dir, f"{tag}_q115.bin")
    out_pt  = os.path.join(args.out_dir, f"{tag}_q115.pt")
    nbytes = ema_model.export_q115_bin(out_bin, ols_w=ols_w)
    torch.save({"model": ema_model.state_dict(), "arch": args.arch, "flip2": args.flip2, "ols_w": ols_w, "val_d18": m18}, out_pt)
    train_min = (time.time() - t_loop) / 60.0
    print(
        f"[DONE:{tag}] train_min={train_min:.2f}m total_min={(time.time()-t_start)/60:.2f}m | "
        f"bytes={nbytes:,} ({nbytes/1024:.3f} KB <= 63.80 KB) | "
        f"val_d18: RMSE={m18['rmse']:.3f} mid={m18['mid_rmse']:.3f} Win={m18['win_acc']:.2f}% "
        f"Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}% | "
        f"val_d12: RMSE={m12['rmse']:.3f} Top1={m12['pol_top1']:.2f}% | saved={out_bin}",
        flush=True
    )


if __name__ == "__main__":
    main()
