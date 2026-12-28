#!/usr/bin/env python3
"""
QAT (Q1.15 int16) Trainer & Binary Exporter for OthelloPatternHybrid-v2 (OSR2)
- Exact 64,368-byte (62.859 KB <= 63.80 KB / 65,331 B) Q1.15 binary matching
  src/v2/model_spec_v2.hpp & src/v2/eval_lds_v2.hip (Persistent RDNA4 LDS kernel).
- Trains on combined corpus_d12.bin (452,299 pos) + corpus_d18.bin (144,499 pos, 2.5x weight)
  with exact 8x D4 dihedral symmetry augmentation, EMA, bf16 autocast conv acceleration,
  and unbiased dual Value + WinProb + Policy losses!
- Exports artifacts/othello_v2_64kb_q115.bin and verifies Python-vs-HIP bit-parity < 5e-4!
"""

import argparse
import copy
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "src")
from train_q115 import (
    unpack_u64_to_8x8, extract_features, build_d4_orbit_map,
    build_diag_matrices, build_edge_mask, q115_ste, quantize_tensor_q115
)

MODEL_MAGIC_V2   = 0x3252534F  # "OSR2"
MODEL_VERSION_V2 = 2
M2_C_IN   = 8
M2_C      = 28
M2_BLOCKS = 4
M2_PW_H   = 56
M2_POL_H  = 16
M2_VAL_H  = 48
M2_ORBITS = 10
M2_PAT_FAMS = 5
M2_VAL_IN = 3 * M2_C + 16 + M2_PAT_FAMS + 2  # 107
M2_SCALES = 54
SZ2_HEADER = 72
MODEL2_RAW_I16 = 32177
MODEL2_TOTAL_I16 = 32184
MODEL2_TOTAL_BYTES = MODEL2_TOTAL_I16 * 2  # 64,368 bytes (62.859 KB <= 65,331 B)

# Exact 22 pattern instance square indices matching PAT_SQS[22][8] in model_spec_v2.hpp!
PAT_SQS_22 = [
    # P0: Corner 2x4 (8)
    [ 0,  1,  2,  3,  8,  9, 10, 11],
    [ 7,  6,  5,  4, 15, 14, 13, 12],
    [56, 57, 58, 59, 48, 49, 50, 51],
    [63, 62, 61, 60, 55, 54, 53, 52],
    [ 0,  8, 16, 24,  1,  9, 17, 25],
    [ 7, 15, 23, 31,  6, 14, 22, 30],
    [56, 48, 40, 32, 57, 49, 41, 33],
    [63, 55, 47, 39, 62, 54, 46, 38],
    # P1: Edge (4)
    [ 0,  1,  2,  3,  4,  5,  6,  7],
    [56, 57, 58, 59, 60, 61, 62, 63],
    [ 0,  8, 16, 24, 32, 40, 48, 56],
    [ 7, 15, 23, 31, 39, 47, 55, 63],
    # P2: Main Diag 8 (2)
    [ 0,  9, 18, 27, 36, 45, 54, 63],
    [ 7, 14, 21, 28, 35, 42, 49, 56],
    # P3: Row/Col 2 (4)
    [ 8,  9, 10, 11, 12, 13, 14, 15],
    [48, 49, 50, 51, 52, 53, 54, 55],
    [ 1,  9, 17, 25, 33, 41, 49, 57],
    [ 6, 14, 22, 30, 38, 46, 54, 62],
    # P4: Sub-diag 7 (4; padded with 0 for fused gather, multiplied by pow=0!)
    [ 1, 10, 19, 28, 37, 46, 55,  0],
    [ 8, 17, 26, 35, 44, 53, 62,  0],
    [ 6, 13, 20, 27, 34, 41, 48,  0],
    [15, 22, 29, 36, 43, 50, 57,  0],
]

# ============================================================================
# Exact Bit-Identical Python Mirror of C++/HIP Pure-ALU Canonicalizers
# ============================================================================
def _swap_trit(t: int) -> int:
    return (3 - t) if t else 0

def _canon_nosym_swap_8(t):
    k = 0
    while k < 8 and t[k] == 0:
        k += 1
    if k == 8:
        return 0, 0
    sign = 1 if t[k] == 1 else -1
    rem = 0
    for i in range(k + 1, 8):
        d = t[i] if sign > 0 else _swap_trit(t[i])
        rem = rem * 3 + d
    off = (1093, 364, 121, 40, 13, 4, 1, 0)[k]
    return off + rem, sign

def _rank_rev_mixed(out_d, in_p):
    n_outer = len(out_d)
    n_inner = len(in_p)
    do_rev = 0
    first_asym = -1
    for i in range(n_outer):
        if out_d[i] != 0:
            first_asym = i
            if out_d[i] == 2:
                do_rev = 1
            break
    if first_asym < 0:
        for i in range(n_inner):
            a, b = in_p[i] // 3, in_p[i] % 3
            if a != b:
                first_asym = n_outer + i
                if a > b:
                    do_rev = 1
                break
    od = [((3 - d) if (do_rev and d != 0) else d) for d in out_d]
    ip = [((p % 3) * 3 + (p // 3) if do_rev else p) for p in in_p]
    pow3 = (1, 3, 9, 27, 81)
    pow9 = (1, 9, 81, 729, 6561)
    if first_asym < 0:
        idx = 0
        for p in ip:
            idx = idx * 3 + (p // 3)
        return idx
    base = pow3[n_inner]
    if first_asym < n_outer:
        for f in range(first_asym):
            base += pow3[n_outer - 1 - f] * pow9[n_inner]
        rem = 0
        for i in range(first_asym + 1, n_outer):
            rem = rem * 3 + od[i]
        for p in ip:
            rem = rem * 9 + p
        return base + rem
    else:
        for f in range(n_outer):
            base += pow3[n_outer - 1 - f] * pow9[n_inner]
        fi = first_asym - n_outer
        for f in range(fi):
            base += pow3[f] * 3 * pow9[n_inner - 1 - f]
        prefix = 0
        for i in range(fi):
            prefix = prefix * 3 + (ip[i] // 3)
        a, b = ip[fi] // 3, ip[fi] % 3
        lt_id = 0 if (a == 0 and b == 1) else (1 if (a == 0 and b == 2) else 2)
        rem = prefix * 3 + lt_id
        for i in range(fi + 1, n_inner):
            rem = rem * 9 + ip[i]
        return base + rem

def _canon_pal_swap_8(t):
    a = [t[0], t[1], t[2], t[3]]
    b = [t[7], t[6], t[5], t[4]]
    k = -1
    is_s = 0
    for i in range(4):
        if a[i] == 0 and b[i] == 0:
            continue
        if (a[i] == 1 and b[i] == 2) or (a[i] == 2 and b[i] == 1):
            continue
        k = i
        is_s = 1 if a[i] == b[i] else 0
        break
    if k < 0:
        return 0, 0
    if not is_s:
        do_rev = 1 if b[k] == 0 else 0
        do_swap = 1 if (a[k] == 2 or b[k] == 2) else 0
        sign = -1 if do_swap else 1
        code = 0
        for i in range(k):
            x = b[i] if do_rev else a[i]
            if do_swap:
                x = _swap_trit(x)
            d = 0 if x == 0 else (1 if x == 1 else 2)
            code = code * 3 + d
        for i in range(k + 1, 4):
            x = b[i] if do_rev else a[i]
            y = a[i] if do_rev else b[i]
            if do_swap:
                x, y = _swap_trit(x), _swap_trit(y)
            code = code * 9 + (x * 3 + y)
        return (0, 729, 972, 1053)[k] + code, sign
    else:
        do_swap = 1 if a[k] == 2 else 0
        sign = -1 if do_swap else 1
        out_d = []
        for i in range(k):
            x = _swap_trit(a[i]) if do_swap else a[i]
            out_d.append(0 if x == 0 else (1 if x == 1 else 2))
        in_p = []
        for i in range(k + 1, 4):
            x = _swap_trit(a[i]) if do_swap else a[i]
            y = _swap_trit(b[i]) if do_swap else b[i]
            in_p.append(x * 3 + y)
        return (1080, 1458, 1584, 1626)[k] + _rank_rev_mixed(out_d, in_p), sign

def _canon_pal_swap_7(t):
    a = [t[0], t[1], t[2]]
    b = [t[6], t[5], t[4]]
    mid = t[3]
    k = -1
    is_s = 0
    for i in range(3):
        if a[i] == 0 and b[i] == 0:
            continue
        if (a[i] == 1 and b[i] == 2) or (a[i] == 2 and b[i] == 1):
            continue
        k = i
        is_s = 1 if a[i] == b[i] else 0
        break
    if k < 0:
        if mid == 0:
            return 0, 0
        do_swap = 1 if mid == 2 else 0
        sign = -1 if do_swap else 1
        out_d = []
        for i in range(3):
            x = _swap_trit(a[i]) if do_swap else a[i]
            out_d.append(0 if x == 0 else (1 if x == 1 else 2))
        return 546 + _rank_rev_mixed(out_d, []), sign
    if not is_s:
        do_rev = 1 if b[k] == 0 else 0
        do_swap = 1 if (a[k] == 2 or b[k] == 2) else 0
        sign = -1 if do_swap else 1
        code = 0
        for i in range(k):
            x = b[i] if do_rev else a[i]
            if do_swap:
                x = _swap_trit(x)
            d = 0 if x == 0 else (1 if x == 1 else 2)
            code = code * 3 + d
        for i in range(k + 1, 3):
            x = b[i] if do_rev else a[i]
            y = a[i] if do_rev else b[i]
            if do_swap:
                x, y = _swap_trit(x), _swap_trit(y)
            code = code * 9 + (x * 3 + y)
        m = _swap_trit(mid) if do_swap else mid
        code = code * 3 + m
        return (0, 243, 324)[k] + code, sign
    else:
        do_swap = 1 if a[k] == 2 else 0
        sign = -1 if do_swap else 1
        out_d = []
        for i in range(k):
            x = _swap_trit(a[i]) if do_swap else a[i]
            out_d.append(0 if x == 0 else (1 if x == 1 else 2))
        in_p = []
        for i in range(k + 1, 3):
            x = _swap_trit(a[i]) if do_swap else a[i]
            y = _swap_trit(b[i]) if do_swap else b[i]
            in_p.append(x * 3 + y)
        m = _swap_trit(mid) if do_swap else mid
        return (351, 486, 531)[k] + _rank_rev_mixed(out_d, in_p) * 3 + m, sign

def build_exact_canon_tables():
    """Returns exact (lut, sign) arrays matching bitboard_v2.hpp to the exact index!"""
    lut_c24 = np.zeros(6561, dtype=np.int64)
    sgn_c24 = np.zeros(6561, dtype=np.float32)
    lut_p8  = np.zeros(6561, dtype=np.int64)
    sgn_p8  = np.zeros(6561, dtype=np.float32)
    for x in range(6561):
        t = [0] * 8
        tmp = x
        for i in range(7, -1, -1):
            t[i] = tmp % 3; tmp //= 3
        i1, s1 = _canon_nosym_swap_8(t)
        lut_c24[x] = (i1 + 1) if s1 != 0 else 0
        sgn_c24[x] = float(s1)
        i2, s2 = _canon_pal_swap_8(t)
        lut_p8[x] = (i2 + 1) if s2 != 0 else 0
        sgn_p8[x] = float(s2)

    lut_p7 = np.zeros(2187, dtype=np.int64)
    sgn_p7 = np.zeros(2187, dtype=np.float32)
    for x in range(2187):
        t = [0] * 7
        tmp = x
        for i in range(6, -1, -1):
            t[i] = tmp % 3; tmp //= 3
        i3, s3 = _canon_pal_swap_7(t)
        lut_p7[x] = (i3 + 1) if s3 != 0 else 0
        sgn_p7[x] = float(s3)

    assert lut_c24.max() == 3280 and lut_p8.max() == 1640 and lut_p7.max() == 560
    return (lut_c24, sgn_c24), (lut_p8, sgn_p8), (lut_p7, sgn_p7)


class AxialBlockV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.rms_g = nn.Parameter(torch.ones(M2_C))
        self.dw_w  = nn.Parameter(torch.randn(M2_C, 9) * (1.0 / 3.0))
        self.ax_w  = nn.Parameter(torch.zeros(5, M2_C))
        self.dw_b  = nn.Parameter(torch.zeros(M2_C))
        self.pw1_w = nn.Parameter(torch.randn(M2_PW_H, M2_C) * math.sqrt(2.0 / M2_C))
        self.pw1_b = nn.Parameter(torch.zeros(M2_PW_H))
        self.pw2_w = nn.Parameter(torch.randn(M2_PW_H, M2_C) * math.sqrt(1.0 / (M2_PW_H * M2_BLOCKS)))
        self.pw2_b = nn.Parameter(torch.zeros(M2_C))

    def forward(self, x, d1_mat, d2_mat, qat=True):
        B = x.shape[0]
        rms_g = q115_ste(self.rms_g, qat)
        dw_w  = q115_ste(self.dw_w, qat)
        ax_w  = q115_ste(self.ax_w, qat)
        dw_b  = q115_ste(self.dw_b, qat)
        pw1_w = q115_ste(self.pw1_w, qat)
        pw1_b = q115_ste(self.pw1_b, qat)
        pw2_w = q115_ste(self.pw2_w, qat)
        pw2_b = q115_ste(self.pw2_b, qat)

        inv_rms = torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5)
        xn = x * inv_rms * rms_g.view(1, M2_C, 1, 1)

        dw = F.conv2d(xn, dw_w.view(M2_C, 1, 3, 3), padding=1, groups=M2_C)
        rs = xn.sum(dim=3, keepdim=True) * 0.125
        cs = xn.sum(dim=2, keepdim=True) * 0.125
        xf = xn.reshape(B, M2_C, 64)
        d1 = torch.matmul(xf, d1_mat).view(B, M2_C, 8, 8) * 0.125
        d2 = torch.matmul(xf, d2_mat).view(B, M2_C, 8, 8) * 0.125
        gs = xn.mean(dim=(2, 3), keepdim=True)

        u = (
            dw
            + rs * ax_w[0].view(1, M2_C, 1, 1)
            + cs * ax_w[1].view(1, M2_C, 1, 1)
            + d1 * ax_w[2].view(1, M2_C, 1, 1)
            + d2 * ax_w[3].view(1, M2_C, 1, 1)
            + gs * ax_w[4].view(1, M2_C, 1, 1)
            + dw_b.view(1, M2_C, 1, 1)
        )
        h = F.relu(F.conv2d(u, pw1_w.view(M2_PW_H, M2_C, 1, 1), pw1_b))
        out = F.conv2d(h, pw2_w.t().contiguous().view(M2_C, M2_PW_H, 1, 1), pw2_b)
        return x + out


class OthelloPatternHybridV2(nn.Module):
    def __init__(self):
        super().__init__()
        # 5 D4+ColorSwap Pattern Tables (exact order matching model_spec_v2.hpp)
        self.pat_c24   = nn.Parameter(torch.randn(3280) * 0.02)
        self.pat_edge  = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_diag8 = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_row2  = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_diag7 = nn.Parameter(torch.randn(560)  * 0.02)

        # Stem
        self.stem_w     = nn.Parameter(torch.randn(M2_C, M2_C_IN, 9) * math.sqrt(2.0 / (M2_C_IN * 9)))
        self.stem_pat_w = nn.Parameter(torch.randn(M2_C, 2) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(M2_ORBITS, M2_C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, M2_C))

        # 4 Axial-Spatial Residual Blocks
        self.blocks = nn.ModuleList([AxialBlockV2() for _ in range(M2_BLOCKS)])
        self.final_rms_g = nn.Parameter(torch.ones(M2_C))

        # Policy Head
        self.pol_w1     = nn.Parameter(torch.randn(M2_POL_H, M2_C) * math.sqrt(2.0 / M2_C))
        self.pol_pos_b1 = nn.Parameter(torch.zeros(M2_ORBITS, M2_POL_H))
        self.pol_ph_w1  = nn.Parameter(torch.zeros(M2_POL_H))
        self.pol_w2     = nn.Parameter(torch.randn(M2_POL_H) * math.sqrt(1.0 / M2_POL_H))
        self.pol_b2     = nn.Parameter(torch.zeros(1))

        # Dual Value + WinProb Head + Direct Pattern Skip
        self.val_skip = nn.Parameter(torch.zeros(4, M2_PAT_FAMS))
        self.val_w1   = nn.Parameter(torch.randn(M2_VAL_H, M2_VAL_IN) * math.sqrt(2.0 / M2_VAL_IN))
        self.val_b1   = nn.Parameter(torch.zeros(M2_VAL_H))
        self.val_w2   = nn.Parameter(torch.randn(4, M2_VAL_H) * math.sqrt(1.0 / M2_VAL_H))
        self.val_b2   = nn.Parameter(torch.zeros(4))
        self.win_w2   = nn.Parameter(torch.randn(4, M2_VAL_H) * math.sqrt(1.0 / M2_VAL_H))
        self.win_b2   = nn.Parameter(torch.zeros(4))

        # Exact canonicalization buffers
        (lc, sc), (lp8, sp8), (lp7, sp7) = build_exact_canon_tables()
        self.register_buffer("lut_c24", torch.from_numpy(lc))
        self.register_buffer("sgn_c24", torch.from_numpy(sc))
        self.register_buffer("lut_p8",  torch.from_numpy(lp8))
        self.register_buffer("sgn_p8",  torch.from_numpy(sp8))
        self.register_buffer("lut_p7",  torch.from_numpy(lp7))
        self.register_buffer("sgn_p7",  torch.from_numpy(sp7))

        # Fused [22, 8] square indices + [22, 8] base-3 powers (0 on 8th slot of Diag7!)
        self.register_buffer("pat_sqs", torch.tensor(PAT_SQS_22, dtype=torch.long))
        pows8 = [3**(7-k) for k in range(8)]
        pows7 = [3**(6-k) for k in range(7)] + [0]
        pows_all = [pows8] * 18 + [pows7] * 4
        self.register_buffer("pat_pows", torch.tensor(pows_all, dtype=torch.long))

        sq_q = [((sq // 8 >= 4) * 2 + (sq % 8 >= 4)) for sq in range(64)]
        self.register_buffer("sq_q", torch.tensor(sq_q, dtype=torch.long))

        self.register_buffer("orbit_map", build_d4_orbit_map())
        d1, d2 = build_diag_matrices()
        self.register_buffer("d1_mat", d1)
        self.register_buffer("d2_mat", d2)
        self.register_buffer("edge_mask", build_edge_mask().view(1, 1, 8, 8))

    def ordered_tensors(self):
        ts = [
            self.pat_c24, self.pat_edge, self.pat_diag8, self.pat_row2, self.pat_diag7,
            self.stem_w, self.stem_pat_w, self.stem_pos_b, self.stem_ph_w,
        ]
        for blk in self.blocks:
            ts.extend([
                blk.rms_g, blk.dw_w, blk.ax_w, blk.dw_b,
                blk.pw1_w, blk.pw1_b, blk.pw2_w, blk.pw2_b,
            ])
        ts.extend([
            self.final_rms_g,
            self.pol_w1, self.pol_pos_b1, self.pol_ph_w1, self.pol_w2, self.pol_b2,
            self.val_skip, self.val_w1, self.val_b1, self.val_w2, self.val_b2,
            self.win_w2, self.win_b2,
        ])
        assert len(ts) == M2_SCALES
        return ts

    def forward(self, planes, glob, empties, qat=True, use_bf16=False):
        B = planes.shape[0]
        # 1) Fused 22-pattern lookup in fp32
        trits = (planes[:, 0].reshape(B, 64).long() + 2 * planes[:, 1].reshape(B, 64).long())
        raw_all = (trits[:, self.pat_sqs] * self.pat_pows.unsqueeze(0)).sum(dim=-1)  # [B, 22]

        z1 = torch.zeros(1, device=planes.device, dtype=torch.float32)
        t_c24   = torch.cat([z1, q115_ste(self.pat_c24, qat)])
        t_edge  = torch.cat([z1, q115_ste(self.pat_edge, qat)])
        t_diag8 = torch.cat([z1, q115_ste(self.pat_diag8, qat)])
        t_row2  = torch.cat([z1, q115_ste(self.pat_row2, qat)])
        t_diag7 = torch.cat([z1, q115_ste(self.pat_diag7, qat)])

        r0 = raw_all[:, 0:8]
        v_c24 = t_c24[self.lut_c24[r0]] * self.sgn_c24[r0]  # [B, 8]
        r1 = raw_all[:, 8:12]
        v_edge = t_edge[self.lut_p8[r1]] * self.sgn_p8[r1]
        r2 = raw_all[:, 12:14]
        v_diag8 = t_diag8[self.lut_p8[r2]] * self.sgn_p8[r2]
        r3 = raw_all[:, 14:18]
        v_row2 = t_row2[self.lut_p8[r3]] * self.sgn_p8[r3]
        r4 = raw_all[:, 18:22]
        v_diag7 = t_diag7[self.lut_p7[r4]] * self.sgn_p7[r4]

        q_sum = v_c24[:, 0:4] + v_c24[:, 4:8]  # [B, 4]
        pat_sums = torch.stack([
            q_sum.sum(dim=1),
            v_edge.sum(dim=1),
            v_diag8.sum(dim=1),
            v_row2.sum(dim=1),
            v_diag7.sum(dim=1),
        ], dim=1)  # [B, 5]
        c_max = q_sum.amax(dim=1, keepdim=True)
        c_min = q_sum.amin(dim=1, keepdim=True)

        # Local corner 2x4 channels [B, 2, 8, 8]
        loc_c = torch.stack([v_c24[:, self.sq_q], v_c24[:, self.sq_q + 4]], dim=1).view(B, 2, 8, 8)
        phase = glob[:, 1]
        phase2 = phase * phase

        # 2) Spatial Backbone + Policy (optional bf16 autocast during training for 2x speed!)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            stem_w     = q115_ste(self.stem_w, qat)
            stem_pat_w = q115_ste(self.stem_pat_w, qat)
            stem_pos_b = q115_ste(self.stem_pos_b, qat)
            stem_ph_w  = q115_ste(self.stem_ph_w, qat)

            x = F.conv2d(planes, stem_w.view(M2_C, M2_C_IN, 3, 3), padding=1)
            x = x + F.conv2d(loc_c, stem_pat_w.view(M2_C, 2, 1, 1))
            x = x + stem_pos_b[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
            x = x + (phase.unsqueeze(1) * stem_ph_w[0] + phase2.unsqueeze(1) * stem_ph_w[1]).unsqueeze(-1).unsqueeze(-1)

            for blk in self.blocks:
                x = blk(x, self.d1_mat, self.d2_mat, qat=qat)

            inv_rms = torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5)
            x = x * inv_rms * q115_ste(self.final_rms_g, qat).view(1, M2_C, 1, 1)

            ph = F.conv2d(x, q115_ste(self.pol_w1, qat).view(M2_POL_H, M2_C, 1, 1))
            ph = ph + q115_ste(self.pol_pos_b1, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
            ph = ph + (phase.unsqueeze(1) * q115_ste(self.pol_ph_w1, qat)).unsqueeze(-1).unsqueeze(-1)
            pol_logits = F.conv2d(F.relu(ph), q115_ste(self.pol_w2, qat).view(1, M2_POL_H, 1, 1), q115_ste(self.pol_b2, qat)).view(B, 64)

        x_f = x.float()
        pol_logits = pol_logits.float()

        # 3) Dual Value + WinProb Head (exact fp32)
        g_all  = x_f.mean(dim=(2, 3))
        g_edge = (x_f * self.edge_mask).sum(dim=(2, 3)) / 28.0
        g_max  = x_f.amax(dim=(2, 3))
        vin = torch.cat([g_all, g_edge, g_max, glob, pat_sums, c_max, c_min], dim=1)

        vh = F.relu(F.linear(vin, q115_ste(self.val_w1, qat), q115_ste(self.val_b1, qat)))
        vb = F.linear(vh, q115_ste(self.val_w2, qat), q115_ste(self.val_b2, qat)) \
           + F.linear(pat_sums, q115_ste(self.val_skip, qat))
        wb = F.linear(vh, q115_ste(self.win_w2, qat), q115_ste(self.win_b2, qat))

        t = ((52.0 - empties) / 16.0).clamp(0.0, 3.0)
        idx = t.floor().to(torch.long).clamp(0, 2)
        frac = t - idx.to(torch.float32)
        is_top = t >= 3.0
        pbw = torch.zeros((B, 4), device=planes.device, dtype=torch.float32)
        pbw.scatter_(1, idx.unsqueeze(1), torch.where(is_top, torch.zeros_like(frac), 1.0 - frac).unsqueeze(1))
        pbw.scatter_add_(1, (idx + 1).unsqueeze(1), torch.where(is_top, torch.zeros_like(frac), frac).unsqueeze(1))
        pbw[:, 3] = torch.where(is_top, torch.ones_like(frac), pbw[:, 3])

        raw_v = (vb * pbw).sum(dim=1)
        win_logit = (wb * pbw).sum(dim=1)
        val_disc = 64.0 * torch.tanh(raw_v)
        return val_disc, win_logit, pol_logits

    def export_q115_binary(self, out_path: str):
        ts = self.ordered_tensors()
        q_chunks = []
        scale_bits = []
        for t in ts:
            q, sb = quantize_tensor_q115(t)
            q_chunks.append(q)
            scale_bits.append(sb)

        header = np.zeros(SZ2_HEADER, dtype=np.int16)
        header[0] = np.uint16(MODEL_MAGIC_V2 & 0xFFFF).view(np.int16)
        header[1] = np.uint16(MODEL_MAGIC_V2 >> 16).view(np.int16)
        header[2] = MODEL_VERSION_V2
        header[3] = MODEL2_TOTAL_I16
        header[4] = M2_C
        header[5] = M2_BLOCKS
        header[6] = M2_PW_H
        header[7] = M2_POL_H
        header[8] = M2_VAL_H
        header[9] = M2_VAL_IN
        header[10] = M2_SCALES
        for i, sb in enumerate(scale_bits):
            header[11 + i] = np.uint16(sb).view(np.int16)

        body = np.concatenate(q_chunks)
        raw = np.concatenate([header, body])
        assert raw.shape[0] == MODEL2_RAW_I16, f"Expected {MODEL2_RAW_I16}, got {raw.shape[0]}"
        pad = np.zeros(MODEL2_TOTAL_I16 - MODEL2_RAW_I16, dtype=np.int16)
        full = np.concatenate([raw, pad])
        assert full.nbytes == MODEL2_TOTAL_BYTES
        assert full.nbytes <= 65331, f"Model exceeds 63.80 KB: {full.nbytes} B"

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        full.tofile(out_path)
        return full.nbytes


CORPUS_DTYPE = np.dtype([
    ("player_bb", "<u8"), ("opp_bb", "<u8"), ("best_move", "<i1"),
    ("value", "<i1"), ("empties", "<u1"), ("game_result", "<i1"),
    ("num_legal", "<u1"), ("flags", "<u1"), ("game_id", "<u2"),
])

def load_corpus(path: str):
    arr = np.fromfile(path, dtype=CORPUS_DTYPE)
    arr = arr[(arr["best_move"] >= 0) & (arr["best_move"] < 64)]
    return {
        "P": torch.from_numpy(arr["player_bb"].view(np.int64).copy()),
        "O": torch.from_numpy(arr["opp_bb"].view(np.int64).copy()),
        "move": torch.from_numpy(arr["best_move"].astype(np.int64)),
        "value": torch.from_numpy(arr["value"].astype(np.float32)),
        "empties": torch.from_numpy(arr["empties"].astype(np.float32)),
    }

@torch.no_grad()
def prep_gpu(raw: dict, device: torch.device, chunk: int = 8192):
    N = raw["P"].shape[0]
    pl_all = torch.empty((N, 8, 8, 8), dtype=torch.int8, device=device)
    gl_all = torch.empty((N, 16), dtype=torch.float32, device=device)
    em_all = torch.empty((N,), dtype=torch.float32, device=device)
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        P = unpack_u64_to_8x8(raw["P"][i:j].to(device))
        O = unpack_u64_to_8x8(raw["O"][i:j].to(device))
        pl, gl, em = extract_features(P, O)
        pl_all[i:j] = pl.to(torch.int8); gl_all[i:j] = gl; em_all[i:j] = em
    return {
        "planes": pl_all, "glob": gl_all, "empties": em_all,
        "move": raw["move"].to(device), "value": raw["value"].to(device), "N": N
    }

@torch.no_grad()
def evaluate_v2(model: OthelloPatternHybridV2, va: dict, bs: int = 4096):
    model.eval()
    sq_e = abs_e = pol_ce = mid_sq = 0.0
    t1 = t3 = wc = wt_n = mid_n = 0
    for s in range(0, va["N"], bs):
        e = min(va["N"], s + bs)
        pl = va["planes"][s:e].float()
        em = va["empties"][s:e]
        pred, win_l, logits = model(pl, va["glob"][s:e], em, qat=True, use_bf16=False)
        yv = va["value"][s:e]; mv = va["move"][s:e]
        diff = pred - yv
        sq_e += float(diff.pow(2).sum()); abs_e += float(diff.abs().sum())
        mid = (em >= 14) & (em <= 44)
        if mid.any():
            mid_sq += float(diff[mid].pow(2).sum()); mid_n += int(mid.sum())
        lm = pl[:, 3].reshape(-1, 64) > 0.5
        ml = logits.masked_fill(~lm, -1e9)
        pol_ce += float(F.cross_entropy(ml, mv, reduction="sum"))
        t1 += int((ml.argmax(1) == mv).sum())
        t3 += int((ml.topk(3, dim=1).indices == mv.unsqueeze(1)).any(1).sum())
        nz = yv != 0
        wc += int(((win_l[nz] > 0) == (yv[nz] > 0)).sum())
        wt_n += int(nz.sum())
    Nv = va["N"]
    return {
        "rmse": math.sqrt(sq_e / Nv),
        "mid_rmse": math.sqrt(mid_sq / max(1, mid_n)),
        "mae": abs_e / Nv,
        "win_acc": 100.0 * wc / max(1, wt_n),
        "pol_ce": pol_ce / Nv,
        "pol_top1": 100.0 * t1 / Nv,
        "pol_top3": 100.0 * t3 / Nv,
    }

@torch.no_grad()
def verify_hip_parity_v2(model: OthelloPatternHybridV2, bin_path: str, engine_bin: str, raw_val: dict, device: torch.device):
    model.eval()
    N = min(64, raw_val["P"].shape[0])
    P = unpack_u64_to_8x8(raw_val["P"][:N].to(device))
    O = unpack_u64_to_8x8(raw_val["O"][:N].to(device))
    planes, glob, empties = extract_features(P, O)
    pred_disc, win_logit, pol_logits = model(planes, glob, empties, qat=True, use_bf16=False)

    p_np = raw_val["P"][:N].numpy().view(np.uint64)
    o_np = raw_val["O"][:N].numpy().view(np.uint64)
    v_np = pred_disc.cpu().numpy().astype(np.float32)
    w_np = win_logit.cpu().numpy().astype(np.float32)
    pol_np = pol_logits.cpu().numpy().astype(np.float32)

    parity_file = str(Path(bin_path).with_suffix(".parity.bin"))
    with open(parity_file, "wb") as f:
        f.write(struct.pack("<i", N))
        for i in range(N):
            f.write(struct.pack("<QQff", int(p_np[i]), int(o_np[i]), float(v_np[i]), float(w_np[i])))
            f.write(pol_np[i].tobytes())

    res = subprocess.run([engine_bin, "--model", bin_path, "--parity", parity_file], capture_output=True, text=True)
    print(res.stdout.strip(), flush=True)
    if res.returncode != 0:
        print(res.stderr.strip(), flush=True)
        raise RuntimeError(f"HIP v2 parity check failed (rc={res.returncode})")
    try:
        os.remove(parity_file)
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d12-data", type=str, default="data/corpus_d12.bin")
    ap.add_argument("--d18-data", type=str, default="data/corpus_d18.bin")
    ap.add_argument("--val-d12",  type=str, default="data/val_corpus.bin")
    ap.add_argument("--val-d18",  type=str, default="data/val_d18.bin")
    ap.add_argument("--out-bin",  type=str, default="artifacts/othello_v2_64kb_q115.bin")
    ap.add_argument("--save-pt",  type=str, default="artifacts/othello_v2_64kb_q115.pt")
    ap.add_argument("--engine-bin", type=str, default="bin/othello_gpu_v2")
    ap.add_argument("--d18-weight", type=float, default=2.5)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=7.0e-3)
    ap.add_argument("--min-lr", type=float, default=1.5e-4)
    ap.add_argument("--max-minutes", type=float, default=16.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train-v2] Device={device}, target={args.out_bin} ({MODEL2_TOTAL_BYTES} B = {MODEL2_TOTAL_BYTES/1024:.3f} KB <= 63.80 KB)", flush=True)

    raw_d12 = load_corpus(args.d12_data)
    raw_d18 = load_corpus(args.d18_data)
    raw_v12 = load_corpus(args.val_d12)
    raw_v18 = load_corpus(args.val_d18)

    d12 = prep_gpu(raw_d12, device)
    d18 = prep_gpu(raw_d18, device)
    va12 = prep_gpu(raw_v12, device)
    va18 = prep_gpu(raw_v18, device)

    tr = {
        "planes":  torch.cat([d12["planes"],  d18["planes"]],  dim=0),
        "glob":    torch.cat([d12["glob"],    d18["glob"]],    dim=0),
        "empties": torch.cat([d12["empties"], d18["empties"]], dim=0),
        "move":    torch.cat([d12["move"],    d18["move"]],    dim=0),
        "value":   torch.cat([d12["value"],   d18["value"]],   dim=0),
        "weight":  torch.cat([
            torch.ones(d12["N"], device=device),
            torch.full((d18["N"],), args.d18_weight, device=device),
        ], dim=0),
        "N": d12["N"] + d18["N"],
    }
    print(f"[train-v2] Prepped train={tr['N']:,} (d12={d12['N']:,} + d18={d18['N']:,} @ {args.d18_weight}x), "
          f"val_d12={va12['N']:,}, val_d18={va18['N']:,} in {time.time()-t_start:.1f}s", flush=True)

    model = OthelloPatternHybridV2().to(device)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = 0.997

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train-v2] Trainable params={n_params:,} (Q1.15 bin={MODEL2_TOTAL_BYTES:,} B <= 65,331 B)", flush=True)

    pat_params = [p for n, p in model.named_parameters() if n.startswith("pat_")]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("pat_")]
    opt = torch.optim.AdamW([
        {"params": pat_params,   "lr": args.lr * 1.4, "weight_decay": 2.5e-3},
        {"params": other_params, "lr": args.lr,       "weight_decay": 1.5e-4},
    ], betas=(0.9, 0.98))

    N_train = tr["N"]
    steps_per_epoch = max(1, (N_train + args.batch_size - 1) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch

    def lr_lambda(step):
        warmup = min(500, total_steps // 18)
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return (args.min_lr / args.lr) + (1.0 - args.min_lr / args.lr) * cos

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = 1e9
    best_state = None
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        elapsed_min = (time.time() - t_start) / 60.0
        if elapsed_min >= args.max_minutes:
            print(f"[train-v2] Hit max_minutes={args.max_minutes:.1f}m before epoch {epoch}, stopping cleanly.", flush=True)
            break

        model.train()
        perm = torch.randperm(N_train, device=device)
        tr_disc_acc = 0.0
        tr_pol_acc = 0.0
        n_b = 0

        for start in range(0, N_train, args.batch_size):
            idx = perm[start:start + args.batch_size]
            pl = tr["planes"][idx].float()
            gl = tr["glob"][idx]
            em = tr["empties"][idx]
            mv = tr["move"][idx]
            yv = tr["value"][idx]
            ws = tr["weight"][idx]

            # Exact 8x D4 dihedral symmetry augmentation on GPU
            sym = torch.randint(0, 8, (pl.shape[0],), device=device)
            r, c = mv // 8, mv % 8
            mt = (sym & 4) != 0
            mv_f = (sym & 2) != 0
            mh = (sym & 1) != 0
            pl = torch.where(mt[:, None, None, None], pl.transpose(2, 3), pl)
            r, c = torch.where(mt, c, r), torch.where(mt, r, c)
            pl = torch.where(mv_f[:, None, None, None], pl.flip(2), pl)
            r = torch.where(mv_f, 7 - r, r)
            pl = torch.where(mh[:, None, None, None], pl.flip(3), pl)
            c = torch.where(mh, 7 - c, c)
            mv = r * 8 + c

            pred_disc, win_logit, pol_logits = model(pl.contiguous(), gl, em, qat=True, use_bf16=False)

            # Unbiased dual Value + WinProb + masked Policy loss (weighted by d18 importance)
            l_disc = (F.smooth_l1_loss(pred_disc, yv, beta=1.5, reduction="none") * ws).mean()
            wt = torch.where(yv > 0, 1.0, torch.where(yv < 0, 0.0, 0.5))
            l_win = (F.binary_cross_entropy_with_logits(win_logit, wt, reduction="none") * ws).mean()
            legal_mask = pl[:, 3].reshape(-1, 64) > 0.5
            masked_logits = pol_logits.masked_fill(~legal_mask, -1e9)
            l_pol = (F.cross_entropy(masked_logits, mv, reduction="none") * ws).mean()

            loss = l_disc + 1.5 * l_win + 2.2 * l_pol

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            global_step += 1

            with torch.no_grad():
                d = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)

            tr_disc_acc += float(l_disc.item())
            tr_pol_acc += float(l_pol.item())
            n_b += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs or ((time.time() - t_start) / 60.0 >= args.max_minutes - 0.35):
            eval_net = ema_model if epoch >= 10 else model
            m12 = evaluate_v2(eval_net, va12)
            m18 = evaluate_v2(eval_net, va18)
            comp = (0.65 * m18["rmse"] + 0.35 * m12["rmse"]) + 2.2 * (0.65 * m18["pol_ce"] + 0.35 * m12["pol_ce"])
            marker = ""
            if comp < best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
                marker = " *BEST*"
            dt = time.time() - t_start
            print(
                f"Ep {epoch:02d}/{args.epochs} ({dt:5.1f}s) | tr_d={tr_disc_acc/n_b:.3f} tr_p={tr_pol_acc/n_b:.3f} | "
                f"v12: RMSE={m12['rmse']:.3f} win={m12['win_acc']:.1f}% top1={m12['pol_top1']:.1f}% | "
                f"v18: RMSE={m18['rmse']:.3f}(mid={m18['mid_rmse']:.3f}) win={m18['win_acc']:.1f}% CE={m18['pol_ce']:.3f} top1={m18['pol_top1']:.1f}%{marker}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    f12 = evaluate_v2(model, va12)
    f18 = evaluate_v2(model, va18)
    nbytes = model.export_q115_binary(args.out_bin)
    Path(args.save_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.save_pt)

    total_sec = time.time() - t_start
    print(
        f"\n[DONE] Trained in {total_sec:.1f}s ({total_sec/60.0:.2f} min) | "
        f"Exported {args.out_bin} ({nbytes} bytes = {nbytes/1024:.3f} KB <= 63.80 KB)\n"
        f"[VAL-d12] RMSE={f12['rmse']:.3f} (mid={f12['mid_rmse']:.3f}) | MAE={f12['mae']:.3f} | "
        f"WinAcc={f12['win_acc']:.2f}% | Policy Top-1={f12['pol_top1']:.2f}% | Top-3={f12['pol_top3']:.2f}%\n"
        f"[VAL-d18] RMSE={f18['rmse']:.3f} (mid={f18['mid_rmse']:.3f}) | MAE={f18['mae']:.3f} | "
        f"WinAcc={f18['win_acc']:.2f}% | Policy Top-1={f18['pol_top1']:.2f}% | Top-3={f18['pol_top3']:.2f}%",
        flush=True,
    )

    if os.path.exists(args.engine_bin):
        verify_hip_parity_v2(model, args.out_bin, args.engine_bin, raw_v18, device)


if __name__ == "__main__":
    main()
