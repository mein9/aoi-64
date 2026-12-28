#!/usr/bin/env python3
"""
QAT (Q1.15 int16) + 8x-D4-TTA v2-Distilled Trainer & Binary Exporter for
OthelloSuperAxial-v3 (OSR3):
- Exact 64,416-byte (62.906 KB <= 63.80 KB / 65,331 B) Q1.15 binary matching
  src/v3/model_spec_v3.hpp & src/v3/eval_lds_v3.hip!
- 11 Exact-Flip Input Planes + 3 Wide C=32, PW_H=64 Axial-Spatial Blocks (ZERO diag shuffles!)
  + 5 D4+ColorSwap Pattern Tables + glob24 + Dual Value/WinProb + Policy(20) + OLS Endgame Orderer!
- Trains in < 17.5 min on 3-tier combined corpus (666,893 positions: d12@1x + d18@2.5x + d20@3.5x)
  with 8x D4-TTA v2 soft distillation, 8x D4 augmentation, EMA, QAT, and automatic
  Python-vs-HIP Q1.15 bit-parity verification (< 5e-4)!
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
sys.path.insert(0, "src/v2")
from train_q115 import (
    unpack_u64_to_8x8, extract_features, build_d4_orbit_map,
    build_edge_mask, q115_ste, quantize_tensor_q115
)
from train_v2 import (
    load_corpus, OthelloPatternHybridV2, build_exact_canon_tables, PAT_SQS_22
)

MODEL_MAGIC_V3     = 0x3352534F  # "OSR3"
MODEL_VERSION_V3   = 3
M3_C_IN            = 11
M3_C               = 32
M3_BLOCKS          = 3
M3_PW_H            = 64
M3_POL_H           = 20
M3_VAL_H           = 36
M3_ORBITS          = 10
M3_PAT_FAMS        = 5
M3_VAL_IN          = 3 * M3_C + 24 + M3_PAT_FAMS + 2  # 127
M3_SCALES          = 46
SZ3_HEADER         = 72
MODEL3_RAW_I16     = 32205
MODEL3_TOTAL_I16   = 32208
MODEL3_TOTAL_BYTES = MODEL3_TOTAL_I16 * 2  # 64,416 B = 62.906 KB <= 65,331 B


def build_extra_global_masks(device):
    cor = torch.zeros((1, 8, 8), device=device)
    for r, c in [(0, 0), (0, 7), (7, 0), (7, 7)]: cor[0, r, c] = 1.0
    xsq = torch.zeros((1, 8, 8), device=device)
    for r, c in [(1, 1), (1, 6), (6, 1), (6, 6)]: xsq[0, r, c] = 1.0
    csq = torch.zeros((1, 8, 8), device=device)
    for r, c in [(0, 1), (1, 0), (0, 6), (1, 7), (6, 0), (7, 1), (6, 7), (7, 6)]: csq[0, r, c] = 1.0
    edg = build_edge_mask().unsqueeze(0).to(device)
    return cor, xsq, csq, edg


@torch.no_grad()
def compute_glob24(planes8: torch.Tensor, glob16: torch.Tensor, masks):
    cor, xsq, csq, edg = masks
    P, O, lp, lo = planes8[:, 0], planes8[:, 1], planes8[:, 3], planes8[:, 4]
    extra = torch.stack([
        (lp * cor).sum(dim=(1, 2)) * 0.25,
        (lo * cor).sum(dim=(1, 2)) * 0.25,
        (lp * xsq).sum(dim=(1, 2)) * 0.25,
        (lo * xsq).sum(dim=(1, 2)) * 0.25,
        (lp * csq).sum(dim=(1, 2)) * 0.125,
        (lo * csq).sum(dim=(1, 2)) * 0.125,
        (P * edg).sum(dim=(1, 2)) * (1.0 / 28.0),
        (O * edg).sum(dim=(1, 2)) * (1.0 / 28.0),
    ], dim=1)
    return torch.cat([glob16, extra], dim=1)


@torch.no_grad()
def compute_flip_planes(P: torch.Tensor, O: torch.Tensor):
    Pb, Ob = P > 0.5, O > 0.5
    empty = ~(Pb | Ob)
    B, dev = P.shape[0], P.device
    edge = torch.zeros((1, 8, 8), dtype=torch.bool, device=dev)
    edge[:, 0, :] = True; edge[:, 7, :] = True; edge[:, :, 0] = True; edge[:, :, 7] = True
    total_flips = torch.zeros((B, 8, 8), dtype=torch.float32, device=dev)
    edge_flips  = torch.zeros((B, 8, 8), dtype=torch.float32, device=dev)
    for dr, dc in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
        def get_at(t, k):
            rr, cc = dr * k, dc * k
            out = torch.zeros_like(t)
            rs_src, rs_dst = slice(max(0, rr), min(8, 8 + rr)), slice(max(0, -rr), min(8, 8 - rr))
            cs_src, cs_dst = slice(max(0, cc), min(8, 8 + cc)), slice(max(0, -cc), min(8, 8 - cc))
            if rs_src.start < rs_src.stop and cs_src.start < cs_src.stop:
                out[:, rs_dst, cs_dst] = t[:, rs_src, cs_src]
            return out
        run_o = torch.ones_like(Pb)
        run_cnt = torch.zeros((B, 8, 8), dtype=torch.float32, device=dev)
        run_edg = torch.zeros((B, 8, 8), dtype=torch.float32, device=dev)
        for k in range(1, 7):
            is_o, is_p = get_at(Ob, k), get_at(Pb, k)
            if k >= 2:
                hit = empty & run_o & is_p
                total_flips = total_flips + torch.where(hit, run_cnt, torch.zeros_like(run_cnt))
                edge_flips  = edge_flips  + torch.where(hit, run_edg, torch.zeros_like(run_edg))
            run_o = run_o & is_o
            is_e = get_at(edge.expand(B, 8, 8), k)
            run_cnt = run_cnt + run_o.float()
            run_edg = run_edg + (run_o & is_e).float()
        hit7 = empty & run_o & get_at(Pb, 7)
        total_flips = total_flips + torch.where(hit7, run_cnt, torch.zeros_like(run_cnt))
        edge_flips  = edge_flips  + torch.where(hit7, run_edg, torch.zeros_like(run_edg))
    return total_flips, edge_flips


def phase_buckets_4(empties: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((52.0 - empties) * (1.0 / 16.0), 0.0, 3.0)
    idx = torch.floor(t).long()
    frac = t - idx.float()
    w = torch.zeros((empties.shape[0], 4), device=empties.device, dtype=torch.float32)
    w.scatter_add_(1, torch.clamp(idx, 0, 3).unsqueeze(1), (1.0 - frac).unsqueeze(1))
    w.scatter_add_(1, torch.clamp(idx + 1, 0, 3).unsqueeze(1), frac.unsqueeze(1))
    return w


class AxialBlockV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.rms_g = nn.Parameter(torch.ones(M3_C))
        self.dw_w  = nn.Parameter(torch.randn(M3_C, 9) * (1.0 / 3.0))
        self.ax_w  = nn.Parameter(torch.zeros(3, M3_C))  # row, col, glob (ZERO diag shuffles!)
        self.dw_b  = nn.Parameter(torch.zeros(M3_C))
        self.pw1_w = nn.Parameter(torch.randn(M3_PW_H, M3_C) * math.sqrt(2.0 / M3_C))
        self.pw1_b = nn.Parameter(torch.zeros(M3_PW_H))
        self.pw2_w = nn.Parameter(torch.randn(M3_PW_H, M3_C) * math.sqrt(1.0 / (M3_PW_H * M3_BLOCKS)))
        self.pw2_b = nn.Parameter(torch.zeros(M3_C))

    def forward(self, x, qat=True):
        rms_g = q115_ste(self.rms_g, qat)
        dw_w  = q115_ste(self.dw_w, qat)
        ax_w  = q115_ste(self.ax_w, qat)
        dw_b  = q115_ste(self.dw_b, qat)
        pw1_w = q115_ste(self.pw1_w, qat)
        pw1_b = q115_ste(self.pw1_b, qat)
        pw2_w = q115_ste(self.pw2_w, qat)
        pw2_b = q115_ste(self.pw2_b, qat)

        xn = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * rms_g.view(1, M3_C, 1, 1)
        dw = F.conv2d(xn, dw_w.view(M3_C, 1, 3, 3), padding=1, groups=M3_C)
        rs = xn.sum(dim=3, keepdim=True) * 0.125
        cs = xn.sum(dim=2, keepdim=True) * 0.125
        gs = xn.mean(dim=(2, 3), keepdim=True)
        u = dw + rs * ax_w[0].view(1, M3_C, 1, 1) + cs * ax_w[1].view(1, M3_C, 1, 1) \
               + gs * ax_w[2].view(1, M3_C, 1, 1) + dw_b.view(1, M3_C, 1, 1)
        h = F.relu(F.conv2d(u, pw1_w.view(M3_PW_H, M3_C, 1, 1), pw1_b))
        out = F.conv2d(h, pw2_w.t().contiguous().view(M3_C, M3_PW_H, 1, 1), pw2_b)
        return x + out


class OthelloSuperAxialV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.pat_c24   = nn.Parameter(torch.randn(3280) * 0.02)
        self.pat_edge  = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_diag8 = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_row2  = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_diag7 = nn.Parameter(torch.randn(560)  * 0.02)

        self.stem_w     = nn.Parameter(torch.randn(M3_C, M3_C_IN, 9) * math.sqrt(2.0 / (M3_C_IN * 9)))
        self.stem_pat_w = nn.Parameter(torch.randn(M3_C, 2) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(M3_ORBITS, M3_C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, M3_C))

        self.blocks = nn.ModuleList([AxialBlockV3() for _ in range(M3_BLOCKS)])
        self.final_rms_g = nn.Parameter(torch.ones(M3_C))

        self.pol_w1     = nn.Parameter(torch.randn(M3_POL_H, M3_C) * math.sqrt(2.0 / M3_C))
        self.pol_pos_b1 = nn.Parameter(torch.zeros(M3_ORBITS, M3_POL_H))
        self.pol_ph_w1  = nn.Parameter(torch.zeros(M3_POL_H))
        self.pol_w2     = nn.Parameter(torch.randn(M3_POL_H) * math.sqrt(1.0 / M3_POL_H))
        self.pol_b2     = nn.Parameter(torch.zeros(1))

        self.val_skip = nn.Parameter(torch.zeros(4, M3_PAT_FAMS))
        self.val_w1   = nn.Parameter(torch.randn(M3_VAL_H, M3_VAL_IN) * math.sqrt(2.0 / M3_VAL_IN))
        self.val_b1   = nn.Parameter(torch.zeros(M3_VAL_H))
        self.val_w2   = nn.Parameter(torch.randn(4, M3_VAL_H) * math.sqrt(1.0 / M3_VAL_H))
        self.val_b2   = nn.Parameter(torch.zeros(4))
        self.win_w2   = nn.Parameter(torch.randn(4, M3_VAL_H) * math.sqrt(1.0 / M3_VAL_H))
        self.win_b2   = nn.Parameter(torch.zeros(4))

        (lc, sc), (lp8, sp8), (lp7, sp7) = build_exact_canon_tables()
        self.register_buffer("lut_c24", torch.from_numpy(lc)); self.register_buffer("sgn_c24", torch.from_numpy(sc))
        self.register_buffer("lut_p8",  torch.from_numpy(lp8)); self.register_buffer("sgn_p8",  torch.from_numpy(sp8))
        self.register_buffer("lut_p7",  torch.from_numpy(lp7)); self.register_buffer("sgn_p7",  torch.from_numpy(sp7))
        self.register_buffer("pat_sqs", torch.tensor(PAT_SQS_22, dtype=torch.long))
        p8 = [3 ** (7 - k) for k in range(8)]
        p7 = [3 ** (6 - k) for k in range(7)] + [0]
        self.register_buffer("pat_pows", torch.tensor([p8] * 18 + [p7] * 4, dtype=torch.long))
        self.register_buffer("sq_q", torch.tensor([((sq // 8 >= 4) * 2 + (sq % 8 >= 4)) for sq in range(64)], dtype=torch.long))
        self.register_buffer("orbit_map", build_d4_orbit_map())
        self.register_buffer("edge_mask", build_edge_mask().view(1, 1, 8, 8))

    def compute_pat_sums(self, planes11: torch.Tensor, qat: bool = True):
        B = planes11.shape[0]
        trits = planes11[:, 0].reshape(B, 64).long() + 2 * planes11[:, 1].reshape(B, 64).long()
        raw = (trits[:, self.pat_sqs] * self.pat_pows.unsqueeze(0)).sum(dim=-1)
        z = torch.zeros(1, device=planes11.device)
        def lk(tbl, lut, sgn, sl):
            r = raw[:, sl]
            return torch.cat([z, q115_ste(tbl, qat)])[lut[r]] * sgn[r]
        v0 = lk(self.pat_c24,   self.lut_c24, self.sgn_c24, slice(0, 8))
        v1 = lk(self.pat_edge,  self.lut_p8,  self.sgn_p8,  slice(8, 12))
        v2 = lk(self.pat_diag8, self.lut_p8,  self.sgn_p8,  slice(12, 14))
        v3 = lk(self.pat_row2,  self.lut_p8,  self.sgn_p8,  slice(14, 18))
        v4 = lk(self.pat_diag7, self.lut_p7,  self.sgn_p7,  slice(18, 22))
        q_sum = v0[:, 0:4] + v0[:, 4:8]
        p_sums = torch.stack([q_sum.sum(1), v1.sum(1), v2.sum(1), v3.sum(1), v4.sum(1)], dim=1)
        return p_sums, q_sum

    def forward(self, planes11: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat: bool = True):
        B = planes11.shape[0]
        p_sums, q_sum = self.compute_pat_sums(planes11, qat=qat)
        pat_tot = p_sums.sum(dim=1)
        pat_loc = q_sum[:, self.sq_q].view(B, 1, 8, 8)

        pl = torch.cat([
            planes11[:, :8],
            planes11[:, 8:9] * (1.0 / 16.0),
            planes11[:, 9:10] * (1.0 / 8.0),
            planes11[:, 10:11] * (1.0 / 16.0),
        ], dim=1)

        x = F.conv2d(pl, q115_ste(self.stem_w, qat).view(M3_C, M3_C_IN, 3, 3), padding=1)
        spw = q115_ste(self.stem_pat_w, qat)
        x = x + pat_loc * spw[:, 0].view(1, M3_C, 1, 1) + pat_tot.view(B, 1, 1, 1) * spw[:, 1].view(1, M3_C, 1, 1)
        x = x + q115_ste(self.stem_pos_b, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        ph = glob24[:, 1]
        sph = q115_ste(self.stem_ph_w, qat)
        x = F.relu(x + (ph.unsqueeze(1) * sph[0] + (ph * ph).unsqueeze(1) * sph[1]).view(B, M3_C, 1, 1))

        for blk in self.blocks:
            x = blk(x, qat=qat)
        x = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * q115_ste(self.final_rms_g, qat).view(1, M3_C, 1, 1)

        p1 = F.conv2d(x, q115_ste(self.pol_w1, qat).view(M3_POL_H, M3_C, 1, 1))
        p1 = p1 + q115_ste(self.pol_pos_b1, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        p1 = F.relu(p1 + (ph.unsqueeze(1) * q115_ste(self.pol_ph_w1, qat)).view(B, M3_POL_H, 1, 1))
        pol_logits = F.conv2d(
            p1, q115_ste(self.pol_w2, qat).view(1, M3_POL_H, 1, 1), q115_ste(self.pol_b2, qat)
        ).reshape(B, 64)

        vin = torch.cat([
            x.mean(dim=(2, 3)),
            (x * self.edge_mask).sum(dim=(2, 3)) * (1.0 / 28.0),
            x.amax(dim=(2, 3)),
            glob24,
            p_sums,
            q_sum.amax(dim=1, keepdim=True),
            q_sum.amin(dim=1, keepdim=True),
        ], dim=1)
        vh = F.relu(F.linear(vin, q115_ste(self.val_w1, qat), q115_ste(self.val_b1, qat)))
        vb = F.linear(vh, q115_ste(self.val_w2, qat), q115_ste(self.val_b2, qat)) + F.linear(p_sums, q115_ste(self.val_skip, qat))
        wb = F.linear(vh, q115_ste(self.win_w2, qat), q115_ste(self.win_b2, qat))
        pbw = phase_buckets_4(empties)
        return 64.0 * torch.tanh((vb * pbw).sum(1)), (wb * pbw).sum(1), pol_logits

    def export_q115_bin(self, path: str, ols_w: np.ndarray = None) -> bytes:
        tensors = [
            self.pat_c24, self.pat_edge, self.pat_diag8, self.pat_row2, self.pat_diag7,
            self.stem_w, self.stem_pat_w, self.stem_pos_b, self.stem_ph_w,
        ]
        for blk in self.blocks:
            tensors.extend([
                blk.rms_g, blk.dw_w, blk.ax_w, blk.dw_b,
                blk.pw1_w, blk.pw1_b, blk.pw2_w, blk.pw2_b,
            ])
        tensors.extend([
            self.final_rms_g,
            self.pol_w1, self.pol_pos_b1, self.pol_ph_w1, self.pol_w2, self.pol_b2,
            self.val_skip, self.val_w1, self.val_b1, self.val_w2, self.val_b2, self.win_w2, self.win_b2,
        ])
        assert len(tensors) == M3_SCALES

        scales, payload = [], []
        for t in tensors:
            q, s = quantize_tensor_q115(t)
            scales.append(s); payload.append(q)

        header = np.zeros(SZ3_HEADER, dtype=np.int16)
        header[0]  = np.int16(MODEL_MAGIC_V3 & 0xFFFF)
        header[1]  = np.int16((MODEL_MAGIC_V3 >> 16) & 0xFFFF)
        header[2]  = np.int16(MODEL_VERSION_V3)
        header[3]  = np.int16(MODEL3_TOTAL_I16)
        header[4]  = np.int16(M3_C_IN)
        header[5]  = np.int16(M3_C)
        header[6]  = np.int16(M3_BLOCKS)
        header[7]  = np.int16(M3_PW_H)
        header[8]  = np.int16(M3_POL_H)
        header[9]  = np.int16(M3_VAL_H)
        header[10] = np.int16(M3_SCALES)
        for i, sc in enumerate(scales):
            header[11 + i] = np.int16(sc)
        if ols_w is not None:
            header[57] = np.int16(0x4F4C)
            header[58:63] = np.asarray(ols_w, dtype=np.float16).view(np.int16)

        full = np.concatenate([header] + payload)
        assert full.size == MODEL3_RAW_I16, f"Expected {MODEL3_RAW_I16}, got {full.size}"
        full_padded = np.concatenate([full, np.zeros(MODEL3_TOTAL_I16 - MODEL3_RAW_I16, dtype=np.int16)])
        raw_bytes = full_padded.astype("<i2").tobytes()
        assert len(raw_bytes) == MODEL3_TOTAL_BYTES <= 65331
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(raw_bytes)
        return raw_bytes


@torch.no_grad()
def prep_gpu_v3(raw: dict, device: torch.device, masks, chunk: int = 8192):
    N = raw["P"].shape[0]
    pl_all = torch.empty((N, 11, 8, 8), dtype=torch.int8, device=device)
    gl_all = torch.empty((N, 24), dtype=torch.float32, device=device)
    em_all = torch.empty((N,), dtype=torch.float32, device=device)
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        P = unpack_u64_to_8x8(raw["P"][i:j].to(device))
        O = unpack_u64_to_8x8(raw["O"][i:j].to(device))
        pl8, gl16, em = extract_features(P, O)
        fp_cnt, fp_edg = compute_flip_planes(P, O)
        fo_cnt, _      = compute_flip_planes(O, P)
        pl_all[i:j, :8] = pl8.to(torch.int8)
        pl_all[i:j, 8]  = fp_cnt.to(torch.int8)
        pl_all[i:j, 9]  = fp_edg.to(torch.int8)
        pl_all[i:j, 10] = fo_cnt.to(torch.int8)
        gl_all[i:j] = compute_glob24(pl8, gl16, masks)
        em_all[i:j] = em
    return {
        "planes": pl_all, "glob": gl_all, "empties": em_all,
        "move": raw["move"].to(device), "value": raw["value"].to(device), "N": N
    }


def apply_d4_planes(t: torch.Tensor, sym_id: int) -> torch.Tensor:
    if sym_id & 4: t = t.transpose(-2, -1)
    if sym_id & 2: t = t.flip(-2)
    if sym_id & 1: t = t.flip(-1)
    return t


def invert_d4_planes(t: torch.Tensor, sym_id: int) -> torch.Tensor:
    if sym_id & 1: t = t.flip(-1)
    if sym_id & 2: t = t.flip(-2)
    if sym_id & 4: t = t.transpose(-2, -1)
    return t


@torch.no_grad()
def precompute_v2_teacher_tta(teacher_pt: str, tr: dict, va18: dict, device: torch.device, n_tta: int = 8, bs: int = 4096):
    t0 = time.time()
    teacher = OthelloPatternHybridV2().to(device)
    ckpt = torch.load(teacher_pt, map_location=device, weights_only=False)
    teacher.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    teacher.eval()

    def run_tta(ds, syms):
        N = ds["N"]
        tv = torch.zeros(N, dtype=torch.float16, device=device)
        tw = torch.zeros(N, dtype=torch.float16, device=device)
        tp = torch.zeros((N, 8, 8), dtype=torch.float16, device=device)
        inv_k = 1.0 / len(syms)
        for s in range(0, N, bs):
            e = min(N, s + bs)
            pl8, gl16, em = ds["planes"][s:e, :8].float(), ds["glob"][s:e, :16], ds["empties"][s:e]
            va = torch.zeros(e - s, device=device); wa = torch.zeros(e - s, device=device); pa = torch.zeros((e - s, 8, 8), device=device)
            for sym in syms:
                pv, pw, pp = teacher(apply_d4_planes(pl8, sym), gl16, em, qat=True, use_bf16=False)
                va += pv; wa += pw; pa += invert_d4_planes(pp.view(-1, 8, 8), sym)
            tv[s:e] = (va * inv_k).half(); tw[s:e] = (wa * inv_k).half(); tp[s:e] = (pa * inv_k).half()
        return tv, tw, tp

    syms = list(range(n_tta))
    vv, vw, vp = run_tta(va18, syms)
    diff = vv.float() - va18["value"]
    lm = va18["planes"][:, 3].reshape(-1, 64) > 0.5
    t1 = float((vp.float().reshape(-1, 64).masked_fill(~lm, -1e9).argmax(1) == va18["move"]).float().mean()) * 100.0
    nz = va18["value"] != 0
    wacc = float(((vw.float()[nz] > 0) == (va18["value"][nz] > 0)).float().mean()) * 100.0
    print(f"[teacher-v2] {n_tta}x D4-TTA val_d18: RMSE={math.sqrt(float(diff.pow(2).mean())):.3f}, Win={wacc:.2f}%, Top-1={t1:.2f}%", flush=True)

    tr_v, tr_w, tr_p = run_tta(tr, syms)
    del teacher; torch.cuda.empty_cache()
    print(f"[teacher-v2] Precomputed {n_tta}x D4-TTA for {tr['N']:,} pos in {time.time()-t0:.1f}s", flush=True)
    return tr_v, tr_w, tr_p


@torch.no_grad()
def fit_ols_endgame_weights(model: OthelloSuperAxialV3, tr: dict, bs: int = 8192) -> np.ndarray:
    model.eval()
    eg = tr["empties"] <= 24
    pl = tr["planes"][eg]; yv = tr["value"][eg]
    ps_list = []
    for s in range(0, pl.shape[0], bs):
        p_sums, _ = model.compute_pat_sums(pl[s:s+bs].float(), qat=True)
        ps_list.append(p_sums.cpu())
    PS = torch.cat(ps_list, dim=0)
    w = torch.linalg.lstsq(PS, yv.cpu()).solution.numpy().astype(np.float32)
    print(f"[train-v3] Fitted OLS 5-family endgame orderer on {pl.shape[0]:,} train pos (emp<=24): {np.round(w, 3).tolist()}", flush=True)
    return w


@torch.no_grad()
def evaluate_v3(model: OthelloSuperAxialV3, va: dict, bs: int = 4096):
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
def verify_hip_parity_v3(model: OthelloSuperAxialV3, bin_path: str, engine_bin: str, raw_val: dict, device: torch.device, masks):
    model.eval()
    N = min(128, raw_val["P"].shape[0])
    P = unpack_u64_to_8x8(raw_val["P"][:N].to(device))
    O = unpack_u64_to_8x8(raw_val["O"][:N].to(device))
    pl8, gl16, empties = extract_features(P, O)
    fp_cnt, fp_edg = compute_flip_planes(P, O)
    fo_cnt, _      = compute_flip_planes(O, P)
    pl11 = torch.cat([pl8, fp_cnt.unsqueeze(1), fp_edg.unsqueeze(1), fo_cnt.unsqueeze(1)], dim=1)
    gl24 = compute_glob24(pl8, gl16, masks)
    pred_disc, win_logit, pol_logits = model(pl11, gl24, empties, qat=True)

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
        raise RuntimeError(f"HIP v3 parity check failed (rc={res.returncode})")
    try: os.remove(parity_file)
    except OSError: pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d12-data", type=str, default="data/corpus_d12.bin")
    ap.add_argument("--d18-data", type=str, default="data/corpus_d18.bin")
    ap.add_argument("--d20-data", type=str, default="data/corpus_d20.bin")
    ap.add_argument("--val-d12",  type=str, default="data/val_corpus.bin")
    ap.add_argument("--val-d18",  type=str, default="data/val_d18.bin")
    ap.add_argument("--teacher-pt", type=str, default="artifacts/othello_v2_64kb_q115.pt")
    ap.add_argument("--teacher-tta", type=int, default=8)
    ap.add_argument("--out-bin",  type=str, default="artifacts/othello_v3_64kb_q115.bin")
    ap.add_argument("--save-pt",  type=str, default="artifacts/othello_v3_64kb_q115.pt")
    ap.add_argument("--engine-bin", type=str, default="bin/othello_gpu_v3")
    ap.add_argument("--d18-weight", type=float, default=2.5)
    ap.add_argument("--d20-weight", type=float, default=3.5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=7.5e-3)
    ap.add_argument("--min-lr", type=float, default=1.5e-4)
    ap.add_argument("--max-minutes", type=float, default=17.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-parity", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    masks = build_extra_global_masks(device)

    if args.smoke_parity:
        model = OthelloSuperAxialV3().to(device)
        raw_v18 = load_corpus(args.val_d18)
        tmp_bin = "/tmp/v3_smoke_parity.bin"
        model.export_q115_bin(tmp_bin)
        verify_hip_parity_v3(model, tmp_bin, args.engine_bin, raw_v18, device, masks)
        os.remove(tmp_bin)
        return

    print(f"[train-v3] OthelloSuperAxial-v3 | Device={device} | bin={MODEL3_TOTAL_BYTES:,} B ({MODEL3_TOTAL_BYTES/1024:.3f} KB <= 63.80 KB)", flush=True)
    raw_d12, raw_d18, raw_d20 = load_corpus(args.d12_data), load_corpus(args.d18_data), load_corpus(args.d20_data)
    raw_v12, raw_v18 = load_corpus(args.val_d12), load_corpus(args.val_d18)
    d12, d18, d20 = prep_gpu_v3(raw_d12, device, masks), prep_gpu_v3(raw_d18, device, masks), prep_gpu_v3(raw_d20, device, masks)
    va12, va18 = prep_gpu_v3(raw_v12, device, masks), prep_gpu_v3(raw_v18, device, masks)

    tr = {
        "planes":  torch.cat([d12["planes"],  d18["planes"],  d20["planes"]],  dim=0),
        "glob":    torch.cat([d12["glob"],    d18["glob"],    d20["glob"]],    dim=0),
        "empties": torch.cat([d12["empties"], d18["empties"], d20["empties"]], dim=0),
        "move":    torch.cat([d12["move"],    d18["move"],    d20["move"]],    dim=0),
        "value":   torch.cat([d12["value"],   d18["value"],   d20["value"]],   dim=0),
        "weight":  torch.cat([
            torch.ones(d12["N"], device=device),
            torch.full((d18["N"],), args.d18_weight, device=device),
            torch.full((d20["N"],), args.d20_weight, device=device),
        ], dim=0),
        "t_val_w": torch.cat([
            torch.full((d12["N"],), 0.22, device=device),
            torch.full((d18["N"],), 0.12, device=device),
            torch.full((d20["N"],), 0.06, device=device),
        ], dim=0),
        "N": d12["N"] + d18["N"] + d20["N"],
    }
    print(f"[train-v3] Prepped train={tr['N']:,} (d12+d18+d20), val_d12={va12['N']:,}, val_d18={va18['N']:,} in {time.time()-t_start:.1f}s", flush=True)

    use_teacher = bool(args.teacher_pt and os.path.exists(args.teacher_pt))
    t_val, t_win, t_pol = precompute_v2_teacher_tta(args.teacher_pt, tr, va18, device, n_tta=args.teacher_tta) if use_teacher else (None, None, None)

    model = OthelloSuperAxialV3().to(device)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters(): p.requires_grad_(False)
    ema_decay = 0.9975

    pat_params = [p for n, p in model.named_parameters() if n.startswith("pat_")]
    oth_params = [p for n, p in model.named_parameters() if not n.startswith("pat_")]
    opt = torch.optim.AdamW([
        {"params": pat_params, "lr": args.lr * 1.25, "weight_decay": 4.0e-3},
        {"params": oth_params, "lr": args.lr,        "weight_decay": 2.0e-4},
    ], betas=(0.9, 0.98))

    N_train = tr["N"]
    steps_per_epoch = max(1, (N_train + args.batch_size - 1) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch

    def lr_lambda(step):
        warmup = min(500, total_steps // 18)
        if step < warmup: return float(step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return (args.min_lr / args.lr) + (1.0 - args.min_lr / args.lr) * cos

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_score, best_state, global_step, T_kl = 1e9, None, 0, 1.5

    for epoch in range(1, args.epochs + 1):
        if (time.time() - t_start) / 60.0 >= args.max_minutes:
            print(f"[train-v3] Hit max_minutes={args.max_minutes:.1f}m before epoch {epoch}, stopping cleanly.", flush=True)
            break

        model.train()
        use_qat = (epoch > 6)
        perm = torch.randperm(N_train, device=device)

        for start in range(0, N_train, args.batch_size):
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

            pred_v, win_l, pol_l = model(pl, gl, em, qat=use_qat)
            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * ws).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * ws).mean()
            legal_m = pl[:, 3].reshape(-1, 64) > 0.5
            ml = pol_l.masked_fill(~legal_m, -1e9)
            loss_p = (F.cross_entropy(ml, mv_aug, reduction="none") * ws).mean()

            if use_teacher:
                tv, tw, tp = t_val[idx].float(), t_win[idx].float(), t_pol[idx].float()
                tp = torch.where(mt[:, None, None], tp.transpose(1, 2), tp)
                tp = torch.where(mv_f[:, None, None], tp.flip(1), tp)
                tp = torch.where(mh[:, None, None], tp.flip(2), tp)
                tp_m = tp.reshape(-1, 64).masked_fill(~legal_m, -1e9)
                loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * ws * tr["t_val_w"][idx]).mean()
                loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * ws * 0.18).mean()
                log_p_s = F.log_softmax(ml / T_kl, dim=1)
                p_t = F.softmax(tp_m / T_kl, dim=1)
                kl = torch.where(legal_m, p_t * (torch.log(p_t.clamp_min(1e-8)) - log_p_s), torch.zeros_like(p_t)).sum(dim=1)
                loss_kd_p = (kl * (T_kl * T_kl) * ws).mean()
                loss = loss_v + loss_kd_v + 1.15 * loss_w + loss_kd_w + 0.70 * loss_p + 0.55 * loss_kd_p
            else:
                loss = loss_v + 1.20 * loss_w + 1.00 * loss_p

            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step(); sched.step()

            global_step += 1
            d = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(d).add_(pm.data, alpha=1.0 - d)

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            m18 = evaluate_v3(ema_model, va18)
            m12 = evaluate_v3(ema_model, va12)
            comp = 0.65 * m18["rmse"] + 0.35 * m18["mid_rmse"] + 0.45 * m18["pol_ce"]
            mark = ""
            if epoch >= 8 and comp < best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *"
            print(
                f"[ep {epoch:2d}/{args.epochs}] ({(time.time()-t_start)/60:4.1f}m, lr={opt.param_groups[1]['lr']:.2e}) "
                f"val_d18: RMSE={m18['rmse']:.3f} (mid={m18['mid_rmse']:.3f}) Win={m18['win_acc']:.2f}% Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}% | "
                f"val_d12: RMSE={m12['rmse']:.3f} Top1={m12['pol_top1']:.2f}%{mark}",
                flush=True,
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    final_18, final_12 = evaluate_v3(ema_model, va18), evaluate_v3(ema_model, va12)
    print(
        f"\n[train-v3] FINAL EMA ({(time.time()-t_start)/60:.2f}m): "
        f"val_d18 RMSE={final_18['rmse']:.3f} (mid={final_18['mid_rmse']:.3f}, MAE={final_18['mae']:.3f}, Win={final_18['win_acc']:.2f}%, Top1={final_18['pol_top1']:.2f}%, Top3={final_18['pol_top3']:.2f}%) | "
        f"val_d12 RMSE={final_12['rmse']:.3f} (Win={final_12['win_acc']:.2f}%, Top1={final_12['pol_top1']:.2f}%)",
        flush=True,
    )

    ols_w = fit_ols_endgame_weights(ema_model, tr)
    ema_model.export_q115_bin(args.out_bin, ols_w=ols_w)
    os.makedirs(os.path.dirname(args.save_pt) or ".", exist_ok=True)
    torch.save({"model": ema_model.state_dict(), "ols_w": ols_w, "val_d18": final_18, "val_d12": final_12, "bytes": MODEL3_TOTAL_BYTES}, args.save_pt)
    print(f"[train-v3] Exported {args.out_bin} ({os.path.getsize(args.out_bin):,} B = {os.path.getsize(args.out_bin)/1024:.3f} KB <= 63.80 KB)", flush=True)

    if os.path.exists(args.engine_bin):
        verify_hip_parity_v3(ema_model, args.out_bin, args.engine_bin, raw_v18, device, masks)


if __name__ == "__main__":
    main()
