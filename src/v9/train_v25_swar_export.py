#!/usr/bin/env python3
"""
Aoi-64 V25-SWAR14-MP2S ("OX25") — 0-Byte Layer-0 SWAR 1-Ply Tactical/Parity Features
+ MP-2S (p=1/4 Newton-Schulz Spectral Preconditioning) + WSD 1-sqrt(q) Cooling Quench!

Architecture (strictly <= 65,331 B = 63.800 KB, exact 64,976 B = 63.453 KB, 72/80 scales, 191..196 VGPRs):
  - Same exact 64,976 B, 72-scale, 5-Fam 22-instance, 4-untied PW=48, 2-SE, POL_H=32, VAL_H=32,
    Deep-PV {52,42,34,27,20,13} / {50,38,27,16} + 48 B OLS5 Carrier layout as OX24 (ZERO extra bytes!).
  - Replaces legacy 0-ply planes14 stem input with 14 MarsMV4-grade 0-Byte Layer-0 SWAR 1-Ply
    Tactical & Parity features from `src/v9/swar_feats_v25.hpp` (/tmp/libswar_feats_v25.so):
      0..3:  is_my, is_opp, is_empty, is_legal
      4..10: flip_count/16, opp_mob_after/16, opp_corner_after, opp_passes_after,
             my_stab_gain/8, frontier_delta/8, pot_mob_delta/16
      11..13: empty_region_odd_parity, is_bad_xc, is_edge_wedge
    + [q_ch14, q_ch15] from 5-Fam C24 quadrant LUTs -> exact 16 stem channels (0 extra bytes!).
  - MP-2S (p=1/4) Newton-Schulz Spectral Preconditioning on all 2D matrix weights + AdamW on
    patterns/biases/vectors + WSD (Warmup 5% -> Stable 57% -> 1-sqrt(q) Quench 38%) + Late-QAT + SWA.
  - Gentle Close-Game Focal Weighting (1.40x |v|<=6, 1.00x 7..16, 0.85x |v|>16) on full combined
    corpus: v9_train (1.04M) + Soft-Q hint-64 (40K) + Close-d16 (36K) + Extra l=14 (179.5K).
"""

import argparse
import copy
import ctypes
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

from train_v2 import load_corpus, build_exact_canon_tables
from train_v3 import build_d4_orbit_map, build_edge_mask, build_extra_global_masks
from train_v4 import prep_gpu_v4
from train_h13 import apply_d4, invert_d4_pol
from train_h21_softq import load_softq_corpus, VAL500_NPZ
from screen_v7g_vs_v7b import (
    load_v6train, q115_ste_soft, _as_qat_tensor,
    REC_IS_D10, REC_IS_D9, REC_IS_DEEP, REC_EG_OK,
)
from train_v17_export import V17AxialDiagBlock, build_d43_diag_adj_matrices
from train_v19_vonly_export import PAT8_SQS_18, PAT7_SQS_4
from train_v24_export import (
    phase_buckets_6_v24_torch, phase_buckets_4_v24_torch,
    quantize_tensor_q115, V28_CLOSE_DT,
)

MAGIC_AOI64_V25 = 0x3532584F  # "OX25"
VER_AOI64_V25   = 25
SWAR_LIB_PATH   = os.environ.get("SWAR_LIB_PATH", "bin/libswar_feats_v25.so")

_SWAR_LIB = None


def get_swar_lib():
    global _SWAR_LIB
    if _SWAR_LIB is None:
        if not os.path.isfile(SWAR_LIB_PATH):
            raise FileNotFoundError(f"Missing {SWAR_LIB_PATH} (wait for swar_feats_v25.hpp build)")
        lib = ctypes.CDLL(SWAR_LIB_PATH)
        lib.extract_swar_v25_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.extract_swar_v25_batch.restype = None
        _SWAR_LIB = lib
    return _SWAR_LIB


def extract_swar16_np(P_u64: np.ndarray, O_u64: np.ndarray) -> np.ndarray:
    """Returns fp16 numpy array of shape (N, 16, 8, 8) using 16T OpenMP /tmp/libswar_feats_v25.so."""
    P_c = np.ascontiguousarray(P_u64, dtype=np.uint64)
    O_c = np.ascontiguousarray(O_u64, dtype=np.uint64)
    N = len(P_c)
    out_nchw = np.empty((N, 16, 8, 8), dtype=np.float16)
    lib = get_swar_lib()
    chunk = 65536
    tmp = np.empty((min(N, chunk), 64, 16), dtype=np.float32)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        m = e - s
        buf = tmp[:m]
        lib.extract_swar_v25_batch(
            P_c[s:e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            O_c[s:e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_int(m),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        out_nchw[s:e] = buf.transpose(0, 2, 1).reshape(m, 16, 8, 8).astype(np.float16)
    return out_nchw


def compute_eg7_from_planes14(planes14: torch.Tensor, empties: torch.Tensor) -> torch.Tensor:
    """Precompute [N, 7] bitboard scalars [dd, md, st, frd, cor, par, 1] matching C++ eval_lds_v25.hip exactly."""
    p = planes14.float()
    dd  = (p[:, 0] - p[:, 1]).sum(dim=(1, 2))
    md  = (p[:, 3] - p[:, 4]).sum(dim=(1, 2))
    st  = p[:, 7].sum(dim=(1, 2))
    frd = (p[:, 5] - p[:, 6]).sum(dim=(1, 2))
    cor = (p[:, 0] - p[:, 1])[:, [0, 0, 7, 7], [0, 7, 0, 7]].sum(dim=1)
    par = torch.where((empties.long() & 1) == 1, torch.ones_like(empties), -torch.ones_like(empties))
    return torch.stack([dd, md, st, frd, cor, par, torch.ones_like(empties)], dim=1)


def prep_gpu_v25(raw_dict: dict, P_u64: np.ndarray, O_u64: np.ndarray, device: torch.device, masks) -> dict:
    """Builds compact GPU dict with swar14 (fp16), glob (fp32), eg7 (fp32), empties, move, value — frees planes14!"""
    d = prep_gpu_v4(raw_dict, device, masks)
    eg7 = compute_eg7_from_planes14(d["planes"], d["empties"])
    del d["planes"]
    sw = extract_swar16_np(P_u64, O_u64)
    d["swar16"] = torch.from_numpy(sw).to(device)
    d["eg7"] = eg7
    return d


def apply_d4_bb_np(bb: int, sym: int) -> int:
    out = 0
    b = int(bb)
    while b:
        lsb = b & -b
        sq = lsb.bit_length() - 1
        b ^= lsb
        r, c = sq >> 3, sq & 7
        if sym & 4:
            r, c = c, r
        if sym & 2:
            r = 7 - r
        if sym & 1:
            c = 7 - c
        out |= (1 << (r * 8 + c))
    return out


class Aoi64V25SwarP32(nn.Module):
    """Exact 64,976 B (63.453 KB), 72/80 scales, 0-byte Layer-0 SWAR-14 + OX24 Carrier-P32."""
    def __init__(self):
        super().__init__()
        self.C = 32
        self.N_UNIQ = 4
        self.N_TICKS = 4
        self.PW_H = 48
        self.POL_H = 32
        self.N_PB = 6
        self.VAL_H = 32
        self.PAT_FAMS = 5
        self.VAL_IN = 3 * self.C + 33
        self.ORBITS = 10
        self.G_CTX = 6
        self.SE_R = 4
        self.N_SE = 2
        self.SE_IN = self.C + 8
        self.F0_DIM = 12
        self.HDR_I16 = 104

        self.pat_c24  = nn.Parameter(torch.randn(3280) * 0.02)
        self.pat_edge = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_row2 = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_d8   = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_d7   = nn.Parameter(torch.randn(560)  * 0.02)

        self.stem_w     = nn.Parameter(torch.randn(self.C, 16) * math.sqrt(2.0 / 16))
        self.stem_pat_g = nn.Parameter(torch.randn(self.C) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(self.ORBITS, self.C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, self.C))
        self.glob_w     = nn.Parameter(torch.randn(self.G_CTX, 32) * math.sqrt(2.0 / 32))

        self.tick_rms_g = nn.Parameter(torch.ones(self.N_TICKS, self.C))
        self.tick_g     = nn.Parameter(torch.zeros(self.N_TICKS, self.C))
        self.tick_b     = nn.Parameter(torch.zeros(self.N_TICKS, self.C))
        self.mid_pos_b  = nn.Parameter(torch.zeros(2, self.ORBITS, self.C))

        self.blocks = nn.ModuleList([V17AxialDiagBlock(self.C, self.PW_H, la_dk=0) for _ in range(self.N_UNIQ)])
        self.se_w1 = nn.ParameterList([
            nn.Parameter(torch.randn(self.SE_R, self.SE_IN) * math.sqrt(2.0 / self.SE_IN))
            for _ in range(self.N_SE)
        ])
        self.se_w2 = nn.ParameterList([
            nn.Parameter(torch.zeros(self.C, self.SE_R))
            for _ in range(self.N_SE)
        ])
        self.final_rms_g = nn.Parameter(torch.ones(self.C))

        self.pol_w1      = nn.Parameter(torch.randn(self.POL_H, self.C) * math.sqrt(2.0 / self.C))
        self.pol_pos_b1  = nn.Parameter(torch.zeros(2, self.ORBITS, self.POL_H))
        self.pol_ph_w1   = nn.Parameter(torch.zeros(2, self.POL_H))
        self.pol_film_g1 = nn.Parameter(torch.zeros(2, self.POL_H))
        self.pol_xm_w1   = nn.Parameter(torch.randn(2, self.C) * math.sqrt(2.0 / self.C))
        self.pol_ctx_w2  = nn.Parameter(torch.zeros(self.POL_H, 8))
        self.pol_w2      = nn.Parameter(torch.randn(4, self.POL_H) * math.sqrt(1.0 / self.POL_H))
        self.pol_b2      = nn.Parameter(torch.zeros(4))

        self.val_skip = nn.Parameter(torch.zeros(self.N_PB, self.PAT_FAMS))
        self.val_w1   = nn.Parameter(torch.randn(self.VAL_H, self.VAL_IN) * math.sqrt(2.0 / self.VAL_IN))
        self.val_b1   = nn.Parameter(torch.zeros(self.VAL_H))
        self.val_w2   = nn.Parameter(torch.randn(self.N_PB, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.val_b2   = nn.Parameter(torch.zeros(self.N_PB))
        self.win_w2   = nn.Parameter(torch.randn(self.N_PB, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.win_b2   = nn.Parameter(torch.zeros(self.N_PB))

        self.f0_lo = nn.Parameter(torch.zeros(self.F0_DIM), requires_grad=True)
        self.f0_hi = nn.Parameter(torch.zeros(self.F0_DIM), requires_grad=True)
        self.stem_q_g = nn.Parameter(torch.randn(2, self.C) * 0.15)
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

    def q115_byte_size(self):
        ts = self.export_tensor_list()
        raw_i16 = self.HDR_I16 + sum(t.numel() for t in ts)
        tot_i16 = ((raw_i16 + 7) // 8) * 8
        return tot_i16 * 2, len(ts), raw_i16

    def compute_pat_sums(self, swar14: torch.Tensor, qt: torch.Tensor):
        B = swar14.shape[0]; dev = swar14.device
        # Channels 0=is_my, 1=is_opp (exact 0/1)
        trits = (swar14[:, 0].reshape(B, 64) > 0.5).long() + 2 * (swar14[:, 1].reshape(B, 64) > 0.5).long()
        raw8 = (trits[:, self.pat8_sqs] * self.pat8_pows.unsqueeze(0)).sum(dim=-1)
        raw7 = (trits[:, self.pat7_sqs] * self.pat7_pows.unsqueeze(0)).sum(dim=-1)
        z1 = torch.zeros(1, device=dev, dtype=swar14.dtype)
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

    def forward(self, swar16: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, eg7: torch.Tensor, qat=False):
        B = swar16.shape[0]; C = self.C
        qt = _as_qat_tensor(qat, swar16.device)
        p_sums, q_ch14, q_ch15 = self.compute_pat_sums(swar16, qt)
        pat_tot = p_sums.sum(dim=1)
        ph = glob24[:, 1]
        ph2 = ph * ph

        c24s_max = q_ch14.amax(dim=1, keepdim=True)
        c24s_min = q_ch14.amin(dim=1, keepdim=True)
        c24m_max = q_ch15.amax(dim=1, keepdim=True)
        c24m_min = q_ch15.amin(dim=1, keepdim=True)

        aux32 = torch.cat([glob24, p_sums, c24s_max, c24s_min, ph2.unsqueeze(1)], dim=1)
        g_ctx = torch.tanh(F.linear(aux32, q115_ste_soft(self.glob_w, qt)))

        # 16 SWAR 1-ply + opponent spatial channels + 2 C24 quadrant LUT gains (18 eff stem ch!)
        pl16_cl = swar16.reshape(B, 16, 64).permute(0, 2, 1)
        sqg = q115_ste_soft(self.stem_q_g, qt)  # [2, C]
        q14_sq = q_ch14[:, self.sq_q].unsqueeze(2)  # [B, 64, 1]
        q15_sq = q_ch15[:, self.sq_q].unsqueeze(2)  # [B, 64, 1]

        x = F.linear(pl16_cl, q115_ste_soft(self.stem_w, qt))
        x = x + pat_tot.view(B, 1, 1) * q115_ste_soft(self.stem_pat_g, qt).view(1, 1, C)
        x = x + q14_sq * sqg[0].view(1, 1, C) + q15_sq * sqg[1].view(1, 1, C)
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

        pb6 = phase_buckets_6_v24_torch(empties)
        gl33 = torch.cat([glob24, p_sums, c24s_max, c24s_min, c24m_max, c24m_min], dim=1)
        vin = torch.cat([xm, xem, xmx, gl33], dim=1)
        vh = F.hardswish(F.linear(vin, q115_ste_soft(self.val_w1, qt), q115_ste_soft(self.val_b1, qt)))
        vb = F.linear(vh, q115_ste_soft(self.val_w2, qt), q115_ste_soft(self.val_b2, qt))
        vsk = F.linear(p_sums, q115_ste_soft(self.val_skip, qt))
        wb = F.linear(vh, q115_ste_soft(self.win_w2, qt), q115_ste_soft(self.win_b2, qt))
        vv_delta = ((vb + vsk) * pb6).sum(dim=1)
        win_out = (wb * pb6).sum(dim=1)

        eg12 = torch.cat([p_sums, eg7], dim=1)
        t_f0 = torch.clamp((empties - 14.0) * (1.0 / 28.0), 0.0, 1.0)
        f0 = (1.0 - t_f0) * (eg12 @ q115_ste_soft(self.f0_lo, qt)) + t_f0 * (eg12 @ q115_ste_soft(self.f0_hi, qt))
        val_out = 64.0 * torch.tanh(f0 * (1.0 / 64.0) + vv_delta)

        t_eg = torch.clamp((empties - 10.0) * (1.0 / 16.0), 0.0, 1.0)
        aux_eg = (1.0 - t_eg) * (eg12 @ self.aux_eg_lo) + t_eg * (eg12 @ self.aux_eg_hi)
        return val_out, win_out, pol_logits, aux_eg


def export_v25_q115_bin(model: Aoi64V25SwarP32, out_path: str) -> int:
    tensors = model.export_tensor_list()
    n_scales = len(tensors)
    assert n_scales == 73 and n_scales <= 80, f"Scale count mismatch: {n_scales}"

    hdr = np.zeros(model.HDR_I16, dtype=np.int16)
    hdr[0] = np.int16(np.uint16(MAGIC_AOI64_V25 & 0xFFFF))
    hdr[1] = np.int16(np.uint16((MAGIC_AOI64_V25 >> 16) & 0xFFFF))
    hdr[2] = np.int16(VER_AOI64_V25)
    hdr[3] = np.int16(n_scales)

    chunks = [hdr]
    for sc_idx, t in enumerate(tensors):
        q, sc_bits = quantize_tensor_q115(t)
        hdr[16 + sc_idx] = np.int16(np.uint16(sc_bits))
        chunks.append(q)

    raw_i16 = sum(c.size for c in chunks)
    tot_i16 = ((raw_i16 + 7) // 8) * 8
    tot_bytes = tot_i16 * 2
    assert tot_bytes == 65104 and tot_bytes <= 65331 and (tot_bytes % 16 == 0), f"Bad size: {tot_bytes}"
    if tot_i16 > raw_i16:
        chunks.append(np.zeros(tot_i16 - raw_i16, dtype=np.int16))

    full = np.concatenate(chunks, axis=0)
    assert full.dtype == np.int16 and full.size * 2 == tot_bytes
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    full.tofile(out_path)
    return tot_bytes


class MP2SOptimizer(torch.optim.Optimizer):
    """MP-2S (p=1/4 Newton-Schulz Spectral Preconditioning) on 2D matrices with Nesterov momentum & decoupled WD."""
    def __init__(self, params, lr=9.5e-3, momentum=0.92, weight_decay=2.0e-4, eps=1e-3, ns_iters=10):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, eps=eps, ns_iters=ns_iters)
        super().__init__(params, defaults)
        self._eye_cache = {}

    def _get_eye(self, m: int, device: torch.device) -> torch.Tensor:
        key = (m, device)
        if key not in self._eye_cache:
            self._eye_cache[key] = torch.eye(m, device=device, dtype=torch.float32)
        return self._eye_cache[key]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            eps = group["eps"]
            n_iter = group["ns_iters"]
            scale = 1.0 + eps
            inv_scale_q = scale ** -0.25
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(beta).add_(g)
                # Nesterov lookahead
                X = g.add(buf, alpha=beta)
                transposed = False
                if X.shape[0] > X.shape[1]:
                    X = X.t()
                    transposed = True
                m, n = X.shape
                nrm = X.norm().clamp_min(1e-8)
                Xn = X / nrm
                I = self._get_eye(m, X.device)
                S = (Xn @ Xn.t()) + eps * I
                Z = S * (1.0 / scale)
                Y = I.clone()
                for _ in range(n_iter):
                    T = 0.25 * (5.0 * I - Z)
                    Y = Y @ T
                    T2 = T @ T
                    Z = Z @ (T2 @ T2)
                out = (Y * inv_scale_q) @ Xn
                rms = out.pow(2).mean().sqrt().clamp_min(1e-8)
                out.div_(rms)
                if transposed:
                    out = out.t()
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(out.to(p.dtype), alpha=-lr)
        return loss


@torch.no_grad()
def evaluate_v25(model: Aoi64V25SwarP32, va18: dict, va500: dict, qat=True):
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
    m_op = em >= 47.0
    m_em = (em >= 39.0) & (em <= 46.0)
    m_cm = (em >= 33.0) & (em <= 38.0)
    m_lm = (em >= 28.0) & (em <= 32.0)
    m_pe = (em >= 23.0) & (em <= 27.0)
    m_s22 = (em >= 19.0) & (em <= 22.0)
    m_en = em <= 18.0
    m_mid = (em >= 23.0) & (em <= 46.0)
    m_la = (em >= 15.0) & (em <= 32.0)
    m_cl27 = (em >= 27.0) & (yv.abs() <= 6.0)
    m_cl31 = (em >= 31.0) & (em <= 38.0) & (yv.abs() <= 6.0)

    all_r = float(torch.sqrt(((pv - yv) ** 2).mean()))
    mid_r = float(torch.sqrt(((pv[m_mid] - yv[m_mid]) ** 2).mean()))
    la_r  = float(torch.sqrt(((pv[m_la]  - yv[m_la])  ** 2).mean()))
    mae23, _, win23, t1_23 = b_stats(m23)
    _, _, all_win, all_t1 = b_stats(torch.ones_like(m23))
    mae_op, _, sv_op, _ = b_stats(m_op)
    mae_em, _, sv_em, _ = b_stats(m_em)
    mae_cm, _, sv_cm, _ = b_stats(m_cm)
    mae_lm, _, sv_lm, _ = b_stats(m_lm)
    mae_pe, _, sv_pe, _ = b_stats(m_pe)
    mae_s22, _, sv_s22, _ = b_stats(m_s22)
    mae_en, _, sv_en, _ = b_stats(m_en)
    cl27_mae, cl27_r, cl27_sgn, cl27_t1 = b_stats(m_cl27)
    cl31_mae, _, cl31_sgn, cl31_t1 = b_stats(m_cl31)

    m23nz = m23 & (yv != 0)
    bce23 = float(F.binary_cross_entropy_with_logits(wl[m23nz], (yv[m23nz] > 0).float()))
    ce23 = float(F.cross_entropy(ml[m23], mv[m23]))

    # SoftQ500 evaluation (1:1 identical formula to evaluate_v20!)
    s5_sw = va500["swar16"].float(); s5_gl = va500["glob"]; s5_em = va500["empties"]; s5_eg7 = va500["eg7"]
    _, _, s5_pol, _ = model(s5_sw, s5_gl, s5_em, s5_eg7, qat=qat)
    s5_leg = s5_sw[:, 2].reshape(-1, 64) > 0.5
    s5_ml = s5_pol.masked_fill(~s5_leg, -1e9)
    s5_p = F.softmax(s5_ml, dim=1)
    q5 = va500["q_all"]  # (500, 64)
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
    return {
        "all_r": all_r, "mid_r": mid_r, "la_r": la_r, "mae23": mae23, "win23": win23,
        "bce23": bce23, "ce23": ce23, "t1_23": t1_23, "win": all_win, "t1": all_t1,
        "mae_op": mae_op, "sv_op": sv_op, "mae_em": mae_em, "sv_em": sv_em,
        "mae_cm": mae_cm, "sv_cm": sv_cm, "mae_lm": mae_lm, "sv_lm": sv_lm,
        "mae_pe": mae_pe, "sv_pe": sv_pe, "mae_s22": mae_s22, "sv_s22": sv_s22,
        "mae_en": mae_en, "sv_en": sv_en,
        "cl27_n": int(m_cl27.sum()), "cl27_mae": cl27_mae, "cl27_r": cl27_r, "cl27_sgn": cl27_sgn, "cl27_t1": cl27_t1,
        "cl31_n": int(m_cl31.sum()), "cl31_mae": cl31_mae, "cl31_sgn": cl31_sgn, "cl31_t1": cl31_t1,
        "t1r": t1r, "exp": exp, "opt": opt, "kl13": kl13, "comp": comp,
    }


@torch.no_grad()
def fit_ols_v25(model: Aoi64V25SwarP32, tr: dict, va18: dict, device: torch.device):
    """Exact 2-Bucket 5-Family & 3-Family Endgame OLS fit directly on SWAR-14 tr/va18 tensors."""
    model.eval()
    qt1 = torch.tensor(1.0, device=device)
    m_tr = (tr["empties"] >= 10.0) & (tr["empties"] <= 26.0) & tr["eg_ok"]
    idx = torch.where(m_tr)[0]
    Xs, Ys, Es = [], [], []
    for s in range(0, len(idx), 16384):
        bi = idx[s:s+16384]
        ps, _, _ = model.compute_pat_sums(tr["swar16"][bi].float(), qt1)
        eg12 = torch.cat([ps, tr["eg7"][bi]], dim=1)
        Xs.append(eg12.cpu().numpy())
        Ys.append(tr["value"][bi].cpu().numpy())
        Es.append(tr["empties"][bi].cpu().numpy())
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(Ys, axis=0)
    e = np.concatenate(Es, axis=0)
    t = np.clip((e - 10.0) / 16.0, 0.0, 1.0)[:, None]

    # Validation eval on va18 emp=10..26
    m_va = (va18["empties"] >= 10.0) & (va18["empties"] <= 26.0)
    vi = torch.where(m_va)[0]
    ps_v, _, _ = model.compute_pat_sums(va18["swar16"][vi].float(), qt1)
    Xv = torch.cat([ps_v, va18["eg7"][vi]], dim=1).cpu().numpy()
    yv = va18["value"][vi].cpu().numpy()
    ev = va18["empties"][vi].cpu().numpy()
    tv = np.clip((ev - 10.0) / 16.0, 0.0, 1.0)[:, None]

    def solve_2b(X_tr, X_va):
        Phi_tr = np.concatenate([(1.0 - t) * X_tr, t * X_tr], axis=1)
        Phi_va = np.concatenate([(1.0 - tv) * X_va, tv * X_va], axis=1)
        A = Phi_tr.T @ Phi_tr + 1e-3 * np.eye(Phi_tr.shape[1])
        b = Phi_tr.T @ y
        w = np.linalg.solve(A, b)
        pred = Phi_va @ w
        r_all = float(np.sqrt(np.mean((pred - yv) ** 2)))
        m18 = (ev >= 18) & (ev <= 21)
        m22 = (ev >= 22) & (ev <= 26)
        r18 = float(np.sqrt(np.mean((pred[m18] - yv[m18]) ** 2)))
        r22 = float(np.sqrt(np.mean((pred[m22] - yv[m22]) ** 2)))
        return w, r_all, r18, r22

    w5 = solve_2b(X, Xv)
    cols3 = [0, 1, 2, 5, 6, 7, 8, 9, 10, 11]
    w3 = solve_2b(X[:, cols3], Xv[:, cols3])
    return w5, w3, len(y)


def gentle_focal_mult(yv: torch.Tensor, w_close: float = 1.40, w_blow: float = 0.85) -> torch.Tensor:
    av = yv.abs()
    w = torch.where(av <= 6.0, torch.full_like(av, w_close),
                    torch.where(av <= 16.0, torch.ones_like(av), torch.full_like(av, w_blow)))
    return w / w.mean().clamp_min(1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-rand", type=str, default="", help="CPU-only: export random-init OX25 bin & verify 8-way D4")
    ap.add_argument("--corpus", type=str, default="results/v9_p2/v9_train.v6train")
    ap.add_argument("--softq-corpora", type=str,
                    default="data/corpus_v7_s7_mcts_d14_softq.bin,results/v9_p2/corpus_v24_l12_hint64.bin")
    ap.add_argument("--close-d16-bin", type=str,
                    default="results/v9_p2/corpus_v28_close_d16.bin")
    ap.add_argument("--deep-d18-bin", type=str, default="", help="Optional V29 deep L17/L18 competitive corpus")
    ap.add_argument("--extra-val-corpora", type=str,
                    default="results/v9_p2/corpus_v19_l16_mid.bin,results/v9_p2/corpus_v21_l14_mid.bin")
    ap.add_argument("--out-bin", type=str, default="")
    ap.add_argument("--out-pt", type=str, default="")
    ap.add_argument("--init-pt", type=str, default="", help="Optional shared-basin warm-start .pt for Aurel-style corridor souping")
    ap.add_argument("--save-preqat-pt", type=str, default="", help="Optional path to save EMA state_dict right before qat_start")
    ap.add_argument("--epochs", type=int, default=76)
    ap.add_argument("--qat-start", type=int, default=62)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--bs-sq", type=int, default=256)
    ap.add_argument("--bs-close-d16", type=int, default=256)
    ap.add_argument("--bs-deep-d18", type=int, default=256)
    ap.add_argument("--bs-extra", type=int, default=1024)
    ap.add_argument("--w-sq", type=float, default=0.40)
    ap.add_argument("--w-close-d16", type=float, default=0.45)
    ap.add_argument("--w-deep-d18", type=float, default=1.00)
    ap.add_argument("--w-extra", type=float, default=0.70)
    ap.add_argument("--pol-v9-mult", type=float, default=1.18)
    ap.add_argument("--huber-beta", type=float, default=1.5)
    ap.add_argument("--focal-close", type=float, default=1.00)
    ap.add_argument("--focal-blow", type=float, default=1.00)
    ap.add_argument("--opt-mode", type=str, default="adamw_cosine", choices=["adamw_cosine", "mp2s_wsd"])
    ap.add_argument("--lr", type=float, default=9.5e-3)
    ap.add_argument("--mp2s-lr-mult", type=float, default=0.40)
    ap.add_argument("--wsd-stable-frac", type=float, default=0.40)
    ap.add_argument("--pat-wd", type=float, default=4.0e-3)
    ap.add_argument("--oth-wd", type=float, default=2.0e-4)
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
        m = Aoi64V25SwarP32().to(dev_cpu).eval()
        with torch.no_grad():
            for p in m.parameters():
                if p.abs().max() < 1e-6:
                    p.normal_(0.0, 0.05)
            m.f0_lo.data.normal_(0.0, 0.25)
            m.f0_hi.data.normal_(0.0, 0.25)
        nb, nsc, raw_i16 = m.q115_byte_size()
        assert nb == 65104 and nb <= 65331 and nsc == 73
        raw_v18 = load_corpus("data/val_d18.bin")
        P16 = raw_v18["P"][:16].numpy().view(np.uint64)
        O16 = raw_v18["O"][:16].numpy().view(np.uint64)
        sub = {k: v[:16] for k, v in raw_v18.items() if isinstance(v, (np.ndarray, torch.Tensor)) and len(v) >= 16}
        va_sub = prep_gpu_v25(sub, P16, O16, dev_cpu, masks_cpu)
        with torch.no_grad():
            v0, w0, p0, _ = m(va_sub["swar16"].float(), va_sub["glob"], va_sub["empties"], va_sub["eg7"], qat=True)
            dv = dw = dp = 0.0
            for sy in range(1, 8):
                # Test TRUE board-level D4 transform via swar_feats_v25.hpp!
                Ps = np.array([apply_d4_bb_np(int(x), sy) for x in P16], dtype=np.uint64)
                Os = np.array([apply_d4_bb_np(int(x), sy) for x in O16], dtype=np.uint64)
                sw_s = torch.from_numpy(extract_swar16_np(Ps, Os)).float()
                vs, ws, ps, _ = m(sw_s, va_sub["glob"], va_sub["empties"], va_sub["eg7"], qat=True)
                ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
                dv = max(dv, float((v0 - vs).abs().max()))
                dw = max(dw, float((w0 - ws).abs().max()))
                dp = max(dp, float((p0 - ps_inv).abs().max()))
        assert dv < 1e-3 and dw < 1e-3 and dp < 1e-3, f"D4 FAIL dv={dv} dw={dw} dp={dp}"
        sz = export_v25_q115_bin(m, args.export_rand)
        print(f"[V25-SWAR16-P32 CPU Export PASS] {args.export_rand}: {sz:,} B ({sz/1024:.3f} KB <= 63.800 KB), "
              f"raw_i16={raw_i16}, scales={nsc}/80 | TRUE-BOARD D4 dv={dv:.2e} dw={dw:.2e} dp={dp:.2e}", flush=True)
        return

    assert args.out_bin, "--out-bin is required for training"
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
    # Gentle Focal Weighting (1.40x |v|<=6, 1.00x 7..16, 0.85x >16)
    tr["w_val"] = tr["w_val"] * gentle_focal_mult(tr["value"], args.focal_close, args.focal_blow)

    # Load 40,070 dense hint-64 Soft-Q boards with SWAR-14
    Ps, Os, mvs, vals, emps, qs = [], [], [], [], [], []
    for pth in [p.strip() for p in args.softq_corpora.split(",") if p.strip()]:
        if not os.path.isfile(pth):
            continue
        d = load_softq_corpus(pth)
        Ps.append(d["P"].numpy().view(np.uint64))
        Os.append(d["O"].numpy().view(np.uint64))
        mvs.append(d["move"])
        vals.append(d["value"])
        emps.append(d["empties"])
        qs.append(d["q"])
    sq_P = np.concatenate(Ps); sq_O = np.concatenate(Os)
    sq_data = prep_gpu_v25({
        "P": torch.from_numpy(sq_P.view(np.int64).copy()),
        "O": torch.from_numpy(sq_O.view(np.int64).copy()),
        "move": torch.cat(mvs),
        "value": torch.cat(vals),
        "empties": torch.cat(emps),
    }, sq_P, sq_O, device, masks)
    sq_data["q_all"] = torch.cat(qs).reshape(-1, 8, 8).to(device)
    sq_data["N"] = len(sq_P)
    print(f"[V25 SoftQ] Loaded {sq_data['N']:,} dense hint-64 Soft-Q recs (SWAR-14)", flush=True)

    # Load 36,000 crisp d16 close-game boards with SWAR-16
    cd16 = None
    if args.close_d16_bin and os.path.isfile(args.close_d16_bin):
        arr = np.fromfile(args.close_d16_bin, dtype=V28_CLOSE_DT)
        cd16 = prep_gpu_v25({
            "P": torch.from_numpy(arr["P"].view(np.int64).copy()),
            "O": torch.from_numpy(arr["O"].view(np.int64).copy()),
            "move": torch.from_numpy(arr["move"].astype(np.int64)),
            "value": torch.from_numpy(arr["val"].astype(np.float32)),
            "empties": torch.from_numpy(arr["empties"].astype(np.float32)),
        }, arr["P"].copy(), arr["O"].copy(), device, masks)
        cd16["N"] = len(arr)
        print(f"[V25 Close-d16] Loaded {cd16['N']:,} crisp d16 close-game recs (SWAR-16)", flush=True)

    # Load V29 deep L17/L18 competitive boards with SWAR-16
    dd18 = None
    if args.deep_d18_bin and os.path.isfile(args.deep_d18_bin):
        arr = np.fromfile(args.deep_d18_bin, dtype=V28_CLOSE_DT)
        dd18 = prep_gpu_v25({
            "P": torch.from_numpy(arr["P"].view(np.int64).copy()),
            "O": torch.from_numpy(arr["O"].view(np.int64).copy()),
            "move": torch.from_numpy(arr["move"].astype(np.int64)),
            "value": torch.from_numpy(arr["val"].astype(np.float32)),
            "empties": torch.from_numpy(arr["empties"].astype(np.float32)),
        }, arr["P"].copy(), arr["O"].copy(), device, masks)
        dd18["N"] = len(arr)
        print(f"[V25 Deep-d18] Loaded {dd18['N']:,} deep L17/L18 competitive recs (SWAR-16)", flush=True)

    # Load 179.5K v19+v21 l=14 extra value boards with SWAR-14 (exact 24-byte V5/V21 struct!)
    V21_DT = np.dtype([
        ("P", "<u8"), ("O", "<u8"), ("move", "i1"), ("val", "i1"),
        ("empties", "u1"), ("game_res", "i1"), ("num_legal", "u1"), ("flags", "u1"), ("gid", "<u2"),
    ])
    arrs_ex = []
    for pth in [p.strip() for p in args.extra_val_corpora.split(",") if p.strip()]:
        if os.path.isfile(pth):
            arrs_ex.append(np.fromfile(pth, dtype=V21_DT))
    ex = None
    if arrs_ex:
        raw_ex_np = np.concatenate(arrs_ex, axis=0)
        is_off_np = (raw_ex_np["flags"] & 8) != 0
        v_eval = raw_ex_np["val"].astype(np.float32)
        v_res  = raw_ex_np["game_res"].astype(np.float32)
        y_ex   = np.where(is_off_np, 0.85 * v_eval + 0.15 * v_res, 0.75 * v_eval + 0.25 * v_res).astype(np.float32)
        ex_P = raw_ex_np["P"].copy(); ex_O = raw_ex_np["O"].copy()
        ex = prep_gpu_v25({
            "P": torch.from_numpy(ex_P.view(np.int64).copy()),
            "O": torch.from_numpy(ex_O.view(np.int64).copy()),
            "move": torch.from_numpy(raw_ex_np["move"].astype(np.int64)),
            "value": torch.from_numpy(y_ex),
            "empties": torch.from_numpy(raw_ex_np["empties"].astype(np.float32)),
        }, ex_P, ex_O, device, masks)
        is_off = torch.from_numpy(is_off_np).to(device)
        ex["w_ex"] = torch.where(is_off, torch.full_like(ex["empties"], 0.65), torch.ones_like(ex["empties"]))
        ex["w_ex"] = ex["w_ex"] * gentle_focal_mult(ex["value"], args.focal_close, args.focal_blow)
        ex["N"] = len(ex_P)
        print(f"[V25 Extra-Val] Loaded {ex['N']:,} l=14/l=12 Value+WDL recs (SWAR-16, offpol={int(is_off_np.sum()):,})", flush=True)

    # Validation sets (val_d18 + SoftQ500) with SWAR-14
    raw_v18 = load_corpus("data/val_d18.bin")
    va18 = prep_gpu_v25(raw_v18, raw_v18["P"].numpy().view(np.uint64), raw_v18["O"].numpy().view(np.uint64), device, masks)

    val500_npz = dict(np.load(VAL500_NPZ))
    v5_P = val500_npz["P"].astype(np.uint64)
    v5_O = val500_npz["O"].astype(np.uint64)
    va500 = prep_gpu_v25({
        "P": torch.from_numpy(v5_P.view(np.int64).copy()),
        "O": torch.from_numpy(v5_O.view(np.int64).copy()),
        "move": torch.from_numpy(val500_npz["bm_val18"].astype(np.int64)),
        "value": torch.from_numpy(val500_npz["val_val18"].astype(np.float32)),
        "empties": torch.from_numpy(val500_npz["emp"].astype(np.float32)),
    }, v5_P, v5_O, device, masks)
    va500["q_all"] = torch.from_numpy(val500_npz["q_d16"].astype(np.float32)).reshape(len(v5_P), 64).to(device)
    print(f"[V25-SWAR14] All corpora + SWAR-14 features ready on GPU in {time.time()-t0:.1f}s!", flush=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = Aoi64V25SwarP32().to(device)
    if args.init_pt and os.path.isfile(args.init_pt):
        ck_init = torch.load(args.init_pt, map_location=device, weights_only=False)
        sd_init = ck_init["model"] if isinstance(ck_init, dict) and "model" in ck_init else ck_init
        model.load_state_dict(sd_init)
        print(f"  [OX25 Warm-Start] Loaded shared-basin init checkpoint: {args.init_pt}", flush=True)
    nb, nsc, _ = model.q115_byte_size()
    assert nb == 65104 and nb <= 65331 and nsc == 73

    # Verify exact 8-way D4 equivariance on GPU
    model.eval()
    with torch.no_grad():
        sw0 = va18["swar16"][:16].float(); gl0 = va18["glob"][:16]; em0 = va18["empties"][:16]; eg0 = va18["eg7"][:16]
        v0, w0, p0, _ = model(sw0, gl0, em0, eg0, qat=True)
        dv = dw = dp = 0.0
        for sy in range(1, 8):
            vs, ws, ps, _ = model(apply_d4(sw0, sy), gl0, em0, eg0, qat=True)
            ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
            dv = max(dv, float((v0 - vs).abs().max()))
            dw = max(dw, float((w0 - ws).abs().max()))
            dp = max(dp, float((p0 - ps_inv).abs().max()))
        assert dv < 1e-3 and dw < 1e-3 and dp < 1e-3, f"D4 FAIL dv={dv} dw={dw} dp={dp}"
    print(f"=== [Aoi-64 V25c-SWAR16 ('OX25')] bytes={nb:,} B ({nb/1024:.3f} KB, {nsc}/80 sc) | D4 dv={dv:.1e} dp={dp:.1e} | "
          f"opt={args.opt_mode} focal=({args.focal_close:.2f},{args.focal_blow:.2f}) | ep={args.epochs} QAT>={args.qat_start} ===", flush=True)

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
        elif args.opt_mode == "mp2s_wsd" and ((n == "stem_w") or (n.startswith("blocks.") and (n.endswith(".pw1_w") or n.endswith(".pw2_w")))):
            mp2s_params.append(p)
        else:
            oth_params.append(p)
    print(f"  [Optimizer] mode={args.opt_mode} | MP2S={len(mp2s_params)} | AdamW pat={len(pat_params)} f0={len(f0_params)} oth={len(oth_params)}", flush=True)

    opt_mp2s = MP2SOptimizer(mp2s_params, lr=args.lr * args.mp2s_lr_mult, momentum=0.92, weight_decay=args.oth_wd, eps=1e-3, ns_iters=10) if mp2s_params else None
    opt_adam = torch.optim.AdamW([
        {"params": oth_params, "lr": args.lr,        "weight_decay": args.oth_wd},
        {"params": pat_params, "lr": args.lr * 1.25, "weight_decay": args.pat_wd},
        {"params": f0_params,  "lr": args.lr * 0.20, "weight_decay": 1.0e-3},
    ], betas=(0.9, 0.98))

    spe = max(1, N_all // args.bs)
    n_drop = spe * args.bs
    total_steps = args.epochs * spe
    min_lr_frac = 6.0e-5 / args.lr

    if args.opt_mode == "adamw_cosine":
        def lr_lam(step: int) -> float:
            w = min(350, max(30, total_steps // 16))
            if step < w:
                return float(step + 1) / float(w)
            prog = (step - w) / float(max(1, total_steps - w))
            return min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    else:
        w_steps = max(30, int(0.05 * total_steps))
        cool_start = int((0.05 + args.wsd_stable_frac) * total_steps)
        def lr_lam(step: int) -> float:
            if step < w_steps:
                return float(step + 1) / float(w_steps)
            if step < cool_start:
                return 1.0
            q = min(1.0, max(0.0, float(step - cool_start) / float(max(1, total_steps - cool_start))))
            return min_lr_frac + (1.0 - min_lr_frac) * (1.0 - math.sqrt(q))

    sched_mp2s = torch.optim.lr_scheduler.LambdaLR(opt_mp2s, lr_lam) if opt_mp2s is not None else None
    sched_adam = torch.optim.lr_scheduler.LambdaLR(opt_adam, lr_lam)

    T_kl = 1.25; T_kl2 = T_kl * T_kl
    best_sel = 1e9; best_state = None; best_ep = 0; gstep = 0
    swa_sum = None; swa_cnt = 0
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
            if args.save_preqat_pt:
                os.makedirs(os.path.dirname(os.path.abspath(args.save_preqat_pt)), exist_ok=True)
                torch.save({"model": {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}, "ep": ep - 1}, args.save_preqat_pt)
                print(f"  [V25 Pre-QAT Snapshot @ ep={ep-1}] Saved shared-basin corridor ckpt -> {args.save_preqat_pt}", flush=True)
            model.f0_lo.data.copy_(ema_model.f0_lo.data)
            model.f0_hi.data.copy_(ema_model.f0_hi.data)
            model.f0_lo.requires_grad_(False)
            model.f0_hi.requires_grad_(False)
            print(f"  [V25 Carrier Freeze @ ep={ep}] Froze EMA-smoothed 48B f0_lo/f0_hi for Late-QAT (zero shock!)", flush=True)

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
            sws = [sw]; gls = [gl]; ems = [em]; egs = [eg7]

            Bsq = 0
            if args.bs_sq > 0:
                s_idx = torch.randint(0, sq_data["N"], (args.bs_sq,), device=device)
                ssw = sq_data["swar16"][s_idx].float(); sgl = sq_data["glob"][s_idx]
                sem = sq_data["empties"][s_idx]; seg7 = sq_data["eg7"][s_idx]
                syv = sq_data["value"][s_idx].float(); sq_q = sq_data["q_all"][s_idx].float()
                ssw, _, sq_q_flat, _ = aug_d4_batch(ssw, None, sq_q, None)
                sws.append(ssw); gls.append(sgl); ems.append(sem); egs.append(seg7)
                Bsq = ssw.shape[0]

            Bex = 0
            if ex is not None and args.bs_extra > 0 and args.w_extra > 0:
                e_idx = torch.randint(0, ex["N"], (args.bs_extra,), device=device)
                esw = ex["swar16"][e_idx].float(); egl = ex["glob"][e_idx]
                eem = ex["empties"][e_idx]; eeg7 = ex["eg7"][e_idx]
                eyv = ex["value"][e_idx]; ew = ex["w_ex"][e_idx]
                esw, _, _, _ = aug_d4_batch(esw)
                sws.append(esw); gls.append(egl); ems.append(eem); egs.append(eeg7)
                Bex = esw.shape[0]

            Bcd = 0
            if cd16 is not None and args.bs_close_d16 > 0 and args.w_close_d16 > 0:
                c_idx = torch.randint(0, cd16["N"], (args.bs_close_d16,), device=device)
                csw = cd16["swar16"][c_idx].float(); cgl = cd16["glob"][c_idx]
                cem = cd16["empties"][c_idx]; ceg7 = cd16["eg7"][c_idx]
                cmv = cd16["move"][c_idx]; cyv = cd16["value"][c_idx]
                csw, cmv_aug, _, _ = aug_d4_batch(csw, cmv, None, None)
                sws.append(csw); gls.append(cgl); ems.append(cem); egs.append(ceg7)
                Bcd = csw.shape[0]

            Bdd = 0
            if dd18 is not None and args.bs_deep_d18 > 0 and args.w_deep_d18 > 0:
                d_idx = torch.randint(0, dd18["N"], (args.bs_deep_d18,), device=device)
                dsw = dd18["swar16"][d_idx].float(); dgl = dd18["glob"][d_idx]
                dem = dd18["empties"][d_idx]; deg7 = dd18["eg7"][d_idx]
                dmv = dd18["move"][d_idx]; dyv = dd18["value"][d_idx]
                dsw, dmv_aug, _, _ = aug_d4_batch(dsw, dmv, None, None)
                sws.append(dsw); gls.append(dgl); ems.append(dem); egs.append(deg7)
                Bdd = dsw.shape[0]

            sw_cat = torch.cat(sws, dim=0); gl_cat = torch.cat(gls, dim=0)
            em_cat = torch.cat(ems, dim=0); eg_cat = torch.cat(egs, dim=0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pv_all, wl_all, pol_all, peg_all = train_fn(sw_cat, gl_cat, em_cat, eg_cat, qat=uq)
            pv_all, wl_all, pol_all, peg_all = pv_all.float(), wl_all.float(), pol_all.float(), peg_all.float()

            pred_v = pv_all[:Bp]; win_l = wl_all[:Bp]; pol_l = pol_all[:Bp]; pred_eg = peg_all[:Bp]
            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=args.huber_beta, reduction="none") * w_val).mean()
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
            loss = loss_v + loss_kd_v + 1.20 * loss_w + loss_vw_cons + loss_kd_w + args.pol_v9_mult * (pol_per_b * w_pol).mean() + args.eg_weight * loss_eg

            if Bsq > 0:
                spv = pv_all[Bp:Bp + Bsq]; swl = wl_all[Bp:Bp + Bsq]; spol = pol_all[Bp:Bp + Bsq]; speg = peg_all[Bp:Bp + Bsq]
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
                sfw = gentle_focal_mult(syv, args.focal_close, args.focal_blow)
                sloss_v = (F.smooth_l1_loss(spv, syv, beta=args.huber_beta, reduction="none") * sfw).mean()
                sy_win = torch.where(syv > 0, torch.ones_like(syv), torch.where(syv < 0, torch.zeros_like(syv), torch.full_like(syv, 0.5)))
                sloss_w = (F.binary_cross_entropy_with_logits(swl, sy_win, reduction="none") * sfw).mean()
                sloss_cons = F.binary_cross_entropy_with_logits(swl, torch.sigmoid(spv.detach() * 0.25)) * 0.08
                seg_m = ((sem >= 10.0) & (sem <= 26.0)).float()
                sloss_eg = (F.smooth_l1_loss(speg, syv, beta=2.0, reduction="none") * seg_m).sum() / (seg_m.sum() + 1e-6)
                loss = loss + args.w_sq * (sloss_v + 1.20 * sloss_w + sloss_cons + 1.10 * skl_sq20.mean() + 0.35 * sreg.mean() + args.eg_weight * sloss_eg)

            if Bex > 0:
                o_ex = Bp + Bsq
                epv = pv_all[o_ex:o_ex + Bex]; ewl = wl_all[o_ex:o_ex + Bex]; epeg = peg_all[o_ex:o_ex + Bex]
                ey_win = torch.where(eyv > 0, torch.ones_like(eyv), torch.where(eyv < 0, torch.zeros_like(eyv), torch.full_like(eyv, 0.5)))
                eloss_v = (F.smooth_l1_loss(epv, eyv, beta=args.huber_beta, reduction="none") * ew).mean()
                eloss_w = (F.binary_cross_entropy_with_logits(ewl, ey_win, reduction="none") * ew).mean()
                eeg_m = ((eem >= 10.0) & (eem <= 26.0)).float()
                eloss_eg = (F.smooth_l1_loss(epeg, eyv, beta=2.0, reduction="none") * eeg_m).sum() / (eeg_m.sum() + 1e-6)
                loss = loss + args.w_extra * (eloss_v + 1.20 * eloss_w + args.eg_weight * eloss_eg)

            if Bcd > 0:
                o_cd = Bp + Bsq + Bex
                cpv = pv_all[o_cd:o_cd + Bcd]; cwl = wl_all[o_cd:o_cd + Bcd]; cpol = pol_all[o_cd:o_cd + Bcd]
                cy_win = torch.where(cyv > 0, torch.ones_like(cyv), torch.where(cyv < 0, torch.zeros_like(cyv), torch.full_like(cyv, 0.5)))
                closs_v = F.smooth_l1_loss(cpv, cyv, beta=args.huber_beta)
                closs_w = F.binary_cross_entropy_with_logits(cwl, cy_win)
                closs_cons = F.binary_cross_entropy_with_logits(cwl, torch.sigmoid(cpv.detach() * 0.25)) * 0.08
                cleg = csw[:, 2].reshape(-1, 64) > 0.5
                cml = cpol.masked_fill(~cleg, -1e9)
                closs_ce = F.cross_entropy(cml, cmv_aug)
                loss = loss + args.w_close_d16 * (closs_v + 1.20 * closs_w + closs_cons + 0.50 * closs_ce)

            if Bdd > 0:
                o_dd = Bp + Bsq + Bex + Bcd
                dpv = pv_all[o_dd:o_dd + Bdd]; dwl = wl_all[o_dd:o_dd + Bdd]; dpol = pol_all[o_dd:o_dd + Bdd]; dpeg = peg_all[o_dd:o_dd + Bdd]
                dy_win = torch.where(dyv > 0, torch.ones_like(dyv), torch.where(dyv < 0, torch.zeros_like(dyv), torch.full_like(dyv, 0.5)))
                dloss_v = F.smooth_l1_loss(dpv, dyv, beta=args.huber_beta)
                dloss_w = F.binary_cross_entropy_with_logits(dwl, dy_win)
                dloss_cons = F.binary_cross_entropy_with_logits(dwl, torch.sigmoid(dpv.detach() * 0.25)) * 0.08
                dleg = dsw[:, 2].reshape(-1, 64) > 0.5
                dml = dpol.masked_fill(~dleg, -1e9)
                dloss_ce = F.cross_entropy(dml, dmv_aug)
                deg_m = ((dem >= 10.0) & (dem <= 26.0)).float()
                dloss_eg = (F.smooth_l1_loss(dpeg, dyv, beta=2.0, reduction="none") * deg_m).sum() / (deg_m.sum() + 1e-6)
                loss = loss + args.w_deep_d18 * (dloss_v + 1.20 * dloss_w + dloss_cons + 0.50 * dloss_ce + args.eg_weight * dloss_eg)

            if opt_mp2s is not None:
                opt_mp2s.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            if opt_mp2s is not None:
                opt_mp2s.step()
            opt_adam.step()
            if sched_mp2s is not None:
                sched_mp2s.step()
            sched_adam.step()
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

        if ep in (1, 15, 30, 45, 55, args.qat_start) or (ep >= args.qat_start + 2 and (ep % 3 == 0 or ep == args.epochs)):
            ev = evaluate_v25(ema_model, va18, va500, qat=True)
            mark = ""
            if ep >= args.qat_start + 2 and ev["comp"] < best_sel:
                best_sel = ev["comp"]; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            cur_lr = sched_adam.get_last_lr()[0]
            print(f"  [OX25] ep={ep:2d} ({(time.time()-t_loop)/60:.2f}m, lr={cur_lr:.2e}) | MAE23={ev['mae23']:.3f} Close27={ev['cl27_mae']:.3f}({ev['cl27_sgn']:.1f}%) | "
                  f"MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} | Win23={ev['win23']:.2f}% T1_23={ev['t1_23']:.2f}% T1={ev['t1']:.2f}% | "
                  f"SQ: T1R={ev['t1r']:.3f} Exp={ev['exp']:.3f} Opt={ev['opt']:.1f}% KL1.3={ev['kl13']:.3f} | c={ev['comp']:.4f}{mark}", flush=True)

    train_min = (time.time() - t_loop) / 60.0
    if best_state is not None:
        ema_model.load_state_dict(best_state)
    if swa_sum is not None and swa_cnt >= 2:
        swa_state = {k: (v / float(swa_cnt)).to(ema_model.state_dict()[k].dtype) for k, v in swa_sum.items()}
        ema_model.load_state_dict(swa_state)
        ev_swa = evaluate_v25(ema_model, va18, va500, qat=True)
        print(f"  [OX25 Tail-SWA ({swa_cnt} snaps)] MAE23={ev_swa['mae23']:.3f} MID={ev_swa['mid_r']:.3f} LA={ev_swa['la_r']:.3f} Exp={ev_swa['exp']:.3f} c={ev_swa['comp']:.4f} (vs best={best_sel:.4f})", flush=True)
        if ev_swa["comp"] >= best_sel and best_state is not None:
            ema_model.load_state_dict(best_state)
        else:
            best_sel = ev_swa["comp"]
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    ev_q = evaluate_v25(ema_model, va18, va500, qat=True)
    ev_f = evaluate_v25(ema_model, va18, va500, qat=False)
    sz = export_v25_q115_bin(ema_model, args.out_bin)
    (w24_5, r5_all, r5_18, r5_22), (w20_3, r3_all, r3_18, r3_22), n_ols = fit_ols_v25(ema_model, tr, va18, device)
    if args.out_pt:
        torch.save({"model": ema_model.state_dict(), "ev_q": ev_q, "ols5": w24_5, "ols3": w20_3, "best_ep": best_ep}, args.out_pt)

    print(f"\n=== [Aoi-64 V25-SWAR14-MP2S ('OX25') COMPLETE ({sz:,} B = {sz/1024:.3f} KB, {train_min:.2f}m, best_ep={best_ep})] ===", flush=True)
    print(f"  Exported: {args.out_bin}", flush=True)
    print(f"  val_d18 (Q1.15, emp>=23): MAE23={ev_q['mae23']:.3f} [47+:{ev_q['mae_op']:.3f}({ev_q['sv_op']:.1f}%) 39-46:{ev_q['mae_em']:.3f}({ev_q['sv_em']:.1f}%) "
          f"33-38:{ev_q['mae_cm']:.3f}({ev_q['sv_cm']:.1f}%) 28-32:{ev_q['mae_lm']:.3f}({ev_q['sv_lm']:.1f}%) 23-27:{ev_q['mae_pe']:.3f}({ev_q['sv_pe']:.1f}%)]", flush=True)
    print(f"  Close-Game (|v|<=6, emp>=27, n={ev_q['cl27_n']}): MAE={ev_q['cl27_mae']:.3f} RMSE={ev_q['cl27_r']:.3f} Sign={ev_q['cl27_sgn']:.2f}% T1={ev_q['cl27_t1']:.2f}% | "
          f"31..38 (n={ev_q['cl31_n']}): MAE={ev_q['cl31_mae']:.3f} Sign={ev_q['cl31_sgn']:.2f}% T1={ev_q['cl31_t1']:.2f}%", flush=True)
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
