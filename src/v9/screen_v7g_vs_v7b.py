#!/usr/bin/env python3
"""
V9 Pillar 3 Screen — Head-to-Head Apples-to-Apples Benchmark:
  - V7-B (baseline, 65,024 B = 63.500 KB, 71 scales):
      5 Blks C=32 PW=[64,64,64,48,48], POL_H=16, VAL_H=24
  - V7-G (Carbon Global-Board + Channel-SE FiLM Bus, 65,328 B = 63.797 KB <= 63.800 KB, 84 scales):
      AX7_HDR: 104 -> 112 (+8 i16, 88 scale slots)
      VAL_H:    24 -> 16  (-1,088 i16, HAS_H1=false -> -1.2 us)
      + glob_w[8, 32]     (+256 i16, +1 sc): g_ctx[0..7] = hswish(glob_w @ aux32)
      + 5x Block SE-FiLM  (+720 i16, +10 sc): s[0..1] = hswish(se_w1[2,40] @ [gm, g_ctx]) -> d_gamma = se_w2[32,2] @ s
      + Policy SE+Global  (+256 i16, +2 sc): pol_xm_w1[4,32] + pol_ctx_w2[16,8] -> b_0[0..15]
      Total: 32,664 i16 = 65,328 B (63.797 KB <= 65,331 B, 16B aligned!)

Uses fast 64x64 orbit-matrix bmm for D4-3 DW3x3 (100x faster than MIOpen depthwise conv)
and identical S7.3 corpus, seed, Q1.15 Late-QAT, and dual evaluation (val_d18 + SoftQ500 + val_d12).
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

from train_v2 import load_corpus, quantize_tensor_q115
from train_v3 import build_d4_orbit_map, build_edge_mask, build_extra_global_masks, phase_buckets_4
from train_v4 import build_exact_canon_tables, prep_gpu_v4
from train_v5_osr5 import PAT_SQS_26
from train_h13 import apply_d4, invert_d4_pol
from train_h21_softq import VAL500_NPZ

S73_V6TRAIN = "results/v7_s73/s73_train.v6train"
V6TRAIN_MAGIC = 0x5436564F
REC_IS_D10  = 1 << 0
REC_IS_D9   = 1 << 1
REC_IS_DEEP = 1 << 2
REC_EG_OK   = 1 << 3

TRAIN_REC_DTYPE = np.dtype([
    ("P",       "<u8"),
    ("O",       "<u8"),
    ("move",    "i1"),
    ("value",   "i1"),
    ("empties", "u1"),
    ("flags",   "u1"),
    ("w_val",   "<f4"),
    ("w_pol",   "<f4"),
    ("t_val_w", "<f4"),
    ("t_val",   "<f4"),
    ("t_win",   "<f4"),
    ("t_pol",   "<u2", (64,)),
    ("q_soft",  "i1",  (64,)),
    ("pad",     "u1",  (8,)),
], align=False)


def q115_ste_soft(w: torch.Tensor, qat_on: torch.Tensor) -> torch.Tensor:
    max_abs = w.detach().abs().amax().clamp(min=1e-4)
    scale_f16 = max_abs.to(torch.float16).to(torch.float32)
    step = scale_f16 / 32768.0
    q = torch.round(w / step).clamp(-32767.0, 32767.0)
    w_q = q * step
    return w + qat_on.to(w.dtype) * (w_q - w).detach()


def _as_qat_tensor(qat, device) -> torch.Tensor:
    if isinstance(qat, torch.Tensor):
        return qat
    return torch.tensor(1.0 if qat else 0.0, device=device, dtype=torch.float32)


def load_v6train(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        hdr = f.read(64)
        magic, ver, n_recs = struct.unpack_from("<IIQ", hdr, 0)
        assert magic == V6TRAIN_MAGIC, f"Bad magic {hex(magic)}"
        recs = np.frombuffer(f.read(), dtype=TRAIN_REC_DTYPE, count=n_recs).copy()
    assert len(recs) == n_recs
    return recs


def build_d43_adj_matrices():
    """Exact 64x64 adjacency matrices for D4-3 DW3x3: [center, ortho4, diag4]."""
    M = torch.zeros((3, 64, 64), dtype=torch.float32)
    for r in range(8):
        for c in range(8):
            i = r * 8 + c
            M[0, i, i] = 1.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    M[1, i, nr * 8 + nc] = 1.0
            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    M[2, i, nr * 8 + nc] = 1.0
    return M.reshape(3, 4096)


class AxialFiLMBlock(nn.Module):
    def __init__(self, C: int, pw_h: int, se_mode: int = 0):
        super().__init__()
        self.C = C
        self.pw_h = pw_h
        self.se_mode = se_mode  # 0=none, 1=v7g(unbounded), 2=v7g2(bounded 0.5*tanh, zero-init se_w2)

        self.rms_g  = nn.Parameter(torch.ones(C))
        self.dw_w   = nn.Parameter(torch.randn(C, 3) * 0.25)
        self.ax_w   = nn.Parameter(torch.zeros(2, C))
        self.dw_b   = nn.Parameter(torch.zeros(C))
        self.ph_w   = nn.Parameter(torch.zeros(2, C))
        self.film_g = nn.Parameter(torch.zeros(2, C))
        if se_mode > 0:
            self.se_w1 = nn.Parameter(torch.randn(2, C + 8) * math.sqrt(2.0 / (C + 8)))
            self.se_w2 = nn.Parameter(torch.zeros(C, 2) if se_mode == 2 else (torch.randn(C, 2) * 0.03))
        self.pw1_w  = nn.Parameter(torch.randn(pw_h, C) * math.sqrt(2.0 / C))
        self.pw1_b  = nn.Parameter(torch.zeros(pw_h))
        self.pw2_w  = nn.Parameter(torch.randn(C, pw_h) * math.sqrt(1.0 / pw_h) * 0.5)
        self.pw2_b  = nn.Parameter(torch.zeros(C))

    def export_tensors(self):
        ts = [self.rms_g, self.dw_w, self.ax_w, self.dw_b, self.ph_w, self.film_g]
        if self.se_mode > 0:
            ts.extend([self.se_w1, self.se_w2])
        ts.extend([self.pw1_w, self.pw1_b, self.pw2_w, self.pw2_b])
        return ts

    def forward(self, x: torch.Tensor, ph: torch.Tensor, ph2: torch.Tensor,
                M_flat: torch.Tensor, g_ctx: torch.Tensor, qat: torch.Tensor) -> torch.Tensor:
        # x: [B, 64, C]
        B = x.shape[0]
        C = self.C
        qt = _as_qat_tensor(qat, x.device)

        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        xn = x * inv * q115_ste_soft(self.rms_g, qt).view(1, 1, C)

        # Fast D4-3 DW3x3 via 64x64 orbit bmm
        dw_w = q115_ste_soft(self.dw_w, qt)  # [C, 3]
        W64 = torch.matmul(dw_w.to(xn.dtype), M_flat.to(xn.dtype)).reshape(C, 64, 64)
        dw_out = torch.bmm(xn.permute(2, 0, 1), W64).permute(1, 2, 0)  # [B, 64, C]

        # R=C Axial + Global
        xn8 = xn.view(B, 8, 8, C)
        rs = xn8.sum(dim=2, keepdim=True) * 0.125
        cs = xn8.sum(dim=1, keepdim=True) * 0.125
        gm = xn8.mean(dim=(1, 2))  # [B, C]
        ax_w = q115_ste_soft(self.ax_w, qt)
        ax_out = ((rs + cs) * ax_w[0].view(1, 1, 1, C) + gm.view(B, 1, 1, C) * ax_w[1].view(1, 1, 1, C)).reshape(B, 64, C)

        pre = dw_out + ax_out + q115_ste_soft(self.dw_b, qt).view(1, 1, C)

        fg = q115_ste_soft(self.film_g, qt)
        pw = q115_ste_soft(self.ph_w, qt)
        gamma = 1.0 + ph.unsqueeze(1) * fg[0] + ph2.unsqueeze(1) * fg[1]  # [B, C]
        if self.se_mode == 1:
            se_in = torch.cat([gm, g_ctx], dim=1)  # [B, 40]
            s_se = F.hardswish(F.linear(se_in, q115_ste_soft(self.se_w1, qt)))  # [B, 2]
            d_gamma = F.linear(s_se, q115_ste_soft(self.se_w2, qt))            # [B, C]
            gamma = gamma + d_gamma
        elif self.se_mode == 2:
            se_in = torch.cat([gm, g_ctx, ph.unsqueeze(1), ph2.unsqueeze(1)], dim=1)  # [B, 40]
            s_se = F.hardswish(F.linear(se_in, q115_ste_soft(self.se_w1, qt)))        # [B, 2]
            d_gamma = 0.5 * torch.tanh(F.linear(s_se, q115_ste_soft(self.se_w2, qt))) # [B, C]
            gamma = gamma + d_gamma
        beta = ph.unsqueeze(1) * pw[0] + ph2.unsqueeze(1) * pw[1]              # [B, C]
        u = pre * gamma.unsqueeze(1) + beta.unsqueeze(1)

        h = F.hardswish(F.linear(u, q115_ste_soft(self.pw1_w, qt), q115_ste_soft(self.pw1_b, qt)))
        y = F.linear(h, q115_ste_soft(self.pw2_w, qt), q115_ste_soft(self.pw2_b, qt))
        return x + y


class Aoi64V7Family(nn.Module):
    def __init__(self, variant: str = "v7b"):
        super().__init__()
        assert variant in ("v7b", "v7g", "v7g2")
        self.variant = variant
        self.is_v7g  = (variant == "v7g")
        self.is_v7g2 = (variant == "v7g2")
        self.C = 32
        self.POL_H = 16
        self.VAL_H = 16 if self.is_v7g else (20 if self.is_v7g2 else 24)
        self.HDR_I16 = 112 if self.is_v7g else 104
        self.MAX_SCALES = 88 if self.is_v7g else 80
        self.VAL_IN = 3 * self.C + 31  # 127
        self.ORBITS = 10

        # 3 Core Patterns (6,560 i16 = 13,120 B)
        self.pat_c24  = nn.Parameter(torch.randn(3280) * 0.02)
        self.pat_edge = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_row2 = nn.Parameter(torch.randn(1640) * 0.02)

        # Stem
        self.stem_w     = nn.Parameter(torch.randn(self.C, 16) * math.sqrt(2.0 / 16))
        self.stem_pat_g = nn.Parameter(torch.randn(self.C) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(self.ORBITS, self.C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, self.C))

        # Global Context Bus: aux32 -> g_ctx[8] (v7g) or g_ctx[6] (v7g2)
        if self.is_v7g:
            self.glob_w = nn.Parameter(torch.randn(8, 32) * math.sqrt(2.0 / 32))
        elif self.is_v7g2:
            self.glob_w = nn.Parameter(torch.randn(6, 32) * math.sqrt(2.0 / 32))

        # 5 Axial-FiLM blocks PW=[64,64,64,48,48]
        pws = (64, 64, 64, 48, 48)
        self.blocks = nn.ModuleList([
            AxialFiLMBlock(
                self.C, pw,
                se_mode=(1 if self.is_v7g else (2 if (self.is_v7g2 and bi >= 3) else 0))
            )
            for bi, pw in enumerate(pws)
        ])
        self.final_rms_g = nn.Parameter(torch.ones(self.C))

        # Compact 4-Phase Policy Head
        self.pol_w1      = nn.Parameter(torch.randn(self.POL_H, self.C) * math.sqrt(2.0 / self.C))
        self.pol_pos_b1  = nn.Parameter(torch.zeros(2, self.ORBITS, self.POL_H))
        self.pol_ph_w1   = nn.Parameter(torch.zeros(2, self.POL_H))
        self.pol_film_g1 = nn.Parameter(torch.zeros(2, self.POL_H))
        if self.is_v7g:
            self.pol_xm_w1  = nn.Parameter(torch.randn(4, self.C) * math.sqrt(2.0 / self.C))
            self.pol_ctx_w2 = nn.Parameter(torch.randn(self.POL_H, 8) * 0.03)
        elif self.is_v7g2:
            # Multiplicative motif selector modulating pw2_eff (zero-init!)
            self.pol_xm_w1  = nn.Parameter(torch.randn(2, self.C) * math.sqrt(2.0 / self.C))
            self.pol_ctx_w2 = nn.Parameter(torch.zeros(self.POL_H, 8))
        self.pol_w2      = nn.Parameter(torch.randn(4, self.POL_H) * math.sqrt(1.0 / self.POL_H))
        self.pol_b2      = nn.Parameter(torch.zeros(4))

        # 4-Phase Value + Win Head
        self.val_skip = nn.Parameter(torch.zeros(4, 3))
        self.val_w1   = nn.Parameter(torch.randn(self.VAL_H, self.VAL_IN) * math.sqrt(2.0 / self.VAL_IN))
        self.val_b1   = nn.Parameter(torch.zeros(self.VAL_H))
        self.val_w2   = nn.Parameter(torch.randn(4, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.val_b2   = nn.Parameter(torch.zeros(4))
        self.win_w2   = nn.Parameter(torch.randn(4, self.VAL_H) * math.sqrt(1.0 / self.VAL_H) * 0.5)
        self.win_b2   = nn.Parameter(torch.zeros(4))

        # Auxiliary endgame OLS head (not exported in Q1.15)
        self.aux_eg_lo = nn.Parameter(torch.zeros(10))
        self.aux_eg_hi = nn.Parameter(torch.zeros(10))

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
        self.register_buffer("M_d43_flat", build_d43_adj_matrices())

    def export_tensors(self):
        ts = [
            self.pat_c24, self.pat_edge, self.pat_row2,
            self.stem_w, self.stem_pat_g, self.stem_pos_b, self.stem_ph_w,
        ]
        if self.is_v7g or self.is_v7g2:
            ts.append(self.glob_w)
        for blk in self.blocks:
            ts.extend(blk.export_tensors())
        ts.append(self.final_rms_g)
        ts.extend([self.pol_w1, self.pol_pos_b1, self.pol_ph_w1, self.pol_film_g1])
        if self.is_v7g or self.is_v7g2:
            ts.extend([self.pol_xm_w1, self.pol_ctx_w2])
        ts.extend([
            self.pol_w2, self.pol_b2,
            self.val_skip, self.val_w1, self.val_b1, self.val_w2, self.val_b2, self.win_w2, self.win_b2,
        ])
        return ts

    def q115_byte_size(self):
        ts = self.export_tensors()
        n_scales = len(ts)
        assert n_scales <= self.MAX_SCALES, f"Too many scales ({n_scales} > {self.MAX_SCALES})"
        raw_i16 = self.HDR_I16 + sum(t.numel() for t in ts)
        tot_i16 = ((raw_i16 + 7) // 8) * 8
        return tot_i16 * 2, n_scales, raw_i16

    def compute_pat_sums(self, planes14: torch.Tensor, qat: torch.Tensor):
        B = planes14.shape[0]
        dev = planes14.device
        qt = _as_qat_tensor(qat, dev)
        trits = planes14[:, 0].reshape(B, 64).long() + 2 * planes14[:, 1].reshape(B, 64).long()
        raw = (trits[:, self.pat_sqs] * self.pat_pows.unsqueeze(0)).sum(dim=-1)
        z1 = torch.zeros(1, device=dev, dtype=planes14.dtype)
        def lk1(tbl, lut, sgn, r):
            return torch.cat([z1, q115_ste_soft(tbl, qt)])[lut[r]] * sgn[r]
        v0     = lk1(self.pat_c24,  self.lut_c24, self.sgn_c24, raw[:, 0:8])
        v_edge = lk1(self.pat_edge, self.lut_p8,  self.sgn_p8,  raw[:, 8:12])
        v_row2 = lk1(self.pat_row2, self.lut_p8,  self.sgn_p8,  raw[:, 12:16])
        q24_h, q24_v = v0[:, 0:4], v0[:, 4:8]
        q24_sum = q24_h + q24_v
        q24_max = torch.maximum(q24_h, q24_v)
        p_sums = torch.stack([q24_sum.sum(1), v_edge.sum(1), v_row2.sum(1)], dim=1)
        return p_sums, q24_sum, q24_max

    def forward(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat: bool = True):
        B = planes14.shape[0]
        qt = _as_qat_tensor(qat, planes14.device)
        p_sums, q_ch14, q_ch15 = self.compute_pat_sums(planes14, qt)
        pat_tot = p_sums.sum(dim=1)
        ph = glob24[:, 1]
        ph2 = ph * ph

        gl31 = torch.cat([
            glob24, p_sums,
            q_ch14.amax(dim=1, keepdim=True), q_ch14.amin(dim=1, keepdim=True),
            q_ch15.amax(dim=1, keepdim=True), q_ch15.amin(dim=1, keepdim=True),
        ], dim=1)  # [B, 31]

        g_ctx = None
        if self.is_v7g:
            aux32 = torch.cat([gl31, ph2.unsqueeze(1)], dim=1)  # [B, 32]
            g_ctx = F.hardswish(F.linear(aux32, q115_ste_soft(self.glob_w, qt)))  # [B, 8]
        elif self.is_v7g2:
            aux32 = torch.cat([gl31, ph2.unsqueeze(1)], dim=1)  # [B, 32]
            g_ctx = torch.tanh(F.linear(aux32, q115_ste_soft(self.glob_w, qt)))   # [B, 6]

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
        x = x + pat_tot.view(B, 1, 1) * q115_ste_soft(self.stem_pat_g, qt).view(1, 1, self.C)
        x = x + q115_ste_soft(self.stem_pos_b, qt)[self.orbit_map64].unsqueeze(0)
        sph = q115_ste_soft(self.stem_ph_w, qt)
        x = x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, 1, self.C)
        x = F.hardswish(x)

        for blk in self.blocks:
            x = blk(x, ph, ph2, self.M_d43_flat, g_ctx, qt)

        # Final RMSNorm
        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        x = x * inv * q115_ste_soft(self.final_rms_g, qt).view(1, 1, self.C)

        # Shared 4-phase buckets
        pbw = phase_buckets_4(empties)  # [B, 4]
        w_early = (pbw[:, 0] + pbw[:, 1]).view(B, 1, 1)
        w_late  = (pbw[:, 2] + pbw[:, 3]).view(B, 1, 1)

        # Policy Head
        p1 = F.linear(x, q115_ste_soft(self.pol_w1, qt))  # [B, 64, 16]
        pfg = q115_ste_soft(self.pol_film_g1, qt)
        pph = q115_ste_soft(self.pol_ph_w1, qt)
        ppb = q115_ste_soft(self.pol_pos_b1, qt)
        gp = (1.0 + ph.unsqueeze(1) * pfg[0] + ph2.unsqueeze(1) * pfg[1]).unsqueeze(1)
        bp = (ph.unsqueeze(1) * pph[0] + ph2.unsqueeze(1) * pph[1]).unsqueeze(1)
        bp = bp + w_early * ppb[0][self.orbit_map64].unsqueeze(0) + w_late * ppb[1][self.orbit_map64].unsqueeze(0)
        if self.is_v7g:
            xm = x.mean(dim=1)  # [B, 32]
            s_pol = F.hardswish(F.linear(xm, q115_ste_soft(self.pol_xm_w1, qt)))  # [B, 4]
            pol_ctx_b = F.linear(torch.cat([s_pol, g_ctx[:, :4]], dim=1), q115_ste_soft(self.pol_ctx_w2, qt))  # [B, 16]
            bp = bp + pol_ctx_b.unsqueeze(1)
        phid = F.hardswish(p1 * gp + bp)  # [B, 64, 16]
        pw2_eff = torch.matmul(pbw, q115_ste_soft(self.pol_w2, qt))  # [B, 16]
        if self.is_v7g2:
            xm = x.mean(dim=1)  # [B, 32]
            s_pol = torch.tanh(F.linear(xm, q115_ste_soft(self.pol_xm_w1, qt)))  # [B, 2]
            d_pw2 = F.linear(torch.cat([s_pol, g_ctx], dim=1), q115_ste_soft(self.pol_ctx_w2, qt))  # [B, 16]
            pw2_eff = pw2_eff + d_pw2
        pb2_eff = (pbw * q115_ste_soft(self.pol_b2, qt).unsqueeze(0)).sum(dim=1, keepdim=True)
        pol_logits = (phid * pw2_eff.unsqueeze(1)).sum(dim=-1) + pb2_eff

        # Value + Win Head
        vin = torch.cat([
            x.mean(dim=1),
            (x * self.edge_mask64).sum(dim=1) * (1.0 / 28.0),
            x.amax(dim=1),
            gl31,
        ], dim=1)  # [B, 127]
        vh = F.hardswish(F.linear(vin, q115_ste_soft(self.val_w1, qt), q115_ste_soft(self.val_b1, qt)))  # [B, VAL_H]
        vb = F.linear(vh, q115_ste_soft(self.val_w2, qt), q115_ste_soft(self.val_b2, qt))  # [B, 4]
        vsk = F.linear(p_sums, q115_ste_soft(self.val_skip, qt))  # [B, 4]
        wb = F.linear(vh, q115_ste_soft(self.win_w2, qt), q115_ste_soft(self.win_b2, qt))  # [B, 4]
        val_out = 64.0 * torch.tanh(((vb + vsk) * pbw).sum(dim=1))
        win_out = (wb * pbw).sum(dim=1)

        # Aux EG head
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


def run_unit_tests():
    print("=== [V7-B vs V7-G Unit Tests: Byte Cap, Scales, 8-Way D4 Equivariance, Q1.15] ===", flush=True)
    device = torch.device("cpu")
    masks = build_extra_global_masks(device)
    raw_v18 = load_corpus("data/val_d18.bin")
    sub = {k: v[:16] for k, v in raw_v18.items()}
    ds = prep_gpu_v4(sub, device, masks)
    pl0, gl0, em0 = ds["planes"].float(), ds["glob"], ds["empties"]

    for variant, exp_bytes, exp_sc in (("v7b", 65024, 71), ("v7g", 65328, 84), ("v7g2", 65280, 78)):
        torch.manual_seed(777)
        m = Aoi64V7Family(variant).to(device).eval()
        with torch.no_grad():
            for p in m.parameters():
                if p.abs().max() == 0:
                    p.normal_(0.0, 0.05)
        nbytes, n_scales, raw_i16 = m.q115_byte_size()
        assert nbytes == exp_bytes, f"{variant} bytes {nbytes} != expected {exp_bytes}"
        assert n_scales == exp_sc, f"{variant} scales {n_scales} != expected {exp_sc}"
        assert nbytes <= 65331 and nbytes % 16 == 0
        with torch.no_grad():
            v0, w0, p0, _ = m(pl0, gl0, em0, qat=False)
            max_dv, max_dw, max_dp = 0.0, 0.0, 0.0
            for sy in range(8):
                vs, ws, ps, _ = m(apply_d4(pl0, sy), gl0, em0, qat=False)
                ps_inv = invert_d4_pol(ps.view(-1, 8, 8), sy).reshape(-1, 64)
                max_dv = max(max_dv, float((vs - v0).abs().max().item()))
                max_dw = max(max_dw, float((ws - w0).abs().max().item()))
                max_dp = max(max_dp, float((ps_inv - p0).abs().max().item()))
            assert max_dv < 1e-4 and max_dw < 1e-4 and max_dp < 1e-4, f"{variant} D4 FAIL: {max_dv} {max_dw} {max_dp}"
            for t in m.export_tensors():
                qt, sc = quantize_tensor_q115(t)
                assert qt.dtype == np.int16
        print(f"  [PASS {variant.upper()}] bytes={nbytes:,} B ({nbytes/1024:.3f} KB <= 63.800 KB, {n_scales} scales) | "
              f"D4(v={max_dv:.1e}, w={max_dw:.1e}, p={max_dp:.1e})", flush=True)


@torch.no_grad()
def evaluate_model(model, va18, val500, qat=True, bs=2048):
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
    exp1, _  = sq_at(1.0)
    _, kl13  = sq_at(1.3)
    comp = (0.35 * r_all + 0.25 * r_mid + 0.40 * r_late
            + 0.35 * exp1 + 0.40 * kl13 + 0.25 * ce
            - 0.020 * win - 0.015 * t1)
    return dict(all=r_all, open=r_open, mid=r_mid, late=r_late, end=r_end,
                win=win, ce=ce, top1=t1, t1r=float(top1_reg.mean()), exp=exp1, opt=opt, kl13=kl13, comp=comp)


def train_variant(variant, tr, va18, val500, out_dir, epochs=45, bs=4096, lr=1.0e-2, seed=777, use_compile=False):
    torch._dynamo.reset()
    device = tr["planes"].device
    torch.manual_seed(seed); np.random.seed(seed)
    model = Aoi64V7Family(variant).to(device)
    nbytes, n_scales, _ = model.q115_byte_size()
    qat_start = max(1, int(0.78 * epochs))
    print(f"\n=== [Screen {variant.upper()}] bytes={nbytes:,} B ({nbytes/1024:.3f} KB, {n_scales} scales) | epochs={epochs} (LateQAT>={qat_start}) bs={bs} lr={lr} seed={seed} ===", flush=True)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    train_fn = torch.compile(model) if use_compile else model
    qat_zero = torch.tensor(0.0, device=device, dtype=torch.float32)
    qat_one  = torch.tensor(1.0, device=device, dtype=torch.float32)

    pat_params = [p for n, p in model.named_parameters() if n.startswith("pat_")]
    oth_params = [p for n, p in model.named_parameters() if not n.startswith("pat_")]
    opt = torch.optim.AdamW([
        {"params": oth_params, "lr": lr, "weight_decay": 2.0e-4},
        {"params": pat_params, "lr": lr * 1.25, "weight_decay": 4.0e-3},
    ], betas=(0.9, 0.98))

    N_train = tr["N"]
    steps_per_epoch = max(1, N_train // bs)
    n_drop = steps_per_epoch * bs
    total_steps = epochs * steps_per_epoch
    min_lr = 1.0e-4

    def lr_lambda(step):
        warmup = min(400, max(30, total_steps // 16))
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return (min_lr / lr) + (1.0 - min_lr / lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_score, best_state, best_ep, global_step = 1e9, None, 0, 0
    T_kl = 1.25; T_kl2 = T_kl * T_kl
    t_loop = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        use_qat_t = qat_one if (epoch >= qat_start) else qat_zero
        perm = torch.randperm(N_train, device=device)[:n_drop]
        for start in range(0, n_drop, bs):
            idx = perm[start:start + bs]
            pl = tr["planes"][idx].float()
            gl = tr["glob"][idx]
            em = tr["empties"][idx]
            mv = tr["move"][idx]
            yv = tr["value"][idx]
            w_val = tr["w_val"][idx]
            w_pol = tr["w_pol"][idx]
            is_d10 = tr["is_d10_sq"][idx]
            is_d9  = tr["is_d9_sq"][idx]
            is_deep = tr["is_deep"][idx]
            eg_ok = tr["eg_ok"][idx]
            q_mat = tr["q_soft"][idx].float()
            tv = tr["t_val"][idx].float()
            tw = tr["t_win"][idx].float()
            tp = tr["t_pol"][idx].float()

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

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_v, win_l, pol_l, pred_eg = train_fn(pl, gl, em, qat=use_qat_t)
            pred_v, win_l, pol_l, pred_eg = pred_v.float(), win_l.float(), pol_l.float(), pred_eg.float()

            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * w_val).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * w_val).mean()
            loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * w_val * tr["t_val_w"][idx]).mean()
            loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * w_val * 0.22).mean()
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
            n_leg_q = q_valid.float().sum(dim=1).clamp_min(1.0)
            reg_loss = (F.smooth_l1_loss(pol_l - pol_opt, tgt_reg, beta=1.0, reduction="none") * q_valid.float()).sum(dim=1) / n_leg_q

            ce_raw = F.cross_entropy(ml, mv_aug, reduction="none")
            n_leg_all = legal_m.float().sum(dim=1).clamp_min(1.0)
            mean_log_p = (log_p_s1 * legal_m.float()).sum(dim=1) / n_leg_all
            ce_ls05 = 0.95 * ce_raw - 0.05 * mean_log_p

            f_d10 = is_d10.float(); f_d9 = is_d9.float()
            f_non = (1.0 - f_d10 - f_d9).clamp_min(0.0)
            pol_per_b = (
                f_d10 * (0.60 * kl_sq18 + 0.25 * reg_loss + 0.95 * kl_kd)
                + f_d9 * (0.15 * kl_sq20 + 1.05 * kl_kd)
                + f_non * (1.05 * kl_kd)
                + is_deep.float() * (0.35 * ce_ls05)
            )
            loss_p = (pol_per_b * w_pol).mean()
            loss = loss_v + loss_kd_v + 1.15 * loss_w + loss_kd_w + loss_p + 0.06 * loss_eg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            global_step += 1

            ema_d = min(0.9960, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_d).add_(pm.data, alpha=1.0 - ema_d)

        if epoch in (1, 10, 20, 30, qat_start, qat_start + 3, epochs - 3, epochs):
            ev = evaluate_model(ema_model, va18, val500, qat=True)
            mark = ""
            if epoch >= qat_start and ev["comp"] < best_score:
                best_score = ev["comp"]
                best_ep = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(f"  [{variant.upper()}] ep={epoch:3d} ({(time.time()-t_loop)/60:.2f}m) | ALL={ev['all']:.3f} OP={ev['open']:.3f} MID={ev['mid']:.3f} LA={ev['late']:.3f} EN={ev['end']:.3f} | Win={ev['win']:.2f}% CE={ev['ce']:.3f} T1={ev['top1']:.2f}% | SQ: T1R={ev['t1r']:.3f} Exp={ev['exp']:.3f} Opt={ev['opt']:.1f}% KL1.3={ev['kl13']:.3f} comp={ev['comp']:.4f}{mark}", flush=True)

    train_min = (time.time() - t_loop) / 60.0
    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ev_q = evaluate_model(ema_model, va18, val500, qat=True)
    ev_f = evaluate_model(ema_model, va18, val500, qat=False)
    print(f"=== [SUMMARY {variant.upper()} ({nbytes:,} B, {train_min:.2f}m, best_ep={best_ep})] ===", flush=True)
    print(f"  val_d18 (Q1.15): ALL={ev_q['all']:.3f} OP={ev_q['open']:.3f} MID={ev_q['mid']:.3f} LA={ev_q['late']:.3f} EN={ev_q['end']:.3f} | Win={ev_q['win']:.2f}% CE={ev_q['ce']:.3f} T1={ev_q['top1']:.2f}% | comp={ev_q['comp']:.4f}", flush=True)
    print(f"  SoftQ500 (Q1.15): T1R={ev_q['t1r']:.3f}d Exp={ev_q['exp']:.3f}d Opt={ev_q['opt']:.1f}% KL1.3={ev_q['kl13']:.3f} | FP32->Q1.15 dALL={ev_q['all']-ev_f['all']:+.4f}d dExp={ev_q['exp']-ev_f['exp']:+.4f}d", flush=True)
    return ev_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=str, default=S73_V6TRAIN)
    ap.add_argument("--out-dir", type=str, default="results/v9_p3")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=9.0e-3)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--variants", type=str, default="v7b,v7g")
    args = ap.parse_args()

    run_unit_tests()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    masks = build_extra_global_masks(device)
    val500 = dict(np.load(VAL500_NPZ))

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

    raw_v18 = load_corpus("data/val_d18.bin")
    va18 = prep_gpu_v4(raw_v18, device, masks)
    print(f"[Screen] Loaded {args.corpus} ({N_all:,} recs) in {time.time()-t0:.1f}s", flush=True)

    vlist = [v.strip() for v in args.variants.split(",") if v.strip()]
    evs = {}
    for v in vlist:
        evs[v] = train_variant(v, tr, va18, val500, args.out_dir, epochs=args.epochs, bs=args.bs, lr=args.lr, seed=args.seed, use_compile=args.compile)

    if len(vlist) >= 2:
        b0, b1 = vlist[0], vlist[1]
        print(f"\n================ [HEAD-TO-HEAD: {b1.upper()} vs {b0.upper()} (Same Seed/Corpus/Epochs)] ================", flush=True)
        for k in ("all", "open", "mid", "late", "end", "win", "ce", "top1", "t1r", "exp", "opt", "kl13", "comp"):
            print(f"  {k:6s}: {b0.upper()}={evs[b0][k]:7.4f} | {b1.upper()}={evs[b1][k]:7.4f} | delta={evs[b1][k]-evs[b0][k]:+7.4f}", flush=True)


if __name__ == "__main__":
    main()
