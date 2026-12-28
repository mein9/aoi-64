#!/usr/bin/env python3
"""
H26 — Aoi-64 v6 Deep-Trunk Architecture Screen (H26.1, 40ep) & Full 120ep QAT Training (H26.2)
  Reuses saved Oracle-Big-SoftQ-v3 (artifacts/v5/h23_oracle_big_softq3.pt, 3.975 / 55.79% 4x-TTA)
  and H24.1 Sharp Distillation (zero new harvest, zero Stage-1 retrain!).

  5 <= 63.80 KB (65,331 B) Q1.15 Candidates (all with V5-E C_l-clean 4-phase pol_head & 4-phase val_head):
    - v6a: 4B Deep-Wide   {C24,Ed,R2,D7} (14.2KB) + 4B C=32 PW=[64,64,64,48], VAL_H=32
    - v6b: 5B Ultra-Deep  {C24,Ed,R2,D7} (14.2KB) + 5B C=32 PW=[48,48,48,48,48], VAL_H=24
    - v6c: 4B + 2P-C24    {C24_2P,Ed,R2,D7} (20.8KB) + 4B C=32 PW=[48,48,48,48], VAL_H=32
    - v6d: 3B + C33       {C33,C24,Ed,R2,D7} (24.4KB) + 3B C=32 PW=[64,48,48], VAL_H=32
    - v6e: 2B Wide C=48   {C24,Ed,R2,D7} (14.2KB) + 2B C=48 PW=[64,64], VAL_H=32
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

import generate_corpus_d18 as g18
from train_v2 import load_corpus, quantize_tensor_q115
from train_v3 import build_d4_orbit_map, build_edge_mask, build_extra_global_masks, phase_buckets_4, q115_ste
from train_v4 import build_exact_canon_tables, prep_gpu_v4
from train_v5_osr5 import PAT_C33_4, PAT_SQS_26, build_c3x3_canon_table
from train_v5_axial import evaluate_ax5
from train_h13 import build_oracle_teacher_cache
from train_h21_softq import VAL500_NPZ, load_softq_corpus
from train_h22_softq2 import apply_d4_np8x8, evaluate_full_h22, find_d4_sym
from train_h23_pcgrad import OracleBigPhasePol

AX6_HDR = 104  # int16 (208 B): 16 meta + 80 scales + 8 OLS fp16
C_IN = 16
ORBITS = 10
POL_H = 32
MODEL_VERSION_AOI64_V6 = 6

V6_SPECS = {
    "v6a": dict(c_mid=32, pws=[64, 64, 64, 48], val_h=32, use_c33=False, c24_2p=False, magic=0x4136584F), # "OX6A"
    "v6b": dict(c_mid=32, pws=[48, 48, 48, 48, 48], val_h=24, use_c33=False, c24_2p=False, magic=0x4236584F), # "OX6B"
    "v6c": dict(c_mid=32, pws=[48, 48, 48, 48], val_h=28, use_c33=False, c24_2p=True,  magic=0x4336584F), # "OX6C"
    "v6d": dict(c_mid=32, pws=[64, 48, 48],     val_h=32, use_c33=True,  c24_2p=False, magic=0x4436584F), # "OX6D"
    "v6e": dict(c_mid=48, pws=[64, 64],         val_h=32, use_c33=False, c24_2p=False, magic=0x4536584F), # "OX6E"
}


class AxialFiLMBlockV6(nn.Module):
    def __init__(self, c_mid: int, pw_h: int, n_blocks: int):
        super().__init__()
        self.c_mid = c_mid
        self.pw_h = pw_h
        self.rms_g  = nn.Parameter(torch.ones(c_mid))
        self.dw_w   = nn.Parameter(torch.randn(c_mid, 9) * math.sqrt(2.0 / 9.0))
        self.ax_w   = nn.Parameter(torch.zeros(3, c_mid))
        self.dw_b   = nn.Parameter(torch.zeros(c_mid))
        self.ph_w   = nn.Parameter(torch.zeros(2, c_mid))
        self.film_g = nn.Parameter(torch.zeros(2, c_mid))
        self.pw1_w  = nn.Parameter(torch.randn(pw_h, c_mid) * math.sqrt(2.0 / c_mid))
        self.pw1_b  = nn.Parameter(torch.zeros(pw_h))
        self.pw2_w  = nn.Parameter(torch.randn(pw_h, c_mid) * math.sqrt(1.0 / (pw_h * max(1, n_blocks))))
        self.pw2_b  = nn.Parameter(torch.zeros(c_mid))

    def forward(self, x, ph, ph2, qat: bool = True):
        C = self.c_mid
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

        xn = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * rms_g.view(1, C, 1, 1)
        xp = F.pad(xn, (1, 1, 1, 1))
        w = dw_w.view(1, C, 9, 1, 1)
        dw = (
            xp[:, :, 0:8, 0:8] * w[:, :, 0] + xp[:, :, 0:8, 1:9] * w[:, :, 1] + xp[:, :, 0:8, 2:10] * w[:, :, 2] +
            xp[:, :, 1:9, 0:8] * w[:, :, 3] + xp[:, :, 1:9, 1:9] * w[:, :, 4] + xp[:, :, 1:9, 2:10] * w[:, :, 5] +
            xp[:, :, 2:10,0:8] * w[:, :, 6] + xp[:, :, 2:10,1:9] * w[:, :, 7] + xp[:, :, 2:10,2:10] * w[:, :, 8]
        )
        rs = xn.sum(dim=3, keepdim=True) * 0.125
        cs = xn.sum(dim=2, keepdim=True) * 0.125
        gs = xn.mean(dim=(2, 3), keepdim=True)

        u = dw + rs * ax_w[0].view(1, C, 1, 1) + cs * ax_w[1].view(1, C, 1, 1) \
               + gs * ax_w[2].view(1, C, 1, 1) + dw_b.view(1, C, 1, 1)
        gamma = (1.0 + ph.unsqueeze(1) * film_g[0] + ph2.unsqueeze(1) * film_g[1]).view(-1, C, 1, 1)
        beta  = (ph.unsqueeze(1) * ph_w[0] + ph2.unsqueeze(1) * ph_w[1]).view(-1, C, 1, 1)
        u = u * gamma + beta

        ut = u.permute(0, 2, 3, 1).contiguous()
        h = F.hardswish(F.linear(ut, pw1_w, pw1_b))
        out = F.linear(h, pw2_w.t().contiguous(), pw2_b).permute(0, 3, 1, 2)
        return x + out


class Aoi64V6Net(nn.Module):
    def __init__(self, arch: str):
        super().__init__()
        assert arch in V6_SPECS
        spec = V6_SPECS[arch]
        self.arch = arch
        self.c_mid = spec["c_mid"]
        self.pws = list(spec["pws"])
        self.n_blocks = len(self.pws)
        self.val_h = spec["val_h"]
        self.use_c33 = spec["use_c33"]
        self.c24_2p = spec["c24_2p"]
        self.magic = spec["magic"]
        self.pat_fams = 5 if self.use_c33 else 4
        self.val_in = 3 * self.c_mid + 24 + self.pat_fams + 4

        # High-ROI Pattern Tables (Audit 3: drop negative-ROI Row3 & ~0-ROI Diag8!)
        if self.use_c33:
            self.pat_c33 = nn.Parameter(torch.randn(5096) * 0.02)
        if self.c24_2p:
            self.pat_c24_2p = nn.Parameter(torch.randn(3280, 2) * 0.02)
        else:
            self.pat_c24 = nn.Parameter(torch.randn(3280) * 0.02)
        self.pat_edge  = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_row2  = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_diag7 = nn.Parameter(torch.randn(560)  * 0.02)

        # Stem 16 -> C_MID
        self.stem_w     = nn.Parameter(torch.randn(self.c_mid, C_IN) * math.sqrt(2.0 / C_IN))
        self.stem_pat_g = nn.Parameter(torch.randn(self.c_mid) * 0.1)
        self.stem_pos_b = nn.Parameter(torch.zeros(ORBITS, self.c_mid))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, self.c_mid))

        # Deep Axial-FiLM Trunk
        self.blocks = nn.ModuleList([AxialFiLMBlockV6(self.c_mid, pw, self.n_blocks) for pw in self.pws])
        self.final_rms_g = nn.Parameter(torch.ones(self.c_mid))

        # V5-E C_l-Clean 4-Phase Policy Head (C_MID -> 32 -> 4-phase)
        self.pol_w1      = nn.Parameter(torch.randn(POL_H, self.c_mid) * math.sqrt(2.0 / self.c_mid))
        self.pol_pos_b1  = nn.Parameter(torch.zeros(2, ORBITS, POL_H))
        self.pol_ph_w1   = nn.Parameter(torch.zeros(2, POL_H))
        self.pol_film_g1 = nn.Parameter(torch.zeros(2, POL_H))
        self.pol_w2      = nn.Parameter(torch.randn(4, POL_H) * math.sqrt(1.0 / POL_H))
        self.pol_b2      = nn.Parameter(torch.zeros(4))

        # 4-Phase Value + Win Head
        self.val_skip = nn.Parameter(torch.zeros(4, self.pat_fams))
        self.val_w1   = nn.Parameter(torch.randn(self.val_h, self.val_in) * math.sqrt(2.0 / self.val_in))
        self.val_b1   = nn.Parameter(torch.zeros(self.val_h))
        self.val_w2   = nn.Parameter(torch.randn(4, self.val_h) * math.sqrt(1.0 / self.val_h))
        self.val_b2   = nn.Parameter(torch.zeros(4))
        self.win_w2   = nn.Parameter(torch.randn(4, self.val_h) * math.sqrt(1.0 / self.val_h))
        self.win_b2   = nn.Parameter(torch.zeros(4))

        # Auxiliary Endgame Linear Head (training only, 0 exported bytes!)
        self.aux_eg_lo = nn.Parameter(torch.zeros(self.pat_fams + 7))
        self.aux_eg_hi = nn.Parameter(torch.zeros(self.pat_fams + 7))

        # Static canon tables & masks
        (lc, sc), (lp8, sp8), (lp7, sp7) = build_exact_canon_tables()
        l33, s33 = build_c3x3_canon_table()
        self.register_buffer("lut_c33", torch.from_numpy(l33)); self.register_buffer("sgn_c33", torch.from_numpy(s33))
        self.register_buffer("lut_c24", torch.from_numpy(lc));  self.register_buffer("sgn_c24", torch.from_numpy(sc))
        self.register_buffer("lut_p8",  torch.from_numpy(lp8)); self.register_buffer("sgn_p8",  torch.from_numpy(sp8))
        self.register_buffer("lut_p7",  torch.from_numpy(lp7)); self.register_buffer("sgn_p7",  torch.from_numpy(sp7))

        # Selected 20 instances from PAT_SQS_26: C24 (0..7), Edge (8..11), Row2 (14..17), Diag7 (18..21)
        sel_sqs = PAT_SQS_26[0:8] + PAT_SQS_26[8:12] + PAT_SQS_26[14:18] + PAT_SQS_26[18:22]
        self.register_buffer("pat_sqs", torch.tensor(sel_sqs, dtype=torch.long))
        self.register_buffer("c33_sqs", torch.tensor(PAT_C33_4, dtype=torch.long))
        p8 = [3 ** (7 - k) for k in range(8)]
        p7 = [3 ** (6 - k) for k in range(7)] + [0]
        p9 = [3 ** (8 - k) for k in range(9)]
        self.register_buffer("pat_pows", torch.tensor([p8] * 16 + [p7] * 4, dtype=torch.long))
        self.register_buffer("c33_pows", torch.tensor([p9] * 4, dtype=torch.long))
        self.register_buffer("sq_q", torch.tensor([((sq // 8 >= 4) * 2 + (sq % 8 >= 4)) for sq in range(64)], dtype=torch.long))
        self.register_buffer("orbit_map", build_d4_orbit_map())
        self.register_buffer("edge_mask", build_edge_mask().view(1, 1, 8, 8))

    def export_tensors(self):
        tensors = []
        if self.use_c33:
            tensors.append(self.pat_c33)
        tensors.append(self.pat_c24_2p if self.c24_2p else self.pat_c24)
        tensors.extend([self.pat_edge, self.pat_row2, self.pat_diag7])
        tensors.extend([self.stem_w, self.stem_pat_g, self.stem_pos_b, self.stem_ph_w])
        for blk in self.blocks:
            tensors.extend([
                blk.rms_g, blk.dw_w, blk.ax_w, blk.dw_b, blk.ph_w, blk.film_g,
                blk.pw1_w, blk.pw1_b, blk.pw2_w, blk.pw2_b,
            ])
        tensors.extend([
            self.final_rms_g,
            self.pol_w1, self.pol_pos_b1, self.pol_ph_w1, self.pol_film_g1, self.pol_w2, self.pol_b2,
            self.val_skip, self.val_w1, self.val_b1, self.val_w2, self.val_b2, self.win_w2, self.win_b2,
        ])
        return tensors

    def q115_byte_size(self) -> int:
        tensors = self.export_tensors()
        assert len(tensors) <= 80, f"Too many scales ({len(tensors)})!"
        raw_i16 = AX6_HDR + sum(t.numel() for t in tensors)
        tot_i16 = ((raw_i16 + 7) // 8) * 8
        return tot_i16 * 2

    def compute_pat_sums(self, planes14: torch.Tensor, empties: torch.Tensor, qat: bool = True):
        B = planes14.shape[0]
        dev = planes14.device
        trits = planes14[:, 0].reshape(B, 64).long() + 2 * planes14[:, 1].reshape(B, 64).long()
        raw = (trits[:, self.pat_sqs] * self.pat_pows.unsqueeze(0)).sum(dim=-1)  # [B, 20]
        z1 = torch.zeros(1, device=dev)
        def lk1(tbl, lut, sgn, r):
            return torch.cat([z1, q115_ste(tbl, qat)])[lut[r]] * sgn[r]

        if self.c24_2p:
            z2 = torch.zeros((1, 2), device=dev)
            w_late = torch.clamp((48.0 - empties) * (1.0 / 36.0), 0.0, 1.0).unsqueeze(1)
            w_early = 1.0 - w_late
            t = torch.cat([z2, q115_ste(self.pat_c24_2p, qat)], dim=0)[self.lut_c24[raw[:, 0:8]]]
            v0 = (t[:, :, 0] * w_early + t[:, :, 1] * w_late) * self.sgn_c24[raw[:, 0:8]]
        else:
            v0 = lk1(self.pat_c24, self.lut_c24, self.sgn_c24, raw[:, 0:8])

        v_edge  = lk1(self.pat_edge,  self.lut_p8, self.sgn_p8, raw[:, 8:12])
        v_row2  = lk1(self.pat_row2,  self.lut_p8, self.sgn_p8, raw[:, 12:16])
        v_diag7 = lk1(self.pat_diag7, self.lut_p7, self.sgn_p7, raw[:, 16:20])

        q24_h = v0[:, 0:4]
        q24_v = v0[:, 4:8]
        q24_sum = q24_h + q24_v
        q24_max = torch.maximum(q24_h, q24_v)

        if self.use_c33:
            raw33 = (trits[:, self.c33_sqs] * self.c33_pows.unsqueeze(0)).sum(dim=-1)
            q33 = lk1(self.pat_c33, self.lut_c33, self.sgn_c33, raw33)
            p_sums = torch.stack([q24_sum.sum(1), v_edge.sum(1), v_row2.sum(1), v_diag7.sum(1), q33.sum(1)], dim=1)
            return p_sums, q24_sum, q33
        else:
            p_sums = torch.stack([q24_sum.sum(1), v_edge.sum(1), v_row2.sum(1), v_diag7.sum(1)], dim=1)
            return p_sums, q24_sum, q24_max

    def forward(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat: bool = True):
        B = planes14.shape[0]
        C = self.c_mid
        p_sums, q_ch14, q_ch15 = self.compute_pat_sums(planes14, empties, qat=qat)
        pat_tot = p_sums.sum(dim=1)

        pl16 = torch.cat([
            planes14[:, :8],
            planes14[:, 8:9]   * (1.0 / 16.0),
            planes14[:, 9:10]  * (1.0 / 8.0),
            planes14[:, 10:11] * (1.0 / 16.0),
            planes14[:, 11:12] * (1.0 / 8.0),
            planes14[:, 12:13] * (1.0 / 8.0),
            planes14[:, 13:14] * (1.0 / 8.0),
            q_ch14[:, self.sq_q].view(B, 1, 8, 8),
            q_ch15[:, self.sq_q].view(B, 1, 8, 8),
        ], dim=1)

        ph = glob24[:, 1]
        ph2 = ph * ph
        x = F.linear(pl16.permute(0, 2, 3, 1).contiguous(), q115_ste(self.stem_w, qat)).permute(0, 3, 1, 2)
        x = x + pat_tot.view(B, 1, 1, 1) * q115_ste(self.stem_pat_g, qat).view(1, C, 1, 1)
        x = x + q115_ste(self.stem_pos_b, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        sph = q115_ste(self.stem_ph_w, qat)
        x = F.hardswish(x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, C, 1, 1))

        for blk in self.blocks:
            x = blk(x, ph, ph2, qat=qat)
        x = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * q115_ste(self.final_rms_g, qat).view(1, C, 1, 1)

        pbw = phase_buckets_4(empties)  # [B, 4]
        w_early = (pbw[:, 0] + pbw[:, 1]).view(B, 1, 1, 1)
        w_late  = (pbw[:, 2] + pbw[:, 3]).view(B, 1, 1, 1)

        # V5-E C_l-Clean 4-Phase Policy Head
        p1 = F.linear(x.permute(0, 2, 3, 1).contiguous(), q115_ste(self.pol_w1, qat)).permute(0, 3, 1, 2)
        pfg = q115_ste(self.pol_film_g1, qat)
        pph = q115_ste(self.pol_ph_w1, qat)
        ppb = q115_ste(self.pol_pos_b1, qat)
        gamma_p = (1.0 + ph.unsqueeze(1) * pfg[0] + ph2.unsqueeze(1) * pfg[1]).view(B, POL_H, 1, 1)
        beta_p  = (ph.unsqueeze(1) * pph[0] + ph2.unsqueeze(1) * pph[1]).view(B, POL_H, 1, 1)
        pos_e = ppb[0][self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        pos_l = ppb[1][self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        p1 = F.hardswish(p1 * gamma_p + w_early * pos_e + w_late * pos_l + beta_p)
        pw2_eff = torch.matmul(pbw, q115_ste(self.pol_w2, qat))
        pb2_eff = (pbw * q115_ste(self.pol_b2, qat).unsqueeze(0)).sum(dim=1, keepdim=True)
        pol_logits = (p1.reshape(B, POL_H, 64) * pw2_eff.unsqueeze(2)).sum(dim=1) + pb2_eff

        # 4-Phase Value + Win Head
        vin = torch.cat([
            x.mean(dim=(2, 3)),
            (x * self.edge_mask).sum(dim=(2, 3)) * (1.0 / 28.0),
            x.amax(dim=(2, 3)),
            glob24,
            p_sums,
            q_ch14.amax(dim=1, keepdim=True),
            q_ch14.amin(dim=1, keepdim=True),
            q_ch15.amax(dim=1, keepdim=True),
            q_ch15.amin(dim=1, keepdim=True),
        ], dim=1)
        vh = F.hardswish(F.linear(vin, q115_ste(self.val_w1, qat), q115_ste(self.val_b1, qat)))
        vb = F.linear(vh, q115_ste(self.val_w2, qat), q115_ste(self.val_b2, qat)) + F.linear(p_sums, q115_ste(self.val_skip, qat))
        wb = F.linear(vh, q115_ste(self.win_w2, qat), q115_ste(self.win_b2, qat))
        val_out = 64.0 * torch.tanh((vb * pbw).sum(1))
        win_out = (wb * pbw).sum(1)

        # Auxiliary Endgame Linear Head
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
        tensors = self.export_tensors()
        scales, payload = [], []
        for t in tensors:
            q, s = quantize_tensor_q115(t)
            scales.append(s)
            payload.append(q)
        n_scales = len(scales)
        assert n_scales <= 80, f"Too many scales ({n_scales})!"
        raw_i16 = AX6_HDR + sum(p.size for p in payload)
        tot_i16 = ((raw_i16 + 7) // 8) * 8
        assert tot_i16 * 2 <= 65331, f"Model {tot_i16*2} B > 65,331 B cap!"

        header = np.zeros(AX6_HDR, dtype=np.int16)
        header[0]  = np.int16(self.magic & 0xFFFF)
        header[1]  = np.int16((self.magic >> 16) & 0xFFFF)
        header[2]  = np.int16(MODEL_VERSION_AOI64_V6)
        header[3]  = np.int16(tot_i16)
        header[4]  = np.int16(C_IN)
        header[5]  = np.int16(self.c_mid)
        header[6]  = np.int16(self.n_blocks)
        for bi in range(5):
            header[7 + bi] = np.int16(self.pws[bi] if bi < self.n_blocks else 0)
        header[12] = np.int16(POL_H)
        header[13] = np.int16(self.val_h)
        header[14] = np.int16(n_scales)
        header[15] = np.int16((1 if self.use_c33 else 0) | (2 if self.c24_2p else 0))
        for i, sc in enumerate(scales):
            header[16 + i] = np.int16(sc)
        if ols_w is not None:
            header[96] = np.int16(0x4F4C)
            k = min(len(ols_w), 7)
            header[97:97 + k] = np.asarray(ols_w[:k], dtype=np.float16).view(np.int16)

        full = np.concatenate([header] + payload)
        full_padded = np.concatenate([full, np.zeros(tot_i16 - raw_i16, dtype=np.int16)])
        raw_bytes = full_padded.astype("<i2").tobytes()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(raw_bytes)
        return len(raw_bytes)


def stable_discs_2d_np(B: np.ndarray) -> np.ndarray:
    g = np.zeros((B.shape[0], 8, 8), dtype=np.bool_)
    for sq in range(64):
        g[:, sq >> 3, sq & 7] = ((B >> sq) & 1).astype(np.bool_)
    st = np.zeros_like(g)
    for r, c in [(0,0), (0,7), (7,0), (7,7)]:
        st[:, r, c] = g[:, r, c]
    for _ in range(14):
        prev = st.copy()
        h_ok = np.concatenate([np.ones((B.shape[0], 8, 1), dtype=np.bool_), st[:, :, :-1]], axis=2) | \
               np.concatenate([st[:, :, 1:], np.ones((B.shape[0], 8, 1), dtype=np.bool_)], axis=2)
        v_ok = np.concatenate([np.ones((B.shape[0], 1, 8), dtype=np.bool_), st[:, :-1, :]], axis=1) | \
               np.concatenate([st[:, 1:, :], np.ones((B.shape[0], 1, 8), dtype=np.bool_)], axis=1)
        d1_ul = np.ones((B.shape[0], 8, 8), dtype=np.bool_); d1_ul[:, 1:, 1:] = st[:, :-1, :-1]
        d1_dr = np.ones((B.shape[0], 8, 8), dtype=np.bool_); d1_dr[:, :-1, :-1] = st[:, 1:, 1:]
        d2_ur = np.ones((B.shape[0], 8, 8), dtype=np.bool_); d2_ur[:, 1:, :-1] = st[:, :-1, 1:]
        d2_dl = np.ones((B.shape[0], 8, 8), dtype=np.bool_); d2_dl[:, :-1, 1:] = st[:, 1:, :-1]
        st = st | (g & h_ok & v_ok & (d1_ul | d1_dr) & (d2_ur | d2_dl))
        if np.array_equal(st, prev):
            break
    return st.sum(axis=(1, 2)).astype(np.float32)

def extract_eg_globals(P_i64, O_i64, pl14_cpu, emp_np):
    P = P_i64.view(np.uint64); O = O_i64.view(np.uint64)
    dd = pl14_cpu[:, 0].numpy().astype(np.float32).sum(axis=(1, 2)) - pl14_cpu[:, 1].numpy().astype(np.float32).sum(axis=(1, 2))
    md = pl14_cpu[:, 3].numpy().astype(np.float32).sum(axis=(1, 2)) - pl14_cpu[:, 4].numpy().astype(np.float32).sum(axis=(1, 2))
    st2d = stable_discs_2d_np(P) - stable_discs_2d_np(O)
    E = (~(P | O))
    NA, NH = np.uint64(0xfefefefefefefefe), np.uint64(0x7f7f7f7f7f7f7f7f)
    adj_e = ((E << np.uint64(8)) | (E >> np.uint64(8)) | ((E & NA) >> np.uint64(1)) | ((E & NH) << np.uint64(1)) |
             ((E & NA) << np.uint64(7)) | ((E & NH) << np.uint64(9)) | ((E & NA) >> np.uint64(9)) | ((E & NH) >> np.uint64(7)))
    pop = lambda x: np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1).astype(np.float32)
    frd = pop(P & adj_e) - pop(O & adj_e)
    cor = pop(P & np.uint64((1<<0)|(1<<7)|(1<<56)|(1<<63))) - pop(O & np.uint64((1<<0)|(1<<7)|(1<<56)|(1<<63)))
    par = np.where((emp_np.astype(np.int32) & 1) == 1, 1.0, -1.0).astype(np.float32)
    return np.stack([dd, md, st2d, frd, cor, par, np.ones_like(dd)], axis=1)

@torch.no_grad()
def fit_eval_v6_2bucket_ols(model, tr_eg, tr_g, tr_y, tr_emp, va_eg, va_g, va_y, va_emp, bs=8192):
    model.eval()
    def get_ps(pl, em):
        out = []
        for s in range(0, pl.shape[0], bs):
            ps, _, _ = model.compute_pat_sums(pl[s:s+bs].float(), em[s:s+bs], qat=True)
            out.append(ps.cpu().numpy())
        return np.concatenate(out, axis=0)
    ps_tr = get_ps(tr_eg["planes"], tr_eg["empties"])
    ps_va = get_ps(va_eg["planes"], va_eg["empties"])
    t_tr = np.clip((tr_emp - 10.0) / 16.0, 0.0, 1.0)[:, None]
    t_va = np.clip((va_emp - 10.0) / 16.0, 0.0, 1.0)[:, None]
    F_tr = np.concatenate([ps_tr, tr_g], axis=1)
    F_va = np.concatenate([ps_va, va_g], axis=1)
    X_tr = np.concatenate([(1.0 - t_tr) * F_tr, t_tr * F_tr], axis=1)
    X_va = np.concatenate([(1.0 - t_va) * F_va, t_va * F_va], axis=1)
    w, _, _, _ = np.linalg.lstsq(X_tr, tr_y, rcond=None)
    err = (X_va @ w) - va_y
    r_all = math.sqrt(float(np.mean(err ** 2)))
    r_18_21 = math.sqrt(float(np.mean(err[(va_emp >= 18) & (va_emp <= 21)] ** 2)))
    r_22_26 = math.sqrt(float(np.mean(err[(va_emp >= 22) & (va_emp <= 26)] ** 2)))
    return w, r_all, r_18_21, r_22_26


def train_v6_student(arch, tr, va18, va12, val500, t_cache, epochs=40, bs=4096, lr=1.0e-2, aux_eg_lam=0.06):
    torch._dynamo.reset()
    device = tr["planes"].device
    model = Aoi64V6Net(arch).to(device)
    nbytes = model.q115_byte_size()
    print(f"\n=== [H26:{arch.upper()}] epochs={epochs} lr={lr} bytes={nbytes:,} ({nbytes/1024:.3f} KB <= 63.80 KB) ===", flush=True)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    train_fn = torch.compile(model)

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
        warmup = min(400, max(30, total_steps // 18))
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return (min_lr / lr) + (1.0 - min_lr / lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_score, best_state, global_step = 1e9, None, 0
    T_kl = 1.25
    T_kl2 = T_kl * T_kl
    t_loop = time.time()
    t_val, t_win, t_pol = t_cache

    for epoch in range(1, epochs + 1):
        model.train()
        use_qat = (epoch > min(10, epochs // 4))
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
            tv = t_val[idx].float()
            tw = t_win[idx].float()
            tp = t_pol[idx].float()

            # Exact D4 symmetry augmentation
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
                pred_v, win_l, pol_l, pred_eg = train_fn(pl, gl, em, qat=use_qat)
            pred_v, win_l, pol_l, pred_eg = pred_v.float(), win_l.float(), pol_l.float(), pred_eg.float()

            # Exact H24.1 Value + Win + Aux_EG Losses
            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * w_val).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * w_val).mean()
            loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * w_val * tr["t_val_w"][idx]).mean()
            loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * w_val * 0.20).mean()

            eg_m = ((em >= 10.0) & (em <= 26.0) & eg_ok).float()
            loss_eg = (F.smooth_l1_loss(pred_eg, yv, beta=2.0, reduction="none") * w_val * eg_m).sum() / (eg_m.sum() + 1e-6)

            # Exact H24.1 Sharp 3-Tier Policy Distillation + Deep-Only Top-1 Anchor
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
                f_d10 * (0.65 * kl_sq18 + 0.30 * reg_loss + 0.85 * kl_kd)
                + f_d9 * (0.15 * kl_sq20 + 1.05 * kl_kd)
                + f_non * (1.00 * kl_kd)
                + is_deep.float() * (0.35 * ce_ls05)
            )
            loss_p = (pol_per_b * w_pol).mean()
            loss = loss_v + loss_kd_v + 1.15 * loss_w + loss_kd_w + loss_p + aux_eg_lam * loss_eg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            global_step += 1

            ema_d = min(0.9965, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_d).add_(pm.data, alpha=1.0 - ema_d)

        if epoch == 1 or epoch % 10 == 0 or (epochs >= 80 and epoch >= 65 and epoch % 5 == 0) or epoch == epochs:
            ev = evaluate_full_h22(ema_model, va18, val500, is_ax5=True, qat=True)
            r1 = ev["softq500"][1.0]; r12 = ev["softq500"][1.2]; r13 = ev["softq500"][1.3]
            comp = (0.50*ev["all"] + 0.30*ev["mid"] + 0.20*ev["late"] + 0.35*r12["kl2"]
                    + 0.25*r1["mid_top1_reg"] - 0.03*ev["win"] - 0.02*ev["top1"])
            mark = ""
            if epoch >= min(15, epochs // 2) and comp < best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(f"  [{arch}] ep={epoch:3d} ({(time.time()-t_loop)/60:.2f}m) | ALL={ev['all']:.3f} OP={ev['open']:.3f} MID={ev['mid']:.3f} LA={ev['late']:.3f} EN={ev['end']:.3f} Win={ev['win']:.2f}% CE={ev['ce']:.3f} T1={ev['top1']:.2f}% T3={ev['top3']:.2f}% | SQ: T1R={r1['top1_reg']:.3f} MID={r1['mid_top1_reg']:.3f} Exp={r1['exp_reg']:.3f} KL1.2={r12['kl2']:.3f} KL1.3={r13['kl2']:.3f}{mark}", flush=True)

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ev = evaluate_full_h22(ema_model, va18, val500, is_ax5=True, qat=True, label=arch.upper())
    ev12 = evaluate_ax5(ema_model, va12)
    return ema_model, ev, ev12, (time.time() - t_loop) / 60.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check-bytes", "screen", "full"], required=True)
    ap.add_argument("--archs", type=str, default="v6a,v6b,v6c,v6d,v6e")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out-dir", type=str, default="artifacts/v6")
    ap.add_argument("--h21-data", type=str, default="data/corpus_v5_h21_softq.bin")
    ap.add_argument("--h22-data", type=str, default="data/corpus_v5_h22_softq2.bin")
    ap.add_argument("--oracle-ckpt", type=str, default="artifacts/v5/h23_oracle_big_softq3.pt")
    args = ap.parse_args()

    arch_list = [a.strip() for a in args.archs.split(",") if a.strip()]

    if args.mode == "check-bytes":
        dev = torch.device("cpu")
        for a in arch_list:
            m = Aoi64V6Net(a).to(dev)
            b = m.q115_byte_size()
            ns = len(m.export_tensors())
            # Exact D4-equivariance unit test on compute_pat_sums (all 8 D4 symmetries!)
            pl0 = torch.zeros(1, 14, 8, 8)
            pl0[0, 0, 3, 4] = 1; pl0[0, 1, 3, 3] = 1; pl0[0, 0, 0, 1] = 1; pl0[0, 1, 2, 0] = 1; pl0[0, 0, 6, 5] = 1; pl0[0, 1, 1, 7] = 1
            m.eval()
            max_ps_e = max_p14_e = max_p15_e = 0.0
            with torch.no_grad():
                em1 = torch.tensor([30.0])
                ps0, c14_0, c15_0 = m.compute_pat_sums(pl0, em1, qat=False)
                map14_0 = c14_0[0, m.sq_q].reshape(8, 8)
                map15_0 = c15_0[0, m.sq_q].reshape(8, 8)
                for sym in range(8):
                    pl = pl0.clone()
                    m14, m15 = map14_0.clone(), map15_0.clone()
                    if sym & 4: pl = pl.transpose(2, 3); m14 = m14.T; m15 = m15.T
                    if sym & 2: pl = pl.flip(2); m14 = m14.flip(0); m15 = m15.flip(0)
                    if sym & 1: pl = pl.flip(3); m14 = m14.flip(1); m15 = m15.flip(1)
                    ps, c14, c15 = m.compute_pat_sums(pl, em1, qat=False)
                    max_ps_e = max(max_ps_e, float((ps - ps0).abs().max()))
                    max_p14_e = max(max_p14_e, float((c14[0, m.sq_q].reshape(8, 8) - m14).abs().max()))
                    max_p15_e = max(max_p15_e, float((c15[0, m.sq_q].reshape(8, 8) - m15).abs().max()))
            print(f"  {a.upper()}: {b:6,d} B ({b/1024:.3f} KB <= 63.80 KB: {b <= 65331}) | scales={ns:2d}/80 | D4_8way err: ps={max_ps_e:.1e} p14={max_p14_e:.1e} p15={max_p15_e:.1e}")
            assert b <= 65331 and max_ps_e < 1e-5 and max_p14_e < 1e-5 and max_p15_e < 1e-5, f"FAILED check on {a}!"
        print("ALL 5 CANDIDATES PASSED BYTE CAP (<=65,331 B) & D4-EQUIVARIANCE CHECK!")
        return

    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    masks = build_extra_global_masks(device)
    val500 = dict(np.load(VAL500_NPZ))

    # Load tiered Soft-Q + deep corpora (identical to H24.1!)
    raw_h21 = load_softq_corpus(args.h21_data)
    raw_h22 = load_softq_corpus(args.h22_data)
    sq_map = {}
    for r_sq in (raw_h21, raw_h22):
        Ps = r_sq["P"].numpy().view(np.uint64); Os = r_sq["O"].numpy().view(np.uint64)
        Qs = r_sq["q"].numpy(); Ms = r_sq["move"].numpy(); Vs = r_sq["value"].numpy()
        Es = r_sq["empties"].numpy(); Fs = r_sq["flags"].numpy().astype(np.int32)
        for i in range(len(Ps)):
            p, o = int(Ps[i]), int(Os[i])
            k = g18.d4_canonical(p, o)
            if k not in sq_map:
                sq_map[k] = [p, o, Qs[i], int(Ms[i]), float(Vs[i]), float(Es[i]), int(Fs[i] >> 1), False]

    raw_d12 = load_corpus("data/corpus_d12.bin")
    raw_d18 = load_corpus("data/corpus_d18.bin")
    raw_d20 = load_corpus("data/corpus_d20.bin")
    raw_h13 = load_corpus("data/corpus_v5_h13_d16.bin")
    raw_v12 = load_corpus("data/val_corpus.bin")
    raw_v18 = load_corpus("data/val_d18.bin")

    def attach_filtered_tiered(raw_base):
        Pu = raw_base["P"].numpy().view(np.uint64); Ou = raw_base["O"].numpy().view(np.uint64)
        Vu = raw_base["value"].numpy().astype(np.float32); Mu = raw_base["move"].numpy().astype(np.int32)
        N = len(Pu)
        q_out = np.full((N, 8, 8), -128, dtype=np.int8)
        is_d10 = np.zeros(N, dtype=bool); is_d9 = np.zeros(N, dtype=bool)
        for i in range(N):
            p, o = int(Pu[i]), int(Ou[i])
            ent = sq_map.get(g18.d4_canonical(p, o))
            if ent is None: continue
            sym = find_d4_sym(ent[0], ent[1], p, o)
            qa = apply_d4_np8x8(ent[2], sym)
            ent[7] = True
            qf = qa.reshape(64).astype(np.float32)
            qm = float(qf[qf > -100].max()); q_bm = float(qf[Mu[i]]); vd = float(Vu[i])
            if not ((abs(qm - vd) >= 4.0) or ((qm - q_bm) >= 3.0) or (qm * vd < 0.0)):
                q_out[i] = qa
                if ent[6] >= 10: is_d10[i] = True
                else:            is_d9[i]  = True
        return torch.from_numpy(q_out), torch.from_numpy(is_d10), torch.from_numpy(is_d9)

    q12, d10_12, d9_12 = attach_filtered_tiered(raw_d12)
    q18, d10_18, d9_18 = attach_filtered_tiered(raw_d18)
    q20, d10_20, d9_20 = attach_filtered_tiered(raw_d20)
    q13, d10_13, d9_13 = attach_filtered_tiered(raw_h13)

    rem = [e for e in sq_map.values() if not e[7]]
    raw_op = {
        "P": torch.from_numpy(np.array([e[0] for e in rem], dtype=np.uint64).view(np.int64)),
        "O": torch.from_numpy(np.array([e[1] for e in rem], dtype=np.uint64).view(np.int64)),
        "move": torch.tensor([e[3] for e in rem], dtype=torch.long),
        "value": torch.tensor([e[4] for e in rem], dtype=torch.float32),
        "empties": torch.tensor([e[5] for e in rem], dtype=torch.float32),
    }
    qop = torch.from_numpy(np.stack([e[2] for e in rem], axis=0))
    d10_op = torch.tensor([e[6] >= 10 for e in rem], dtype=torch.bool)
    d9_op  = ~d10_op

    d12 = prep_gpu_v4(raw_d12, device, masks)
    d18 = prep_gpu_v4(raw_d18, device, masks)
    d20 = prep_gpu_v4(raw_d20, device, masks)
    h13 = prep_gpu_v4(raw_h13, device, masks)
    opd = prep_gpu_v4(raw_op,  device, masks)
    va12 = prep_gpu_v4(raw_v12, device, masks)
    va18 = prep_gpu_v4(raw_v18, device, masks)

    q_all = torch.cat([q12, q18, q20, q13, qop], dim=0).to(device)
    is_d10 = torch.cat([d10_12, d10_18, d10_20, d10_13, d10_op], dim=0).to(device)
    is_d9  = torch.cat([d9_12,  d9_18,  d9_20,  d9_13,  d9_op],  dim=0).to(device)
    pl_all = torch.cat([d12["planes"], d18["planes"], d20["planes"], h13["planes"], opd["planes"]], dim=0)
    assert torch.equal(pl_all[is_d10 | is_d9, 3] > 0.5, q_all[is_d10 | is_d9] > -100)

    em_all = torch.cat([d12["empties"], d18["empties"], d20["empties"], h13["empties"], opd["empties"]], dim=0)
    w_val = torch.cat([
        torch.full((d12["N"],), 1.0, device=device), torch.full((d18["N"],), 3.0, device=device),
        torch.full((d20["N"],), 4.5, device=device), torch.full((h13["N"],), 2.5, device=device),
        torch.full((opd["N"],), 1.0, device=device),
    ], dim=0)
    w_pol_base = torch.cat([
        torch.full((d12["N"],), 1.2, device=device), torch.full((d18["N"],), 3.0, device=device),
        torch.full((d20["N"],), 4.5, device=device), torch.full((h13["N"],), 2.5, device=device),
        torch.full((opd["N"],), 2.0, device=device),
    ], dim=0)
    w_pol = torch.where(is_d10, torch.maximum(w_pol_base, torch.full_like(w_pol_base, 3.5)), w_pol_base)
    is_deep = torch.cat([
        torch.zeros(d12["N"], dtype=torch.bool, device=device), torch.ones(d18["N"], dtype=torch.bool, device=device),
        torch.ones(d20["N"], dtype=torch.bool, device=device),  torch.ones(h13["N"], dtype=torch.bool, device=device),
        torch.zeros(opd["N"], dtype=torch.bool, device=device),
    ], dim=0)
    is_onpol = torch.zeros(pl_all.shape[0], dtype=torch.bool, device=device)
    is_onpol[-opd["N"]:] = True
    eg_ok = ~(is_onpol & (em_all >= 19.0))

    tr = {
        "planes": pl_all, "glob": torch.cat([d12["glob"], d18["glob"], d20["glob"], h13["glob"], opd["glob"]], dim=0),
        "empties": em_all, "move": torch.cat([d12["move"], d18["move"], d20["move"], h13["move"], opd["move"]], dim=0),
        "value": torch.cat([d12["value"], d18["value"], d20["value"], h13["value"], opd["value"]], dim=0),
        "w_val": w_val, "w_pol": w_pol,
        "t_val_w": torch.cat([
            torch.full((d12["N"],), 0.30, device=device), torch.full((d18["N"],), 0.14, device=device),
            torch.full((d20["N"],), 0.08, device=device), torch.full((h13["N"],), 0.18, device=device),
            torch.full((opd["N"],), 0.35, device=device),
        ], dim=0),
        "is_d10_sq": is_d10, "is_d9_sq": is_d9, "is_deep": is_deep,
        "eg_ok": eg_ok, "q_soft": q_all, "N": pl_all.shape[0],
    }

    # Precompute 2-bucket OLS datasets (d18+d20+h13 emp 10..26, val_d18 emp 10..26)
    tr_ols_raw = {k: torch.cat([raw_d18[k], raw_d20[k], raw_h13[k]], dim=0) for k in raw_d18}
    m_tr_ols = (tr_ols_raw["empties"] >= 10) & (tr_ols_raw["empties"] <= 26)
    tr_eg_raw = {k: v[m_tr_ols] for k, v in tr_ols_raw.items()}
    tr_eg = prep_gpu_v4(tr_eg_raw, device, masks)
    m_va_ols = (raw_v18["empties"] >= 10) & (raw_v18["empties"] <= 26)
    va_eg_raw = {k: v[m_va_ols] for k, v in raw_v18.items()}
    va_eg = {"planes": va18["planes"][m_va_ols.to(device)], "empties": va18["empties"][m_va_ols.to(device)]}
    tr_g = extract_eg_globals(tr_eg_raw["P"].numpy(), tr_eg_raw["O"].numpy(), tr_eg["planes"].cpu(), tr_eg_raw["empties"].numpy())
    va_g = extract_eg_globals(va_eg_raw["P"].numpy(), va_eg_raw["O"].numpy(), va_eg["planes"].cpu(), va_eg_raw["empties"].numpy())
    tr_y_ols = tr_eg_raw["value"].numpy(); tr_emp_ols = tr_eg_raw["empties"].numpy()
    va_y_ols = va_eg_raw["value"].numpy(); va_emp_ols = va_eg_raw["empties"].numpy()

    # Load or build cached 4x-TTA Oracle-v3 teacher targets ONCE
    tcache_path = os.environ.get("H26_TCACHE_PATH", "data/h26_oracle_v3_tcache.pt")
    if os.path.exists(tcache_path):
        print(f"[H26] Loading cached 4x-TTA Oracle targets from {tcache_path}...", flush=True)
        tc_cpu = torch.load(tcache_path, map_location="cpu", weights_only=False)
        t_cache = tuple(t.to(device) for t in tc_cpu)
    else:
        print(f"[H26] Building 4x-TTA cache from {args.oracle_ckpt} on N={tr['N']:,} boards...", flush=True)
        ock = torch.load(args.oracle_ckpt, map_location=device, weights_only=False)
        oracle = OracleBigPhasePol().to(device)
        oracle.load_state_dict(ock["model"], strict=True)
        oracle.eval()
        t_cache = build_oracle_teacher_cache(oracle, tr, bs=4096, n_tta=4)
        del oracle
        torch.cuda.empty_cache()
        torch.save(tuple(t.cpu() for t in t_cache), tcache_path)
    print(f"[H26] Data + 4x-TTA Oracle cache ready in {(time.time()-t0):.1f}s!", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    summary_rows = []
    for arch in arch_list:
        torch.manual_seed(2600); np.random.seed(2600)
        ema_m, ev, ev12, mins = train_v6_student(arch, tr, va18, va12, val500, t_cache, epochs=args.epochs)
        w_ols, o_all, o_18, o_22 = fit_eval_v6_2bucket_ols(ema_m, tr_eg, tr_g, tr_y_ols, tr_emp_ols, va_eg, va_g, va_y_ols, va_emp_ols)
        nb = ema_m.q115_byte_size()
        row = (arch, nb, mins, ev, ev12, o_all, o_18, o_22, w_ols)
        summary_rows.append(row)
        r1 = ev["softq500"][1.0]; r12 = ev["softq500"][1.2]; r13 = ev["softq500"][1.3]
        print(f"  >>> [{arch.upper()} DONE ({mins:.2f}m)] {nb:,}B | val_d18 ALL={ev['all']:.3f} OP={ev['open']:.3f} MID={ev['mid']:.3f} LA={ev['late']:.3f} EN={ev['end']:.3f} Win={ev['win']:.2f}% CE={ev['ce']:.3f} T1={ev['top1']:.2f}% T3={ev['top3']:.2f}% | SQ: T1R={r1['top1_reg']:.3f} MID={r1['mid_top1_reg']:.3f} Exp={r1['exp_reg']:.3f} KL1.2={r12['kl2']:.3f} KL1.3={r13['kl2']:.3f} | OLS={o_all:.4f} (18..21:{o_18:.3f}, 22..26:{o_22:.3f})", flush=True)

        if args.mode == "full":
            bin_path = os.path.join(args.out_dir, f"aoi64_{arch}_h26_q115.bin")
            pt_path  = os.path.join(args.out_dir, f"aoi64_{arch}_h26_q115.pt")
            # Also fit 1-phase pat_sums OLS for header[97..]
            ps_h = []
            with torch.no_grad():
                for s in range(0, tr_eg["planes"].shape[0], 8192):
                    ps, _, _ = ema_m.compute_pat_sums(tr_eg["planes"][s:s+8192].float(), tr_eg["empties"][s:s+8192], qat=True)
                    ps_h.append(ps.cpu())
            ols_hdr = torch.linalg.lstsq(torch.cat(ps_h, 0), torch.from_numpy(tr_y_ols)).solution.numpy().astype(np.float32)
            nb_w = ema_m.export_q115_bin(bin_path, ols_w=ols_hdr)
            torch.save({
                "model": ema_m.state_dict(), "arch": arch, "spec": V6_SPECS[arch],
                "ols_2bucket": w_ols, "ols_metrics": (o_all, o_18, o_22),
                "val_d18": ev, "val_d12": ev12, "bytes": nb_w,
            }, pt_path)
            print(f"  [SAVED] {bin_path} ({nb_w:,} B) & {pt_path}", flush=True)
            nf = ema_m.pat_fams + 7
            print(f"  [OLS_LO ({arch})] " + ", ".join(f"{x:+.5f}f" for x in w_ols[:nf]), flush=True)
            print(f"  [OLS_HI ({arch})] " + ", ".join(f"{x:+.5f}f" for x in w_ols[nf:]), flush=True)

    print(f"\n==================== H26 {args.mode.upper()} SUMMARY (epochs={args.epochs}) ====================")
    print(f"{'Arch':5s} | {'Bytes':>7s} | {'Min':>4s} | {'ALL':>5s} | {'OPEN':>5s} | {'MID':>5s} | {'LATE':>5s} | {'END':>5s} | {'Win%':>6s} | {'CE':>5s} | {'Top1%':>6s} | {'Top3%':>6s} | {'T1Reg':>5s} | {'MidR':>5s} | {'ExpR':>5s} | {'KL1.2':>5s} | {'KL1.3':>5s} | {'OLS':>6s} | {'22..26':>6s}")
    for arch, nb, mins, ev, ev12, o_all, o_18, o_22, _ in summary_rows:
        r1 = ev["softq500"][1.0]; r12 = ev["softq500"][1.2]; r13 = ev["softq500"][1.3]
        print(f"{arch.upper():5s} | {nb:7,d} | {mins:4.1f} | {ev['all']:5.3f} | {ev['open']:5.3f} | {ev['mid']:5.3f} | {ev['late']:5.3f} | {ev['end']:5.3f} | {ev['win']:6.2f} | {ev['ce']:5.3f} | {ev['top1']:6.2f} | {ev['top3']:6.2f} | {r1['top1_reg']:5.3f} | {r1['mid_top1_reg']:5.3f} | {r1['exp_reg']:5.3f} | {r12['kl2']:5.3f} | {r13['kl2']:5.3f} | {o_all:6.4f} | {o_22:6.3f}")
    print(f"[H26 {args.mode} COMPLETE in {(time.time()-t0)/60:.2f}m]")

if __name__ == "__main__":
    main()
