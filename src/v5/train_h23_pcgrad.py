#!/usr/bin/env python3
"""
H23.2 Controlled Surgical Resolution — Driven Strictly by H23.1 X-Ray (#185):
  Stage 1: Oracle-Big-SoftQ-v3 (45ep, ~10m, upgraded 4-phase pol_head):
           - Audit-1 Contradiction Filter: masks has_sq=False on matched pairs with
             |max(q)-v_deep|>=4 OR (max(q)-q[bm_deep])>=3 OR opposite non-zero sign!
           - Zero 1-hot conflict: ce_1hot = 0.0 everywhere!
           - Fix LATE 2.8x norm skew: late_mid_boost = 1.0, on-policy w_val = 1.0 (t_val_w=0.35,
             excluded from aux_eg for emp>=19 & OLS).
           - Caches 4x D4-TTA (val, win, pol) across all ~940K boards ONCE!
  Stage 2: Controlled 2-Arm Student Ablation (95ep each, <12m/model):
           - Arm A: V5-D-PCGrad (64,000 B, "OX5D", ZERO kernel edit) + Per-Channel Symmetric PCGrad
             between g_val_tot and g_pol_tot on {stem, blk0, blk1, film, final_rms}!
           - Arm B: V5-E-PhasePol (65,024 B = 63.500 KB <= 63.800 KB, "OX5E") — identical PCGrad +
             surgical +1,024 B Phase-Aware Policy Head (pol_pos_b1[2,10,32], pol_ph_w1[2,32],
             pol_film_g1[2,32], pol_w2[4,32], pol_b2[4])!
  Stage 3: 15s Post-Fix Gradient Cosine Conflict X-Ray (C_l) on Arm A & Arm B!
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
from train_q115 import q115_ste, quantize_tensor_q115
from train_v2 import load_corpus
from train_v3 import build_extra_global_masks, phase_buckets_4
from train_v4 import prep_gpu_v4
from train_v5_axial import (
    OthelloSuperAxialV5, evaluate_ax5, fit_ols_endgame_weights_ax5,
    C_IN, C_MID, POL_H, VAL_H, ORBITS, SZ_HDR, MODEL_VERSION_AX5,
)
from screen_h12 import OthelloH12Net, evaluate_h12
from train_h13 import build_oracle_teacher_cache, fit_v5d_2bucket_ols
from train_h21_softq import load_softq_corpus, VAL500_NPZ
from train_h22_softq2 import find_d4_sym, apply_d4_np8x8, evaluate_full_h22

MAGIC_OX5E = 0x4535584F  # "OX5E" (V5-E-PhasePol, 65,024 B = 63.500 KB <= 63.800 KB!)


class OracleBigPhasePol(OthelloH12Net):
    """Oracle-Big (8-Block C=64 PW_H=128) upgraded with 4-phase Policy Head matching V5-E-PhasePol!"""
    def __init__(self):
        super().__init__("oracle_big")
        P = self.pol_h  # 64
        self.pol_pos_b1  = nn.Parameter(torch.zeros(2, ORBITS, P))
        self.pol_ph_w1   = nn.Parameter(torch.zeros(2, P))
        self.pol_film_g1 = nn.Parameter(torch.zeros(2, P))
        self.pol_w2      = nn.Parameter(torch.randn(4, P) * math.sqrt(1.0 / P))
        self.pol_b2      = nn.Parameter(torch.zeros(4))

    def forward(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat: bool = False):
        B = planes14.shape[0]
        C = self.c_mid
        em_b = self.edge_mask.expand(B, 1, 8, 8)
        cx_b = self.cx_mask.expand(B, 1, 8, 8)
        pl16 = torch.cat([
            planes14[:, :8],
            planes14[:, 8:9]   * (1.0 / 16.0),
            planes14[:, 9:10]  * (1.0 / 8.0),
            planes14[:, 10:11] * (1.0 / 16.0),
            planes14[:, 11:12] * (1.0 / 8.0),
            planes14[:, 12:13] * (1.0 / 8.0),
            planes14[:, 13:14] * (1.0 / 8.0),
            em_b, cx_b,
        ], dim=1)
        ph = glob24[:, 1]; ph2 = ph * ph
        x = F.linear(pl16.permute(0, 2, 3, 1).contiguous(), self.stem_w).permute(0, 3, 1, 2)
        x = x + self.stem_pos_b[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        x = F.hardswish(x + (ph.unsqueeze(1) * self.stem_ph_w[0] + ph2.unsqueeze(1) * self.stem_ph_w[1]).view(B, C, 1, 1))
        for blk in self.blocks:
            x = blk(x, ph, ph2, qat=False)
        x = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * self.final_rms_g.view(1, C, 1, 1)

        pbw = phase_buckets_4(empties)  # [B, 4]
        w_early = (pbw[:, 0] + pbw[:, 1]).view(B, 1, 1, 1)
        w_late  = (pbw[:, 2] + pbw[:, 3]).view(B, 1, 1, 1)

        # Phase-Aware Policy Head (zero phase conflict!)
        p1 = F.linear(x.permute(0, 2, 3, 1).contiguous(), self.pol_w1).permute(0, 3, 1, 2)
        gamma_p = (1.0 + ph.unsqueeze(1) * self.pol_film_g1[0] + ph2.unsqueeze(1) * self.pol_film_g1[1]).view(B, self.pol_h, 1, 1)
        beta_p  = (ph.unsqueeze(1) * self.pol_ph_w1[0] + ph2.unsqueeze(1) * self.pol_ph_w1[1]).view(B, self.pol_h, 1, 1)
        pos_e = self.pol_pos_b1[0][self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        pos_l = self.pol_pos_b1[1][self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        p1 = F.hardswish(p1 * gamma_p + w_early * pos_e + w_late * pos_l + beta_p)
        # 4-phase readout: pw2_eff[B, P], pb2_eff[B, 1]
        pw2_eff = torch.matmul(pbw, self.pol_w2)              # [B, P]
        pb2_eff = (pbw * self.pol_b2.unsqueeze(0)).sum(dim=1, keepdim=True)  # [B, 1]
        pol_logits = (p1.reshape(B, self.pol_h, 64) * pw2_eff.unsqueeze(2)).sum(dim=1) + pb2_eff

        vin = torch.cat([
            x.mean(dim=(2, 3)),
            (x * self.edge_mask).sum(dim=(2, 3)) * (1.0 / 28.0),
            x.amax(dim=(2, 3)),
            glob24,
        ], dim=1)
        vh = F.hardswish(F.linear(vin, self.val_w1, self.val_b1))
        vb = F.linear(vh, self.val_w2, self.val_b2)
        wb = F.linear(vh, self.win_w2, self.win_b2)
        return 64.0 * torch.tanh((vb * pbw).sum(1)), (wb * pbw).sum(1), pol_logits


class OthelloSuperAxialV5EPhasePol(OthelloSuperAxialV5):
    """
    Arm B: V5-E-PhasePol ("OX5E", ARCH=4, 65,024 B = 63.500 KB <= 63.800 KB, 16-byte aligned!)
    Exact V5-D trunk + 30 pattern tables + surgical +1,024 B Phase-Aware Policy Head:
      - pol_pos_b1 [2, 10, 32] (+640 B, w_early/w_late lerp)
      - pol_ph_w1  [2, 32]     (+64 B,  ph + ph^2)
      - pol_film_g1[2, 32]     (+128 B, multiplicative FiLM gamma = 1 + ph*g0 + ph^2*g1)
      - pol_w2     [4, 32]     (+192 B, 4-phase pbw[0..3] readout)
      - pol_b2     [4]         (+6 B,   4-phase bias)
    Total RAW_I16 = 32,511 -> TOTAL_I16 = 32,512 -> 65,024 B (ZERO extra WMMA tiles!).
    """
    def __init__(self):
        super().__init__(arch="v5d")
        self.pol_pos_b1  = nn.Parameter(torch.zeros(2, ORBITS, POL_H))
        self.pol_ph_w1   = nn.Parameter(torch.zeros(2, POL_H))
        self.pol_film_g1 = nn.Parameter(torch.zeros(2, POL_H))
        self.pol_w2      = nn.Parameter(torch.randn(4, POL_H) * math.sqrt(1.0 / POL_H))
        self.pol_b2      = nn.Parameter(torch.zeros(4))

    def q115_byte_size(self) -> int:
        n_i16 = SZ_HDR + sum(p.numel() for n, p in self.named_parameters() if not n.startswith("aux_eg_"))
        return ((n_i16 + 7) // 8) * 8 * 2

    def forward(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat: bool = True):
        B = planes14.shape[0]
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

        ph = glob24[:, 1]; ph2 = ph * ph
        x = F.linear(pl16.permute(0, 2, 3, 1).contiguous(), q115_ste(self.stem_w, qat)).permute(0, 3, 1, 2)
        x = x + pat_tot.view(B, 1, 1, 1) * q115_ste(self.stem_pat_g, qat).view(1, C_MID, 1, 1)
        x = x + q115_ste(self.stem_pos_b, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        sph = q115_ste(self.stem_ph_w, qat)
        x = F.hardswish(x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, C_MID, 1, 1))

        for blk in self.blocks:
            x = blk(x, ph, ph2, qat=qat)
        x = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * q115_ste(self.final_rms_g, qat).view(1, C_MID, 1, 1)

        pbw = phase_buckets_4(empties)  # [B, 4]
        w_early = (pbw[:, 0] + pbw[:, 1]).view(B, 1, 1, 1)
        w_late  = (pbw[:, 2] + pbw[:, 3]).view(B, 1, 1, 1)

        # Phase-Aware Policy Head (matches ARCH=4 HIP kernel bit-for-bit!)
        pw1 = q115_ste(self.pol_w1, qat)
        ppb = q115_ste(self.pol_pos_b1, qat)    # [2, 10, 32]
        pph = q115_ste(self.pol_ph_w1, qat)     # [2, 32]
        pfg = q115_ste(self.pol_film_g1, qat)   # [2, 32]
        pw2 = q115_ste(self.pol_w2, qat)        # [4, 32]
        pb2 = q115_ste(self.pol_b2, qat)        # [4]

        p1 = F.linear(x.permute(0, 2, 3, 1).contiguous(), pw1).permute(0, 3, 1, 2)
        gamma_p = (1.0 + ph.unsqueeze(1) * pfg[0] + ph2.unsqueeze(1) * pfg[1]).view(B, POL_H, 1, 1)
        beta_p  = (ph.unsqueeze(1) * pph[0] + ph2.unsqueeze(1) * pph[1]).view(B, POL_H, 1, 1)
        pos_e = ppb[0][self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        pos_l = ppb[1][self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        p1 = F.hardswish(p1 * gamma_p + w_early * pos_e + w_late * pos_l + beta_p)
        pw2_eff = torch.matmul(pbw, pw2)                                    # [B, 32]
        pb2_eff = (pbw * pb2.unsqueeze(0)).sum(dim=1, keepdim=True)         # [B, 1]
        pol_logits = (p1.reshape(B, POL_H, 64) * pw2_eff.unsqueeze(2)).sum(dim=1) + pb2_eff

        vin = torch.cat([
            x.mean(dim=(2, 3)),
            (x * self.edge_mask).sum(dim=(2, 3)) * (1.0 / 28.0),
            x.amax(dim=(2, 3)),
            glob24,
            p_sums,
            q24.amax(dim=1, keepdim=True), q24.amin(dim=1, keepdim=True),
            q33.amax(dim=1, keepdim=True), q33.amin(dim=1, keepdim=True),
        ], dim=1)
        vh = F.hardswish(F.linear(vin, q115_ste(self.val_w1, qat), q115_ste(self.val_b1, qat)))
        vb = F.linear(vh, q115_ste(self.val_w2, qat), q115_ste(self.val_b2, qat)) + F.linear(p_sums, q115_ste(self.val_skip, qat))
        wb = F.linear(vh, q115_ste(self.win_w2, qat), q115_ste(self.win_b2, qat))
        val_out = 64.0 * torch.tanh((vb * pbw).sum(1))
        win_out = (wb * pbw).sum(1)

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
        tensors = [
            self.pat_c33, self.pat_c24, self.pat_edge, self.pat_diag8, self.pat_row2, self.pat_row3, self.pat_diag7,
            self.stem_w, self.stem_pat_g, self.stem_pos_b, self.stem_ph_w,
        ]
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
        scales, payload = [], []
        for t in tensors:
            q, s = quantize_tensor_q115(t)
            scales.append(s)
            payload.append(q)

        n_scales = len(scales)
        assert n_scales == 45 and n_scales <= 56, f"Unexpected scale count {n_scales}"
        raw_i16 = SZ_HDR + sum(p.size for p in payload)
        tot_i16 = ((raw_i16 + 7) // 8) * 8
        assert raw_i16 == 32512 and tot_i16 == 32512 and tot_i16 * 2 == 65024, \
            f"Size mismatch: raw_i16={raw_i16}, tot_i16={tot_i16}, bytes={tot_i16*2}"

        header = np.zeros(SZ_HDR, dtype=np.int16)
        header[0]  = np.int16(MAGIC_OX5E & 0xFFFF)
        header[1]  = np.int16((MAGIC_OX5E >> 16) & 0xFFFF)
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


def build_pcgrad_channel_groups(model):
    """
    Build exact per-channel PCGrad parameter groups for {stem, blk0, blk1, film, final_rms}.
    Each group is (C, list_of_(param, ch_dim)): every param's channel dim is transposed to dim 0 -> [C, -1]!
    """
    pdict = dict(model.named_parameters())
    groups = [
        (32, [
            (pdict["stem_w"], 0), (pdict["stem_pat_g"], 0),
            (pdict["stem_pos_b"], 1), (pdict["stem_ph_w"], 1),
        ]),
        (32, [
            (pdict["blocks.0.rms_g"], 0), (pdict["blocks.0.dw_w"], 0),
            (pdict["blocks.0.ax_w"], 1), (pdict["blocks.0.dw_b"], 0),
            (pdict["blocks.0.ph_w"], 1), (pdict["blocks.0.film_g"], 1),
            (pdict["blocks.0.pw1_w"], 1), (pdict["blocks.0.pw2_w"], 1),
            (pdict["blocks.0.pw2_b"], 0),
        ]),
        (32, [
            (pdict["blocks.1.rms_g"], 0), (pdict["blocks.1.dw_w"], 0),
            (pdict["blocks.1.ax_w"], 1), (pdict["blocks.1.dw_b"], 0),
            (pdict["blocks.1.ph_w"], 1), (pdict["blocks.1.film_g"], 1),
            (pdict["blocks.1.pw1_w"], 1), (pdict["blocks.1.pw2_w"], 1),
            (pdict["blocks.1.pw2_b"], 0),
        ]),
    ]
    pcgrad_ids = {id(p) for _, plist in groups for p, _ in plist}
    other_params = [p for p in model.parameters() if id(p) not in pcgrad_ids]
    return groups, other_params


@torch.no_grad()
def apply_per_channel_pcgrad(groups, gv_map):
    """
    Norm-safe per-channel PCGrad on multi-dim 32-channel trunk groups {stem [32,29], blk0 [32,147], blk1 [32,147]}:
      - Drops D=1 scalar groups (which zero out on opposite signs).
      - Projects GP cleanly orthogonal to GV: GP_p = GP - (dot / ||GV||^2) * GV (||GP_p|| <= ||GP||).
      - Projects GV onto GP with strict norm-safety cap ||delta_v|| <= 0.5 * ||GP|| (prevents 50x ||GV||/||GP|| noise spike!).
    """
    n_conf = 0
    n_tot = 0
    for C, plist in groups:
        gv_chunks, gp_chunks, shapes, widths = [], [], [], []
        for p, cdim in plist:
            gv = gv_map.get(id(p))
            gp = p.grad
            if gv is None: gv = torch.zeros_like(p)
            if gp is None: gp = torch.zeros_like(p)
            gv_t = gv.transpose(0, cdim).contiguous().view(C, -1) if cdim != 0 else gv.contiguous().view(C, -1)
            gp_t = gp.transpose(0, cdim).contiguous().view(C, -1) if cdim != 0 else gp.contiguous().view(C, -1)
            gv_chunks.append(gv_t); gp_chunks.append(gp_t)
            shapes.append((p.shape, cdim)); widths.append(gv_t.shape[1])

        GV = torch.cat(gv_chunks, dim=1)  # [C, D]
        GP = torch.cat(gp_chunks, dim=1)  # [C, D]
        dot = (GV * GP).sum(dim=1, keepdim=True)
        nv2 = (GV * GV).sum(dim=1, keepdim=True)
        np2 = (GP * GP).sum(dim=1, keepdim=True)
        conf = (dot < 0.0) & (nv2 > 1e-8) & (np2 > 1e-8)

        n_conf += int(conf.sum().item())
        n_tot  += C

        ap = torch.where(conf, dot / nv2.clamp_min(1e-8), torch.zeros_like(dot))
        GP_p = GP - ap * GV

        av = torch.where(conf, dot / np2.clamp_min(1e-8), torch.zeros_like(dot))
        delta_v = av * GP
        dv_n = delta_v.norm(dim=1, keepdim=True).clamp_min(1e-8)
        cap_v = (0.5 * np2.sqrt()).clamp_min(1e-8)
        delta_v = delta_v * (cap_v / dv_n).clamp_max(1.0)
        G_comb = (GV - delta_v) + GP_p

        # Scatter back to p.grad
        off = 0
        for (p, cdim), (orig_shape, _), w in zip(plist, shapes, widths):
            slc = G_comb[:, off:off + w]
            off += w
            if cdim != 0:
                tshape = list(orig_shape)
                tshape[0], tshape[cdim] = tshape[cdim], tshape[0]
                g_out = slc.view(*tshape).transpose(0, cdim).contiguous()
            else:
                g_out = slc.view(*orig_shape).contiguous()
            if p.grad is None:
                p.grad = g_out
            else:
                p.grad.copy_(g_out)
    return n_conf, n_tot


def train_h23_model(name, model, tr, va18, va12, val500, epochs, bs, lr, is_oracle, t_cache, aux_eg_lam, use_pcgrad=False, is_ax5=False):
    device = tr["planes"].device
    nbytes = model.q115_byte_size() if hasattr(model, "q115_byte_size") else 64000
    print(f"\n=== [H23.2:{name}] epochs={epochs} lr={lr} qat={not is_oracle} kd={t_cache is not None} pcgrad={use_pcgrad} bytes={nbytes:,} ({nbytes/1024:.3f} KB) ===", flush=True)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    train_fn = torch.compile(model)

    pat_params = [p for n, p in model.named_parameters() if n.startswith("pat_")]
    oth_params = [p for n, p in model.named_parameters() if not n.startswith("pat_")]
    groups_opt = [{"params": oth_params, "lr": lr, "weight_decay": 3.0e-4 if is_oracle else 2.0e-4}]
    if pat_params:
        groups_opt.append({"params": pat_params, "lr": lr * 1.25, "weight_decay": 4.0e-3})
    opt = torch.optim.AdamW(groups_opt, betas=(0.9, 0.98))

    pcg_groups, pcg_other = build_pcgrad_channel_groups(model) if use_pcgrad else (None, None)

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
    t_loop = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        use_qat = (not is_oracle) and (epoch > 10)
        perm = torch.randperm(N_train, device=device)[:n_drop]
        ep_conf, ep_tot = 0, 0

        for start in range(0, n_drop, bs):
            idx = perm[start:start + bs]
            pl = tr["planes"][idx].float()
            gl = tr["glob"][idx]
            em = tr["empties"][idx]
            yv = tr["value"][idx]
            w_val = tr["w_val"][idx]
            w_pol = tr["w_pol"][idx]
            has_sq = tr["has_softq"][idx]
            eg_ok = tr["eg_ok"][idx]
            q_mat = tr["q_soft"][idx].float()

            # D4 symmetry augmentation across planes & q_soft (and teacher pol below)
            sym = torch.randint(0, 8, (pl.shape[0],), device=device)
            mt, mv_f, mh = (sym & 4) != 0, (sym & 2) != 0, (sym & 1) != 0
            pl = torch.where(mt[:, None, None, None], pl.transpose(2, 3), pl)
            pl = torch.where(mv_f[:, None, None, None], pl.flip(2), pl)
            pl = torch.where(mh[:, None, None, None], pl.flip(3), pl)

            q_mat = torch.where(mt[:, None, None], q_mat.transpose(1, 2), q_mat)
            q_mat = torch.where(mv_f[:, None, None], q_mat.flip(1), q_mat)
            q_mat = torch.where(mh[:, None, None], q_mat.flip(2), q_mat)
            q_flat = q_mat.reshape(-1, 64)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = train_fn(pl, gl, em, qat=use_qat)
            if is_ax5:
                pred_v, win_l, pol_l, pred_eg = out[0].float(), out[1].float(), out[2].float(), out[3].float()
            else:
                pred_v, win_l, pol_l = out[0].float(), out[1].float(), out[2].float()
                pred_eg = None

            # --- VALUE + WIN + AUX_EG LOSS ---
            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * w_val).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * w_val).mean()
            loss_val_tot = loss_v + 1.15 * loss_w

            if t_cache is not None:
                t_val, t_win, t_pol = t_cache
                tv, tw, tp = t_val[idx].float(), t_win[idx].float(), t_pol[idx].float()
                loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * w_val * tr["t_val_w"][idx]).mean()
                loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * w_val * 0.20).mean()
                loss_val_tot = loss_val_tot + loss_kd_v + loss_kd_w

            if aux_eg_lam > 0.0 and pred_eg is not None:
                eg_m = ((em >= 10.0) & (em <= 26.0) & eg_ok).float()
                loss_eg = (F.smooth_l1_loss(pred_eg, yv, beta=2.0, reduction="none") * w_val * eg_m).sum() / (eg_m.sum() + 1e-6)
                loss_val_tot = loss_val_tot + aux_eg_lam * loss_eg

            # --- POLICY LOSS (ZERO 1-hot CE anywhere!) ---
            legal_m = pl[:, 3].reshape(-1, 64) > 0.5
            ml = pol_l.masked_fill(~legal_m, -1e9)
            log_p_s1 = F.log_softmax(ml, dim=1)

            q_valid = legal_m & (q_flat > -100.0) & has_sq.unsqueeze(1)
            q_max = q_flat.masked_fill(~q_valid, -1e9).amax(dim=1, keepdim=True)
            adv = (q_flat - q_max).masked_fill(~q_valid, 0.0)

            p_softq = F.softmax((adv / 2.0).masked_fill(~q_valid, -1e9), dim=1)
            kl_softq = torch.where(
                q_valid,
                p_softq * (torch.log(p_softq.clamp_min(1e-8)) - log_p_s1),
                torch.zeros_like(p_softq),
            ).sum(dim=1)

            opt_m = q_valid & (adv >= -1e-4)
            pol_opt = (pol_l * opt_m.float()).sum(dim=1, keepdim=True) / opt_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            tgt_reg = adv.clamp(-16.0, 0.0) * 0.5
            n_leg = q_valid.float().sum(dim=1).clamp_min(1.0)
            reg_loss = (F.smooth_l1_loss(pol_l - pol_opt, tgt_reg, beta=1.0, reduction="none") * q_valid.float()).sum(dim=1) / n_leg

            sq_f = has_sq.float()
            if t_cache is not None:
                tp = torch.where(mt[:, None, None], tp.transpose(1, 2), tp)
                tp = torch.where(mv_f[:, None, None], tp.flip(1), tp)
                tp = torch.where(mh[:, None, None], tp.flip(2), tp)
                tp_m = tp.reshape(-1, 64).masked_fill(~legal_m, -1e9)
                p_t = F.softmax(tp_m, dim=1)
                kl_kd = torch.where(legal_m, p_t * (torch.log(p_t.clamp_min(1e-8)) - log_p_s1), torch.zeros_like(p_t)).sum(dim=1)
                # 100% kl_kd (T_kl=1.0) on non-SoftQ boards; SoftQ + reg + kd on clean SoftQ boards; ZERO ce_1hot!
                pol_per_b = sq_f * (0.90 * kl_softq + 0.35 * reg_loss + 0.40 * kl_kd) + (1.0 - sq_f) * (1.00 * kl_kd)
                loss_pol_tot = (pol_per_b * w_pol).mean()
            else:
                # Stage 1 Oracle: 100% pure Soft-Q on clean Soft-Q boards, ZERO 1-hot CE!
                pol_per_b = sq_f * (1.05 * kl_softq + 0.35 * reg_loss)
                loss_pol_tot = (pol_per_b * w_pol).sum() / (sq_f * w_pol).sum().clamp_min(1.0) * w_val.mean().detach()

            if use_pcgrad:
                opt.zero_grad(set_to_none=True)
                loss_val_tot.backward(retain_graph=True)
                gv_map = {}
                for _, plist in pcg_groups:
                    for p, _ in plist:
                        if p.grad is not None:
                            gv_map[id(p)] = p.grad.detach().clone()
                gv_other = {id(p): p.grad.detach().clone() for p in pcg_other if p.grad is not None}

                opt.zero_grad(set_to_none=True)
                loss_pol_tot.backward()
                with torch.no_grad():
                    for p in pcg_other:
                        gv0 = gv_other.get(id(p))
                        if gv0 is not None:
                            if p.grad is None: p.grad = gv0
                            else: p.grad.add_(gv0)
                nc, nt = apply_per_channel_pcgrad(pcg_groups, gv_map)
                ep_conf += nc; ep_tot += nt
            else:
                opt.zero_grad(set_to_none=True)
                (loss_val_tot + loss_pol_tot).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()

            global_step += 1
            d = min(0.9965, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(d).add_(pm.data, alpha=1.0 - d)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            ev = evaluate_full_h22(ema_model, va18, val500, is_ax5=is_ax5, qat=(not is_oracle))
            r1 = ev["softq500"][1.0]
            comp = 0.55 * ev["all"] + 0.30 * ev["mid"] + 0.15 * ev["late"] + 0.45 * r1["kl2"] + 0.15 * r1["top1_reg"]
            mark = ""
            if epoch >= 10 and comp < best_score:
                best_score = comp
                best_state = copy.deepcopy(ema_model.state_dict())
                mark = " *BEST*"
            pcg_s = f" pcg_conf={100.0*ep_conf/max(1,ep_tot):.1f}%" if use_pcgrad else ""
            print(f"  ep={epoch:3d} ({(time.time()-t_loop)/60:.2f}m) | val_d18: ALL={ev['all']:.3f} MID={ev['mid']:.3f} LATE={ev['late']:.3f} Win={ev['win']:.2f}% Top1={ev['top1']:.2f}% | "
                  f"SoftQ500@1.0: Top1Reg={r1['top1_reg']:.3f}d ExpReg={r1['exp_reg']:.3f}d Opt={r1['opt_pct']:.1f}% KL2={r1['kl2']:.3f}{pcg_s}{mark}", flush=True)

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ev18 = evaluate_full_h22(ema_model, va18, val500, is_ax5=is_ax5, qat=(not is_oracle), label=name)
    m12 = evaluate_ax5(ema_model, va12) if is_ax5 else evaluate_h12(ema_model, va12, qat=(not is_oracle))
    t_min = (time.time() - t_loop) / 60.0
    print(f"[SUMMARY:{name}] train={t_min:.2f}m | bytes={nbytes:,} ({nbytes/1024:.3f}KB) | val_d12: RMSE={m12['rmse']:.3f} Top1={m12['pol_top1']:.2f}%", flush=True)
    return ema_model, ev18, m12


def run_postfix_xray(label, model, raw_d18, raw_d20, raw_h13, sq_map, device, masks):
    """15-second Post-Fix C_l X-Ray on Arm A / Arm B verifying conflict collapse!"""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    rng = np.random.default_rng(2323)
    # Build same 16,384 stratified matched slice (4,096 per phase)
    m_P, m_O, m_emp, m_vd, m_bm, m_q = [], [], [], [], [], []
    for rb in (raw_d20, raw_d18, raw_h13):
        Pu = rb["P"].numpy().view(np.uint64); Ou = rb["O"].numpy().view(np.uint64)
        Eu = rb["empties"].numpy().astype(np.int32); Vu = rb["value"].numpy().astype(np.float32); Mu = rb["move"].numpy().astype(np.int32)
        for i in range(len(Pu)):
            p, o = int(Pu[i]), int(Ou[i])
            ent = sq_map.get(g18.d4_canonical(p, o))
            if ent is None: continue
            sym = find_d4_sym(ent[0], ent[1], p, o)
            if sym < 0: continue
            m_P.append(p); m_O.append(o); m_emp.append(int(Eu[i])); m_vd.append(float(Vu[i])); m_bm.append(int(Mu[i]))
            m_q.append(apply_d4_np8x8(ent[2], sym))
    m_P = np.array(m_P, dtype=np.uint64); m_O = np.array(m_O, dtype=np.uint64)
    m_emp = np.array(m_emp); m_vd = np.array(m_vd); m_bm = np.array(m_bm); m_q = np.stack(m_q, 0)
    sel = np.concatenate([
        rng.choice(np.where(m_emp >= 42)[0], size=min(4096, (m_emp >= 42).sum()), replace=False),
        rng.choice(np.where((m_emp >= 23) & (m_emp <= 41))[0], size=min(4096, ((m_emp >= 23) & (m_emp <= 41)).sum()), replace=False),
        rng.choice(np.where((m_emp >= 15) & (m_emp <= 22))[0], size=min(4096, ((m_emp >= 15) & (m_emp <= 22)).sum()), replace=False),
        rng.choice(np.where(m_emp <= 14)[0], size=min(4096, (m_emp <= 14).sum()), replace=False),
    ])
    raw_sl = {
        "P": torch.from_numpy(m_P[sel].copy().view(np.int64)), "O": torch.from_numpy(m_O[sel].copy().view(np.int64)),
        "move": torch.from_numpy(m_bm[sel].astype(np.int64)), "value": torch.from_numpy(m_vd[sel].astype(np.float32)),
        "empties": torch.from_numpy(m_emp[sel].astype(np.float32)),
    }
    sl = prep_gpu_v4(raw_sl, device, masks)
    sl["q_soft"] = torch.from_numpy(m_q[sel].copy()).to(device)

    def grad_on(indices, kind):
        acc = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in model.named_parameters()}
        tot = len(indices)
        for s in range(0, tot, 2048):
            ix = indices[s:s+2048]
            pl = sl["planes"][ix].float(); gl = sl["glob"][ix]; em = sl["empties"][ix]; yv = sl["value"][ix]
            qf = sl["q_soft"][ix].float().reshape(-1, 64)
            model.zero_grad(set_to_none=True)
            out = model(pl, gl, em, qat=True)
            if kind == "val":
                ls = F.smooth_l1_loss(out[0].float(), yv, beta=1.5, reduction="sum")
            else:
                pol_l = out[2].float(); lm = pl[:, 3].reshape(-1, 64) > 0.5
                ml = pol_l.masked_fill(~lm, -1e9); lp = F.log_softmax(ml, dim=1)
                qv = lm & (qf > -100.0); qmx = qf.masked_fill(~qv, -1e9).amax(1, keepdim=True)
                adv = (qf - qmx).masked_fill(~qv, 0.0)
                psq = F.softmax((adv / 2.0).masked_fill(~qv, -1e9), dim=1)
                kl = torch.where(qv, psq * (torch.log(psq.clamp_min(1e-8)) - lp), torch.zeros_like(psq)).sum(1)
                om = qv & (adv >= -1e-4)
                po = (pol_l * om.float()).sum(1, keepdim=True) / om.float().sum(1, keepdim=True).clamp_min(1.0)
                reg = (F.smooth_l1_loss(pol_l - po, adv.clamp(-16.0, 0.0) * 0.5, beta=1.0, reduction="none") * qv.float()).sum(1) / qv.float().sum(1).clamp_min(1.0)
                ls = (0.90 * kl + 0.35 * reg).sum()
            (ls / float(tot)).backward()
            for n, p in model.named_parameters():
                if p.grad is not None: acc[n].add_(p.grad.detach().float())
        model.zero_grad(set_to_none=True)
        return acc

    def cos(u, v):
        nu, nv = u.norm().item(), v.norm().item()
        return float(torch.dot(u, v).item() / (nu * nv)) if nu > 1e-12 and nv > 1e-12 else 0.0

    def gvec(gd, pred_fn):
        vs = [g.reshape(-1) for n, g in gd.items() if pred_fn(n)]
        return torch.cat(vs) if vs else torch.zeros(1, device=device)

    all_i = torch.arange(sl["N"], device=device)
    gv = grad_on(all_i, "val"); gp = grad_on(all_i, "pol")
    em_t = sl["empties"]
    p_idx = {
        "OP": torch.where(em_t >= 42)[0], "MI": torch.where((em_t >= 23) & (em_t <= 41))[0],
        "LA": torch.where((em_t >= 15) & (em_t <= 22))[0], "EN": torch.where(em_t <= 14)[0],
    }
    gp_ph = {k: grad_on(ix, "pol") for k, ix in p_idx.items()}
    gv_ph = {k: grad_on(ix, "val") for k, ix in p_idx.items()}

    print(f"\n=== POST-FIX C_l X-RAY: {label} ===", flush=True)
    for lnm, pfn in [
        ("pol_head",  lambda n: n.startswith("pol_")),
        ("blk1_dwax", lambda n: n.startswith("blocks.1.") and not any(k in n for k in ("pw1","pw2","ph_w","film_g"))),
        ("blk1_pw",   lambda n: n.startswith("blocks.1.pw")),
        ("film",      lambda n: "ph_w" in n or "film_g" in n),
        ("trunk_all", lambda n: not n.startswith(("pol_","val_","win_","aux_eg_"))),
    ]:
        c_vp = cos(gvec(gv, pfn), gvec(gp, pfn))
        c_ol = cos(gvec(gp_ph["OP"], pfn), gvec(gp_ph["LA"], pfn))
        c_oe = cos(gvec(gp_ph["OP"], pfn), gvec(gp_ph["EN"], pfn))
        c_ml = cos(gvec(gp_ph["MI"], pfn), gvec(gp_ph["LA"], pfn))
        c_me = cos(gvec(gp_ph["MI"], pfn), gvec(gp_ph["EN"], pfn))
        c_v_ml = cos(gvec(gv_ph["MI"], pfn), gvec(gv_ph["LA"], pfn))
        print(f"  {lnm:10s} | C(V,P)={c_vp:+.3f} | PolPh: OP-LA={c_ol:+.3f} OP-EN={c_oe:+.3f} MI-LA={c_ml:+.3f} MI-EN={c_me:+.3f} | ValPh MI-LA={c_v_ml:+.3f}", flush=True)
    # Val_head phase norms (verify LATE 2.8x norm skew fixed!)
    vns = [gvec(gv_ph[k], lambda n: n.startswith(("val_","win_"))).norm().item() for k in ("OP","MI","LA","EN")]
    print(f"  val_head Phase Norms (OP/MI/LA/EN) = {vns[0]:.2f}/{vns[1]:.2f}/{vns[2]:.2f}/{vns[3]:.2f} (LA/MI={vns[2]/max(1e-6,vns[1]):.2f}x)", flush=True)
    # Per-channel blk0 & blk1 C(V,P) conflict counts
    for bi in (0, 1):
        p = f"blocks.{bi}."
        cvps = []
        for c in range(32):
            u = torch.cat([gv[p+"dw_w"][c].reshape(-1), gv[p+"ax_w"][:,c].reshape(-1), gv[p+"pw1_w"][:,c].reshape(-1), gv[p+"pw2_w"][:,c].reshape(-1)])
            v = torch.cat([gp[p+"dw_w"][c].reshape(-1), gp[p+"ax_w"][:,c].reshape(-1), gp[p+"pw1_w"][:,c].reshape(-1), gp[p+"pw2_w"][:,c].reshape(-1)])
            cvps.append(cos(u, v))
        cvps = np.array(cvps)
        print(f"  blk{bi} 32ch C(V,P): min={cvps.min():+.3f} med={np.median(cvps):+.3f} max={cvps.max():+.3f} | <-0.10: {(cvps<-0.10).sum()}/32", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h21-data", type=str, default="data/corpus_v5_h21_softq.bin")
    ap.add_argument("--h22-data", type=str, default="data/corpus_v5_h22_softq2.bin")
    ap.add_argument("--out-dir", type=str, default="artifacts/v5")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--oracle-epochs", type=int, default=45)
    ap.add_argument("--student-epochs", type=int, default=95)
    ap.add_argument("--skip-oracle", action="store_true")
    ap.add_argument("--skip-arm-a", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    import torch._functorch.config as _fc
    _fc.donated_buffer = False
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dry_run:
        m_b = OthelloSuperAxialV5EPhasePol().to(device)
        nb = m_b.export_q115_bin("/tmp/test_v5e_phasepol.bin")
        os.remove("/tmp/test_v5e_phasepol.bin")
        assert nb == 65024
        print(f"[DRY-RUN OK] V5-E-PhasePol exact bytes = {nb:,} B ({nb/1024:.3f} KB <= 63.800 KB)!", flush=True)
        return

    masks = build_extra_global_masks(device)
    val500 = dict(np.load(VAL500_NPZ))

    # 1. Load H21 + H22 Soft-Q corpora
    raw_h21 = load_softq_corpus(args.h21_data)
    raw_h22 = load_softq_corpus(args.h22_data)
    sq_map = {}
    for r_sq in (raw_h21, raw_h22):
        Ps = r_sq["P"].numpy().view(np.uint64); Os = r_sq["O"].numpy().view(np.uint64)
        Qs = r_sq["q"].numpy(); Ms = r_sq["move"].numpy(); Vs = r_sq["value"].numpy(); Es = r_sq["empties"].numpy()
        for i in range(len(Ps)):
            p, o = int(Ps[i]), int(Os[i])
            k = g18.d4_canonical(p, o)
            if k not in sq_map:
                sq_map[k] = [p, o, Qs[i], int(Ms[i]), float(Vs[i]), float(Es[i]), False]

    raw_d12 = load_corpus("data/corpus_d12.bin")
    raw_d18 = load_corpus("data/corpus_d18.bin")
    raw_d20 = load_corpus("data/corpus_d20.bin")
    raw_h13 = load_corpus("data/corpus_v5_h13_d16.bin")
    raw_v12 = load_corpus("data/val_corpus.bin")
    raw_v18 = load_corpus("data/val_d18.bin")

    # 2. Attach Soft-Q with Audit-1 Contradiction Filter!
    #    Mask has_sq=False if |max(q)-v_deep|>=4 OR (max(q)-q[bm_deep])>=3 OR opposite non-zero sign!
    tot_matched = 0
    tot_filtered = 0
    def attach_filtered(raw_base, tag):
        nonlocal tot_matched, tot_filtered
        Pu = raw_base["P"].numpy().view(np.uint64); Ou = raw_base["O"].numpy().view(np.uint64)
        Vu = raw_base["value"].numpy().astype(np.float32); Mu = raw_base["move"].numpy().astype(np.int32)
        N = len(Pu)
        q_out = np.full((N, 8, 8), -128, dtype=np.int8)
        has_out = np.zeros(N, dtype=bool)
        matched = filtered = 0
        for i in range(N):
            p, o = int(Pu[i]), int(Ou[i])
            ent = sq_map.get(g18.d4_canonical(p, o))
            if ent is None: continue
            sym = find_d4_sym(ent[0], ent[1], p, o)
            assert sym >= 0
            qa = apply_d4_np8x8(ent[2], sym)
            ent[6] = True
            matched += 1
            qf = qa.reshape(64).astype(np.float32)
            qm = float(qf[qf > -100].max())
            q_bm = float(qf[Mu[i]])
            vd = float(Vu[i])
            is_contradict = (abs(qm - vd) >= 4.0) or ((qm - q_bm) >= 3.0) or (qm * vd < 0.0)
            if is_contradict:
                filtered += 1
            else:
                q_out[i] = qa
                has_out[i] = True
        tot_matched += matched; tot_filtered += filtered
        print(f"  [AUDIT-1 FILTER {tag:4s}] matched={matched:7,d} | filtered_contradictions={filtered:5,d} ({100.0*filtered/max(1,matched):.2f}%) | kept_clean={matched-filtered:7,d}", flush=True)
        return torch.from_numpy(q_out), torch.from_numpy(has_out)

    q_d12, h_d12 = attach_filtered(raw_d12, "d12")
    q_d18, h_d18 = attach_filtered(raw_d18, "d18")
    q_d20, h_d20 = attach_filtered(raw_d20, "d20")
    q_h13, h_h13 = attach_filtered(raw_h13, "h13")
    print(f"  [AUDIT-1 FILTER TOTAL] matched={tot_matched:,} | filtered={tot_filtered:,} ({100.0*tot_filtered/max(1,tot_matched):.2f}%) | kept_clean={tot_matched-tot_filtered:,}", flush=True)

    rem_P, rem_O, rem_M, rem_V, rem_E, rem_Q = [], [], [], [], [], []
    for ent in sq_map.values():
        if not ent[6]:
            rem_P.append(ent[0]); rem_O.append(ent[1]); rem_Q.append(ent[2])
            rem_M.append(ent[3]); rem_V.append(ent[4]); rem_E.append(ent[5])
    raw_onpol = {
        "P": torch.from_numpy(np.array(rem_P, dtype=np.uint64).view(np.int64)),
        "O": torch.from_numpy(np.array(rem_O, dtype=np.uint64).view(np.int64)),
        "move": torch.tensor(rem_M, dtype=torch.long),
        "value": torch.tensor(rem_V, dtype=torch.float32),
        "empties": torch.tensor(rem_E, dtype=torch.float32),
    }
    q_onpol = torch.from_numpy(np.stack(rem_Q, axis=0))
    h_onpol = torch.ones(len(rem_P), dtype=torch.bool)

    d12 = prep_gpu_v4(raw_d12, device, masks)
    d18 = prep_gpu_v4(raw_d18, device, masks)
    d20 = prep_gpu_v4(raw_d20, device, masks)
    h13 = prep_gpu_v4(raw_h13, device, masks)
    opd = prep_gpu_v4(raw_onpol, device, masks)
    va12 = prep_gpu_v4(raw_v12, device, masks)
    va18 = prep_gpu_v4(raw_v18, device, masks)

    q_all = torch.cat([q_d12, q_d18, q_d20, q_h13, q_onpol], dim=0).to(device)
    has_sq = torch.cat([h_d12, h_d18, h_d20, h_h13, h_onpol], dim=0).to(device)
    pl_all = torch.cat([d12["planes"], d18["planes"], d20["planes"], h13["planes"], opd["planes"]], dim=0)
    assert torch.equal(pl_all[has_sq, 3] > 0.5, q_all[has_sq] > -100), "FATAL: D4 legal-mask mismatch!"

    emp_all = torch.cat([d12["empties"], d18["empties"], d20["empties"], h13["empties"], opd["empties"]], dim=0)
    # Fix LATE 2.8x norm skew: late_mid_boost = 1.0, on-policy w_val = 1.0!
    w_val = torch.cat([
        torch.full((d12["N"],), 1.0, device=device),
        torch.full((d18["N"],), 3.0, device=device),
        torch.full((d20["N"],), 4.5, device=device),
        torch.full((h13["N"],), 2.5, device=device),
        torch.full((opd["N"],), 1.0, device=device),
    ], dim=0)
    # Balanced Pol/Val weights: w_pol = 2.8 on clean Soft-Q, 1.2 on KD-only (crisp policy without 5x on-policy spike!)
    w_pol = torch.where(has_sq, torch.full_like(w_val, 2.8), torch.full_like(w_val, 1.2))

    is_onpol = torch.zeros(pl_all.shape[0], dtype=torch.bool, device=device)
    is_onpol[-opd["N"]:] = True
    eg_ok = ~(is_onpol & (emp_all >= 19.0))

    N_tot = pl_all.shape[0]
    tr = {
        "planes":  pl_all,
        "glob":    torch.cat([d12["glob"], d18["glob"], d20["glob"], h13["glob"], opd["glob"]], dim=0),
        "empties": emp_all,
        "move":    torch.cat([d12["move"], d18["move"], d20["move"], h13["move"], opd["move"]], dim=0),
        "value":   torch.cat([d12["value"], d18["value"], d20["value"], h13["value"], opd["value"]], dim=0),
        "w_val":   w_val,
        "w_pol":   w_pol,
        "t_val_w": torch.cat([
            torch.full((d12["N"],), 0.30, device=device),
            torch.full((d18["N"],), 0.14, device=device),
            torch.full((d20["N"],), 0.08, device=device),
            torch.full((h13["N"],), 0.18, device=device),
            torch.full((opd["N"],), 0.35, device=device),
        ], dim=0),
        "q_soft": q_all,
        "has_softq": has_sq,
        "eg_ok": eg_ok,
        "N": N_tot,
    }
    print(f"[H23.2] Prepped clean corpus in {time.time()-t0:.1f}s: total={N_tot:,} | clean_SoftQ={int(has_sq.sum().item()):,} | ce_1hot=0.0 | late_mid_boost=1.0 | D4 verify=100%", flush=True)

    # ========================================================================
    # Stage 1: Oracle-Big-SoftQ-v3 (45ep, 4-phase pol_head, 0 1-hot conflict!)
    # ========================================================================
    oracle_ckpt_path = os.path.join(args.out_dir, "h23_oracle_big_softq3.pt")
    if args.skip_oracle and os.path.isfile(oracle_ckpt_path):
        oracle_ema = OracleBigPhasePol().to(device)
        ck_o = torch.load(oracle_ckpt_path, map_location=device, weights_only=False)
        oracle_ema.load_state_dict(ck_o["model"], strict=True)
        oracle_ema.eval()
        print(f"[H23.2] Loaded existing Stage-1 Oracle-Big-SoftQ-v3 from {oracle_ckpt_path}!", flush=True)
        t_cache = build_oracle_teacher_cache(oracle_ema, tr, bs=args.batch_size, n_tta=4)
        del oracle_ema, ck_o
        torch.cuda.empty_cache()
    else:
        torch.manual_seed(2342); np.random.seed(2342)
        oracle = OracleBigPhasePol().to(device)
        oracle_ema, ev18_o, m12_o = train_h23_model(
            "oracle_big_h23_softq3", oracle, tr, va18, va12, val500,
            epochs=args.oracle_epochs, bs=args.batch_size, lr=4.0e-3,
            is_oracle=True, t_cache=None, aux_eg_lam=0.0, use_pcgrad=False, is_ax5=False,
        )
        torch.save({"model": oracle_ema.state_dict(), "val_d18": ev18_o, "val_d12": m12_o}, oracle_ckpt_path)
        t_cache = build_oracle_teacher_cache(oracle_ema, tr, bs=args.batch_size, n_tta=4)
        del oracle, oracle_ema
        torch.cuda.empty_cache()

    tr_hdr_ols = {k: v[:-opd["N"]] for k, v in tr.items() if torch.is_tensor(v)}
    tr_hdr_ols["N"] = N_tot - opd["N"]

    # ========================================================================
    # Stage 2A: Arm A — V5-D-CleanSoftQ (64,000 B, "OX5D", ZERO kernel edit!)
    #   (Per-minibatch PCGrad falsified in H23.2 micro-ablation: Sym 5.015/45.7%, Asym 4.506/48.4% vs Joint 4.454/50.0% @ ep10!)
    # ========================================================================
    pt_a = os.path.join(args.out_dir, "v5d_h23_clean_q115.pt")
    if args.skip_arm_a and os.path.isfile(pt_a):
        arm_a_ema = OthelloSuperAxialV5(arch="v5d").to(device)
        arm_a_ema.load_state_dict(torch.load(pt_a, map_location=device, weights_only=False)["model"], strict=False)
        print(f"[H23.2 Arm A] Loaded existing {pt_a}, running Post-Fix X-Ray!", flush=True)
        run_postfix_xray("Arm A: V5-D-CleanSoftQ (64,000 B)", arm_a_ema, raw_d18, raw_d20, raw_h13, sq_map, device, masks)
        del arm_a_ema
        torch.cuda.empty_cache()
    else:
        torch.manual_seed(2342); np.random.seed(2342)
        arm_a = OthelloSuperAxialV5(arch="v5d").to(device)
        arm_a_ema, ev18_a, m12_a = train_h23_model(
            "armA_v5d_h23_clean", arm_a, tr, va18, va12, val500,
            epochs=args.student_epochs, bs=args.batch_size, lr=1.0e-2,
            is_oracle=False, t_cache=t_cache, aux_eg_lam=0.06, use_pcgrad=False, is_ax5=True,
        )
        ols_a = fit_ols_endgame_weights_ax5(arm_a_ema, tr_hdr_ols)
        bin_a = os.path.join(args.out_dir, "v5d_h23_clean_q115.bin")
        nb_a = arm_a_ema.export_q115_bin(bin_a, ols_w=ols_a)
        torch.save({"model": arm_a_ema.state_dict(), "arch": "v5d", "ols_w": ols_a, "val_d18": ev18_a, "val_d12": m12_a}, pt_a)
        print(f"[H23.2 Arm A] Exported V5-D-CleanSoftQ -> {bin_a} ({nb_a:,} B = {nb_a/1024:.3f} KB <= 63.80 KB)", flush=True)
        fit_v5d_2bucket_ols(arm_a_ema, [raw_d18, raw_d20, raw_h13, raw_v18], device, masks)
        run_postfix_xray("Arm A: V5-D-CleanSoftQ (64,000 B)", arm_a_ema, raw_d18, raw_d20, raw_h13, sq_map, device, masks)
        del arm_a, arm_a_ema
        torch.cuda.empty_cache()

    # ========================================================================
    # Stage 2B: Arm B — V5-E-PhasePol (65,024 B = 63.500 KB, "OX5E"!)
    # ========================================================================
    torch.manual_seed(2342); np.random.seed(2342)
    arm_b = OthelloSuperAxialV5EPhasePol().to(device)
    arm_b_ema, ev18_b, m12_b = train_h23_model(
        "armB_v5e_h23_phasepol", arm_b, tr, va18, va12, val500,
        epochs=args.student_epochs, bs=args.batch_size, lr=1.0e-2,
        is_oracle=False, t_cache=t_cache, aux_eg_lam=0.06, use_pcgrad=False, is_ax5=True,
    )
    ols_b = fit_ols_endgame_weights_ax5(arm_b_ema, tr_hdr_ols)
    bin_b = os.path.join(args.out_dir, "v5e_h23_phasepol_q115.bin")
    nb_b = arm_b_ema.export_q115_bin(bin_b, ols_w=ols_b)
    torch.save({"model": arm_b_ema.state_dict(), "arch": "v5e_phasepol", "ols_w": ols_b, "val_d18": ev18_b, "val_d12": m12_b},
               os.path.join(args.out_dir, "v5e_h23_phasepol_q115.pt"))
    print(f"[H23.2 Arm B] Exported V5-E-PhasePol -> {bin_b} ({nb_b:,} B = {nb_b/1024:.3f} KB <= 63.80 KB)", flush=True)
    fit_v5d_2bucket_ols(arm_b_ema, [raw_d18, raw_d20, raw_h13, raw_v18], device, masks)
    run_postfix_xray("Arm B: V5-E-PhasePol (65,024 B)", arm_b_ema, raw_d18, raw_d20, raw_h13, sq_map, device, masks)
    del arm_b, arm_b_ema, t_cache
    torch.cuda.empty_cache()

    print(f"\n[H23.2 ALL DONE] total_wall={(time.time()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
