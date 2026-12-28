#!/usr/bin/env python3
"""
QAT (Q1.15 int16) Trainer & Binary Exporter for OthelloSRAMNet-v1
- Exact 65,264-byte (63.73 KB <= 63.80 KB) Q1.15 binary matching src/model_spec.hpp & src/eval_lds.hip
- Precomputes exact D4-equivariant 8-plane features + 16 global scalars once on GPU (~2s for 450K!)
- Exact 8x D4 dihedral symmetry augmentation on GPU every batch
- Joint Value (SmoothL1 disc diff + BCE win prob) + Policy (CrossEntropy w/ mild label smoothing) + EMA
- Exports artifacts/othello_64kb_q115.bin and verifies Python-vs-HIP bit-parity < 5e-4
"""

import argparse
import copy
import math
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_MAGIC = 0x3152534F  # "OSR1"
MODEL_VERSION = 1
M_C_IN = 8
M_C = 32
M_BLOCKS = 5
M_PW_H = 64
M_POL_H = 16
M_VAL_IN = 112
M_VAL_H = 48
M_ORBITS = 10
M_SCALES = 53
MODEL_RAW_I16 = 32629
MODEL_TOTAL_I16 = 32632
MODEL_TOTAL_BYTES = MODEL_TOTAL_I16 * 2  # 65,264 bytes (63.73 KB <= 65,331 B)


def build_d4_orbit_map() -> torch.Tensor:
    tbl = [
        0, 1, 2, 3,
        1, 4, 5, 6,
        2, 5, 7, 8,
        3, 6, 8, 9,
    ]
    out = torch.zeros(8, 8, dtype=torch.long)
    for r in range(8):
        for c in range(8):
            rr = 7 - r if r > 3 else r
            cc = 7 - c if c > 3 else c
            if rr > cc:
                rr, cc = cc, rr
            out[r, c] = tbl[rr * 4 + cc]
    return out


def build_diag_matrices():
    d1 = torch.zeros(64, 64, dtype=torch.float32)
    d2 = torch.zeros(64, 64, dtype=torch.float32)
    for i in range(64):
        ri, ci = i // 8, i % 8
        for j in range(64):
            rj, cj = j // 8, j % 8
            if (ri - ci) == (rj - cj):
                d1[i, j] = 1.0
            if (ri + ci) == (rj + cj):
                d2[i, j] = 1.0
    return d1, d2


def build_edge_mask() -> torch.Tensor:
    m = torch.zeros(8, 8, dtype=torch.float32)
    m[0, :] = 1.0
    m[7, :] = 1.0
    m[:, 0] = 1.0
    m[:, 7] = 1.0
    return m


@torch.no_grad()
def unpack_u64_to_8x8(bb: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(64, device=bb.device, dtype=torch.int64)
    bits = ((bb.unsqueeze(-1) >> shifts) & 1).to(torch.float32)
    return bits.view(-1, 8, 8)


@torch.no_grad()
def legal_moves_8x8(P: torch.Tensor, O: torch.Tensor) -> torch.Tensor:
    Pb = P > 0.5
    Ob = O > 0.5
    empty = ~(Pb | Ob)
    moves = torch.zeros_like(Pb)
    dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for dr, dc in dirs:
        def shift(t):
            out = torch.zeros_like(t)
            r_src = slice(0, 8 - dr) if dr > 0 else (slice(-dr, 8) if dr < 0 else slice(0, 8))
            r_dst = slice(dr, 8) if dr > 0 else (slice(0, 8 + dr) if dr < 0 else slice(0, 8))
            c_src = slice(0, 8 - dc) if dc > 0 else (slice(-dc, 8) if dc < 0 else slice(0, 8))
            c_dst = slice(dc, 8) if dc > 0 else (slice(0, 8 + dc) if dc < 0 else slice(0, 8))
            out[:, r_dst, c_dst] = t[:, r_src, c_src]
            return out

        t = Ob & shift(Pb)
        for _ in range(5):
            t = t | (Ob & shift(t))
        moves = moves | (empty & shift(t))
    return moves.to(torch.float32)


@torch.no_grad()
def frontier_8x8(discs: torch.Tensor, empty: torch.Tensor) -> torch.Tensor:
    adj = F.max_pool2d(empty.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    return discs * adj


@torch.no_grad()
def edge_stable_8x8(P: torch.Tensor) -> torch.Tensor:
    Pb = P > 0.5
    B = Pb.shape[0]
    dev = Pb.device
    st = torch.zeros_like(Pb)

    top = torch.zeros((B, 8), dtype=torch.bool, device=dev)
    top[:, 0] = Pb[:, 0, 0]
    top[:, 7] = Pb[:, 0, 7]
    pt = Pb[:, 0, :]
    for _ in range(6):
        l = torch.zeros_like(top); l[:, 1:] = top[:, :-1]
        r = torch.zeros_like(top); r[:, :-1] = top[:, 1:]
        top = top | (pt & (l | r))
    st[:, 0, :] |= top

    bot = torch.zeros((B, 8), dtype=torch.bool, device=dev)
    bot[:, 0] = Pb[:, 7, 0]
    bot[:, 7] = Pb[:, 7, 7]
    pb = Pb[:, 7, :]
    for _ in range(6):
        l = torch.zeros_like(bot); l[:, 1:] = bot[:, :-1]
        r = torch.zeros_like(bot); r[:, :-1] = bot[:, 1:]
        bot = bot | (pb & (l | r))
    st[:, 7, :] |= bot

    left = torch.zeros((B, 8), dtype=torch.bool, device=dev)
    left[:, 0] = Pb[:, 0, 0]
    left[:, 7] = Pb[:, 7, 0]
    pl = Pb[:, :, 0]
    for _ in range(6):
        u = torch.zeros_like(left); u[:, 1:] = left[:, :-1]
        d = torch.zeros_like(left); d[:, :-1] = left[:, 1:]
        left = left | (pl & (u | d))
    st[:, :, 0] |= left

    right = torch.zeros((B, 8), dtype=torch.bool, device=dev)
    right[:, 0] = Pb[:, 0, 7]
    right[:, 7] = Pb[:, 7, 7]
    pr = Pb[:, :, 7]
    for _ in range(6):
        u = torch.zeros_like(right); u[:, 1:] = right[:, :-1]
        d = torch.zeros_like(right); d[:, :-1] = right[:, 1:]
        right = right | (pr & (u | d))
    st[:, :, 7] |= right

    return st.to(torch.float32)


@torch.no_grad()
def extract_features(P: torch.Tensor, O: torch.Tensor):
    empty = (1.0 - P - O).clamp(0.0, 1.0)
    legal_p = legal_moves_8x8(P, O)
    legal_o = legal_moves_8x8(O, P)
    front_p = frontier_8x8(P, empty)
    front_o = frontier_8x8(O, empty)
    stable_p = edge_stable_8x8(P)
    stable_o = edge_stable_8x8(O)

    planes = torch.stack([
        P, O, empty, legal_p, legal_o, front_p, front_o, stable_p - stable_o
    ], dim=1)

    p_cnt = P.sum(dim=(1, 2))
    o_cnt = O.sum(dim=(1, 2))
    empties = 64.0 - p_cnt - o_cnt
    mob_p = legal_p.sum(dim=(1, 2))
    mob_o = legal_o.sum(dim=(1, 2))
    fr_p = front_p.sum(dim=(1, 2))
    fr_o = front_o.sum(dim=(1, 2))
    cor_p = P[:, 0, 0] + P[:, 0, 7] + P[:, 7, 0] + P[:, 7, 7]
    cor_o = O[:, 0, 0] + O[:, 0, 7] + O[:, 7, 0] + O[:, 7, 7]
    x_p = P[:, 1, 1] + P[:, 1, 6] + P[:, 6, 1] + P[:, 6, 6]
    x_o = O[:, 1, 1] + O[:, 1, 6] + O[:, 6, 1] + O[:, 6, 6]
    st_p = stable_p.sum(dim=(1, 2))
    st_o = stable_o.sum(dim=(1, 2))

    glob = torch.stack([
        (p_cnt - o_cnt) / 64.0,
        empties / 60.0,
        (empties.to(torch.int64) & 1).to(torch.float32),
        mob_p / 32.0,
        mob_o / 32.0,
        (mob_p - mob_o) / 32.0,
        (mob_p == 0).to(torch.float32),
        (mob_o == 0).to(torch.float32),
        fr_p / 32.0,
        fr_o / 32.0,
        cor_p * 0.25,
        cor_o * 0.25,
        x_p * 0.25,
        x_o * 0.25,
        st_p / 28.0,
        st_o / 28.0,
    ], dim=1)

    return planes, glob, empties


@torch.no_grad()
def precompute_gpu_dataset(data: dict, device: torch.device, chunk: int = 8192):
    """Precompute exact [N, 8, 8, 8] int8 planes + [N, 16] float32 glob + [N] empties on GPU once."""
    N = data["P"].shape[0]
    planes_all = torch.empty((N, 8, 8, 8), dtype=torch.int8, device=device)
    glob_all = torch.empty((N, 16), dtype=torch.float32, device=device)
    emp_all = torch.empty((N,), dtype=torch.float32, device=device)

    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        P = unpack_u64_to_8x8(data["P"][i:j].to(device))
        O = unpack_u64_to_8x8(data["O"][i:j].to(device))
        pl, gl, em = extract_features(P, O)
        planes_all[i:j] = pl.to(torch.int8)
        glob_all[i:j] = gl
        emp_all[i:j] = em

    return {
        "planes": planes_all,
        "glob": glob_all,
        "empties": emp_all,
        "move": data["move"].to(device),
        "value": data["value"].to(device),
        "game_result": data["game_result"].to(device),
        "N": N,
    }


@torch.no_grad()
def apply_d4_planes(planes: torch.Tensor, move: torch.Tensor):
    """Exact 8x D4 dihedral symmetry on precomputed [B, 8, 8, 8] planes & [B] move (all 8 planes are D4-equivariant!)."""
    B = planes.shape[0]
    dev = planes.device
    sym = torch.randint(0, 8, (B,), device=dev)
    r = move // 8
    c = move % 8

    m_t = (sym & 4) != 0
    m_v = (sym & 2) != 0
    m_h = (sym & 1) != 0

    planes = torch.where(m_t[:, None, None, None], planes.transpose(2, 3), planes)
    r, c = torch.where(m_t, c, r), torch.where(m_t, r, c)

    planes = torch.where(m_v[:, None, None, None], planes.flip(2), planes)
    r = torch.where(m_v, 7 - r, r)

    planes = torch.where(m_h[:, None, None, None], planes.flip(3), planes)
    c = torch.where(m_h, 7 - c, c)

    return planes.contiguous(), r * 8 + c


def q115_ste(w: torch.Tensor, quantize: bool = True):
    if not quantize:
        return w
    max_abs = w.detach().abs().amax().clamp(min=1e-4)
    scale_f16 = max_abs.to(torch.float16).to(torch.float32)
    step = scale_f16 / 32768.0
    q = torch.round(w / step).clamp(-32767.0, 32767.0)
    w_q = q * step
    return w + (w_q - w).detach()


def quantize_tensor_q115(w: torch.Tensor):
    w_cpu = w.detach().float().cpu().contiguous()
    max_abs = float(w_cpu.abs().max().item())
    if max_abs < 1e-4:
        max_abs = 1e-4
    scale_f16_t = torch.tensor(max_abs, dtype=torch.float16)
    scale_f32 = float(scale_f16_t.float().item())
    step = scale_f32 / 32768.0
    q = torch.round(w_cpu / step).clamp(-32767.0, 32767.0).to(torch.int16).numpy()
    scale_bits = int(scale_f16_t.view(torch.uint16).item())
    return q.reshape(-1), scale_bits


class AxialSpatialBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.rms_g = nn.Parameter(torch.ones(M_C))
        self.dw_w = nn.Parameter(torch.randn(M_C, 9) * (1.0 / 3.0))
        self.ax_w = nn.Parameter(torch.zeros(5, M_C))
        self.dw_b = nn.Parameter(torch.zeros(M_C))
        self.pw1_w = nn.Parameter(torch.randn(M_PW_H, M_C) * math.sqrt(2.0 / M_C))
        self.pw1_b = nn.Parameter(torch.zeros(M_PW_H))
        self.pw2_w = nn.Parameter(torch.randn(M_PW_H, M_C) * math.sqrt(1.0 / (M_PW_H * M_BLOCKS)))
        self.pw2_b = nn.Parameter(torch.zeros(M_C))

    def forward(self, x, d1_mat, d2_mat, qat: bool = True):
        B = x.shape[0]
        rms_g = q115_ste(self.rms_g, qat)
        dw_w = q115_ste(self.dw_w, qat)
        ax_w = q115_ste(self.ax_w, qat)
        dw_b = q115_ste(self.dw_b, qat)
        pw1_w = q115_ste(self.pw1_w, qat)
        pw1_b = q115_ste(self.pw1_b, qat)
        pw2_w = q115_ste(self.pw2_w, qat)
        pw2_b = q115_ste(self.pw2_b, qat)

        inv_rms = torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5)
        xn = x * inv_rms * rms_g.view(1, M_C, 1, 1)

        dw = F.conv2d(xn, dw_w.view(M_C, 1, 3, 3), padding=1, groups=M_C)

        row_s = xn.sum(dim=3, keepdim=True) * 0.125
        col_s = xn.sum(dim=2, keepdim=True) * 0.125
        xn_flat = xn.reshape(B, M_C, 64)
        d1_s = torch.matmul(xn_flat, d1_mat).view(B, M_C, 8, 8) * 0.125
        d2_s = torch.matmul(xn_flat, d2_mat).view(B, M_C, 8, 8) * 0.125
        g_s = xn.mean(dim=(2, 3), keepdim=True)

        u = (
            dw
            + row_s * ax_w[0].view(1, M_C, 1, 1)
            + col_s * ax_w[1].view(1, M_C, 1, 1)
            + d1_s * ax_w[2].view(1, M_C, 1, 1)
            + d2_s * ax_w[3].view(1, M_C, 1, 1)
            + g_s * ax_w[4].view(1, M_C, 1, 1)
            + dw_b.view(1, M_C, 1, 1)
        )

        h = F.relu(F.conv2d(u, pw1_w.view(M_PW_H, M_C, 1, 1), pw1_b))
        out = F.conv2d(h, pw2_w.t().contiguous().view(M_C, M_PW_H, 1, 1), pw2_b)
        return x + out


class OthelloSRAMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_w = nn.Parameter(torch.randn(M_C, M_C_IN, 9) * math.sqrt(2.0 / (M_C_IN * 9)))
        self.stem_pos_b = nn.Parameter(torch.zeros(M_ORBITS, M_C))
        self.stem_phase_w = nn.Parameter(torch.zeros(2, M_C))

        self.blocks = nn.ModuleList([AxialSpatialBlock() for _ in range(M_BLOCKS)])
        self.final_rms_g = nn.Parameter(torch.ones(M_C))

        self.pol_w1 = nn.Parameter(torch.randn(M_POL_H, M_C) * math.sqrt(2.0 / M_C))
        self.pol_pos_b1 = nn.Parameter(torch.zeros(M_ORBITS, M_POL_H))
        self.pol_phase_w1 = nn.Parameter(torch.zeros(M_POL_H))
        self.pol_w2 = nn.Parameter(torch.randn(M_POL_H) * math.sqrt(1.0 / M_POL_H))
        self.pol_b2 = nn.Parameter(torch.zeros(1))

        self.val_w1 = nn.Parameter(torch.randn(M_VAL_H, M_VAL_IN) * math.sqrt(2.0 / M_VAL_IN))
        self.val_b1 = nn.Parameter(torch.zeros(M_VAL_H))
        self.val_w2 = nn.Parameter(torch.randn(4, M_VAL_H) * math.sqrt(1.0 / M_VAL_H))
        self.val_b2 = nn.Parameter(torch.zeros(4))

        self.register_buffer("orbit_map", build_d4_orbit_map())
        d1, d2 = build_diag_matrices()
        self.register_buffer("d1_mat", d1)
        self.register_buffer("d2_mat", d2)
        self.register_buffer("edge_mask", build_edge_mask().view(1, 1, 8, 8))

    def forward(self, planes, glob, empties, qat: bool = True):
        stem_w = q115_ste(self.stem_w, qat)
        stem_pos_b = q115_ste(self.stem_pos_b, qat)
        stem_phase_w = q115_ste(self.stem_phase_w, qat)

        phase = glob[:, 1]
        phase2 = phase * phase

        x = F.conv2d(planes, stem_w.view(M_C, M_C_IN, 3, 3), padding=1)
        pos_b = stem_pos_b[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        ph_b = (
            phase.unsqueeze(1) * stem_phase_w[0].unsqueeze(0)
            + phase2.unsqueeze(1) * stem_phase_w[1].unsqueeze(0)
        ).unsqueeze(-1).unsqueeze(-1)
        x = x + pos_b + ph_b

        for blk in self.blocks:
            x = blk(x, self.d1_mat, self.d2_mat, qat=qat)

        final_rms_g = q115_ste(self.final_rms_g, qat)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5)
        x = x * inv_rms * final_rms_g.view(1, M_C, 1, 1)

        pol_w1 = q115_ste(self.pol_w1, qat)
        pol_pos_b1 = q115_ste(self.pol_pos_b1, qat)
        pol_phase_w1 = q115_ste(self.pol_phase_w1, qat)
        pol_w2 = q115_ste(self.pol_w2, qat)
        pol_b2 = q115_ste(self.pol_b2, qat)

        ph = F.conv2d(x, pol_w1.view(M_POL_H, M_C, 1, 1))
        p_pos = pol_pos_b1[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        p_ph = (phase.unsqueeze(1) * pol_phase_w1.unsqueeze(0)).unsqueeze(-1).unsqueeze(-1)
        ph = F.relu(ph + p_pos + p_ph)
        pol_logits = F.conv2d(ph, pol_w2.view(1, M_POL_H, 1, 1), pol_b2).view(-1, 64)

        g_all = x.mean(dim=(2, 3))
        g_edge = (x * self.edge_mask).sum(dim=(2, 3)) / 28.0
        g_max = x.amax(dim=(2, 3))
        vin = torch.cat([g_all, g_edge, g_max, glob], dim=1)

        val_w1 = q115_ste(self.val_w1, qat)
        val_b1 = q115_ste(self.val_b1, qat)
        val_w2 = q115_ste(self.val_w2, qat)
        val_b2 = q115_ste(self.val_b2, qat)

        vh = F.relu(F.linear(vin, val_w1, val_b1))
        vb = F.linear(vh, val_w2, val_b2)

        t = ((52.0 - empties) / 16.0).clamp(0.0, 3.0)
        idx = t.floor().to(torch.long).clamp(0, 2)
        frac = t - idx.to(torch.float32)
        is_top = t >= 3.0
        pbw = torch.zeros((x.shape[0], 4), device=x.device, dtype=torch.float32)
        pbw.scatter_(1, idx.unsqueeze(1), torch.where(is_top, torch.zeros_like(frac), 1.0 - frac).unsqueeze(1))
        pbw.scatter_add_(1, (idx + 1).unsqueeze(1), torch.where(is_top, torch.zeros_like(frac), frac).unsqueeze(1))
        pbw[:, 3] = torch.where(is_top, torch.ones_like(frac), pbw[:, 3])

        raw_val = (vb * pbw).sum(dim=1)
        val_disc = 64.0 * torch.tanh(raw_val)
        return val_disc, raw_val, pol_logits

    def export_q115_binary(self, out_path: str):
        tensors = [
            self.stem_w,
            self.stem_pos_b,
            self.stem_phase_w,
        ]
        for blk in self.blocks:
            tensors.extend([
                blk.rms_g, blk.dw_w, blk.ax_w, blk.dw_b,
                blk.pw1_w, blk.pw1_b, blk.pw2_w, blk.pw2_b,
            ])
        tensors.extend([
            self.final_rms_g,
            self.pol_w1, self.pol_pos_b1, self.pol_phase_w1, self.pol_w2, self.pol_b2,
            self.val_w1, self.val_b1, self.val_w2, self.val_b2,
        ])
        assert len(tensors) == M_SCALES

        q_chunks = []
        scale_bits = []
        for t in tensors:
            q, sb = quantize_tensor_q115(t)
            q_chunks.append(q)
            scale_bits.append(sb)

        header = np.zeros(64, dtype=np.int16)
        header[0] = np.uint16(MODEL_MAGIC & 0xFFFF).view(np.int16)
        header[1] = np.uint16(MODEL_MAGIC >> 16).view(np.int16)
        header[2] = MODEL_VERSION
        header[3] = MODEL_TOTAL_I16
        header[4] = M_C
        header[5] = M_BLOCKS
        header[6] = M_PW_H
        header[7] = M_POL_H
        header[8] = M_VAL_H
        header[9] = M_VAL_IN
        header[10] = M_SCALES
        for i, sb in enumerate(scale_bits):
            header[11 + i] = np.uint16(sb).view(np.int16)

        body = np.concatenate(q_chunks)
        raw = np.concatenate([header, body])
        assert raw.shape[0] == MODEL_RAW_I16
        pad = np.zeros(MODEL_TOTAL_I16 - MODEL_RAW_I16, dtype=np.int16)
        full = np.concatenate([raw, pad])
        assert full.nbytes == MODEL_TOTAL_BYTES
        assert full.nbytes <= 65331, f"Model exceeds 63.80 KB: {full.nbytes} bytes"

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        full.tofile(out_path)
        return full.nbytes


CORPUS_DTYPE = np.dtype([
    ("player_bb", "<u8"),
    ("opp_bb", "<u8"),
    ("best_move", "<i1"),
    ("value", "<i1"),
    ("empties", "<u1"),
    ("game_result", "<i1"),
    ("num_legal", "<u1"),
    ("flags", "<u1"),
    ("game_id", "<u2"),
])
assert CORPUS_DTYPE.itemsize == 24


def load_corpus(path: str):
    arr = np.fromfile(path, dtype=CORPUS_DTYPE)
    mask = (arr["best_move"] >= 0) & (arr["best_move"] < 64)
    arr = arr[mask]
    return {
        "P": torch.from_numpy(arr["player_bb"].view(np.int64).copy()),
        "O": torch.from_numpy(arr["opp_bb"].view(np.int64).copy()),
        "move": torch.from_numpy(arr["best_move"].astype(np.int64)),
        "value": torch.from_numpy(arr["value"].astype(np.float32)),
        "game_result": torch.from_numpy(arr["game_result"].astype(np.float32)),
        "empties": torch.from_numpy(arr["empties"].astype(np.float32)),
    }


@torch.no_grad()
def evaluate_model(model: OthelloSRAMNet, val_gpu: dict, batch_size: int = 2048):
    model.eval()
    N = val_gpu["N"]
    sq_err = 0.0
    abs_err = 0.0
    pol_top1 = 0
    pol_top3 = 0
    pol_loss_sum = 0.0
    win_correct = 0
    win_total = 0

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        planes = val_gpu["planes"][i:j].to(torch.float32)
        glob = val_gpu["glob"][i:j]
        empties = val_gpu["empties"][i:j]
        mv = val_gpu["move"][i:j]
        y_val = val_gpu["value"][i:j]

        pred_disc, _, pol_logits = model(planes, glob, empties, qat=True)

        diff = pred_disc - y_val
        sq_err += float(diff.pow(2).sum().item())
        abs_err += float(diff.abs().sum().item())

        legal_mask = planes[:, 3].reshape(-1, 64) > 0.5
        masked_logits = pol_logits.masked_fill(~legal_mask, -1e9)
        pol_loss_sum += float(F.cross_entropy(masked_logits, mv, reduction="sum").item())

        top1 = masked_logits.argmax(dim=1)
        pol_top1 += int((top1 == mv).sum().item())
        top3 = masked_logits.topk(3, dim=1).indices
        pol_top3 += int((top3 == mv.unsqueeze(1)).any(dim=1).sum().item())

        nz = y_val != 0
        win_correct += int(((pred_disc[nz] > 0) == (y_val[nz] > 0)).sum().item())
        win_total += int(nz.sum().item())

    return {
        "rmse": math.sqrt(sq_err / max(1, N)),
        "mae": abs_err / max(1, N),
        "pol_ce": pol_loss_sum / max(1, N),
        "pol_top1": 100.0 * pol_top1 / max(1, N),
        "pol_top3": 100.0 * pol_top3 / max(1, N),
        "win_acc": 100.0 * win_correct / max(1, win_total),
        "N": N,
    }


@torch.no_grad()
def verify_hip_parity(model: OthelloSRAMNet, bin_path: str, engine_bin: str, raw_val: dict, device: torch.device):
    model.eval()
    N = min(64, raw_val["P"].shape[0])
    P = unpack_u64_to_8x8(raw_val["P"][:N].to(device))
    O = unpack_u64_to_8x8(raw_val["O"][:N].to(device))
    planes, glob, empties = extract_features(P, O)
    pred_disc, _, pol_logits = model(planes, glob, empties, qat=True)

    p_np = raw_val["P"][:N].numpy().view(np.uint64)
    o_np = raw_val["O"][:N].numpy().view(np.uint64)
    v_np = pred_disc.cpu().numpy().astype(np.float32)
    pol_np = pol_logits.cpu().numpy().astype(np.float32)

    parity_file = str(Path(bin_path).with_suffix(".parity.bin"))
    with open(parity_file, "wb") as f:
        f.write(struct.pack("<i", N))
        for i in range(N):
            f.write(struct.pack("<QQf", int(p_np[i]), int(o_np[i]), float(v_np[i])))
            f.write(pol_np[i].tobytes())

    cmd = [engine_bin, "--model", bin_path, "--parity", parity_file]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr.strip())
        raise RuntimeError(f"HIP parity check failed (rc={res.returncode})")
    try:
        os.remove(parity_file)
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", type=str, required=True)
    ap.add_argument("--val-data", type=str, required=True)
    ap.add_argument("--out-bin", type=str, default="artifacts/othello_64kb_q115.bin")
    ap.add_argument("--engine-bin", type=str, default="bin/othello_gpu")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-minutes", type=float, default=17.5)
    ap.add_argument("--resume-pt", type=str, default="")
    ap.add_argument("--save-pt", type=str, default="artifacts/othello_64kb_q115.pt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device={device}, target={args.out_bin} ({MODEL_TOTAL_BYTES} B = {MODEL_TOTAL_BYTES/1024:.2f} KB)")

    raw_train_data = load_corpus(args.train_data)
    raw_val_data = load_corpus(args.val_data)
    tr_gpu = precompute_gpu_dataset(raw_train_data, device)
    va_gpu = precompute_gpu_dataset(raw_val_data, device)
    N_train = tr_gpu["N"]
    N_val = va_gpu["N"]
    print(f"[train] Precomputed GPU features: train={N_train:,}, val={N_val:,} in {time.time()-t_start:.1f}s")

    model = OthelloSRAMNet().to(device)
    if args.resume_pt and os.path.exists(args.resume_pt):
        model.load_state_dict(torch.load(args.resume_pt, map_location=device))
        print(f"[train] Resumed weights from {args.resume_pt}")

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = 0.997

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] Trainable parameters: {n_params:,} (Q1.15 binary = {MODEL_TOTAL_BYTES:,} B <= 65,331 B)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    steps_per_epoch = max(1, (N_train + args.batch_size - 1) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch

    def lr_lambda(step):
        warmup = min(400, total_steps // 15)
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
            print(f"[train] Hit max_minutes={args.max_minutes:.1f}m before epoch {epoch}, stopping cleanly.")
            break

        model.train()
        perm = torch.randperm(N_train, device=device)
        loss_val_acc = 0.0
        loss_pol_acc = 0.0
        n_batches = 0

        for start in range(0, N_train, args.batch_size):
            idx = perm[start:start + args.batch_size]
            planes = tr_gpu["planes"][idx].to(torch.float32)
            glob = tr_gpu["glob"][idx]
            empties = tr_gpu["empties"][idx]
            mv = tr_gpu["move"][idx]
            y_val = tr_gpu["value"][idx]
            y_res = tr_gpu["game_result"][idx]

            # Exact 8x D4 dihedral symmetry augmentation on GPU
            planes, mv = apply_d4_planes(planes, mv)

            pred_disc, raw_val, pol_logits = model(planes, glob, empties, qat=True)

            # Value: 90% Egaroucid d12/exact disc diff + 10% actual game outcome
            target_disc = 0.90 * y_val + 0.10 * y_res
            loss_disc = F.smooth_l1_loss(pred_disc, target_disc, beta=3.0)

            # Win-prob calibration BCE near 0
            win_target = torch.where(
                y_val > 0, torch.ones_like(y_val),
                torch.where(y_val < 0, torch.zeros_like(y_val), torch.full_like(y_val, 0.5))
            )
            loss_win = F.binary_cross_entropy_with_logits(raw_val * 8.0, win_target)

            # Masked policy cross-entropy over legal moves (NEVER use label_smoothing with -1e9 illegal masks!)
            legal_mask = planes[:, 3].reshape(-1, 64) > 0.5
            masked_logits = pol_logits.masked_fill(~legal_mask, -1e9)
            loss_pol = F.cross_entropy(masked_logits, mv)

            loss = loss_disc + 2.5 * loss_win + 2.0 * loss_pol

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            global_step += 1

            # Update EMA weights
            with torch.no_grad():
                d = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)

            loss_val_acc += float(loss_disc.item())
            loss_pol_acc += float(loss_pol.item())
            n_batches += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            eval_net = ema_model if epoch >= 10 else model
            val_m = evaluate_model(eval_net, va_gpu)
            comp = val_m["rmse"] + 2.2 * val_m["pol_ce"]
            marker = ""
            if comp < best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
                marker = " *BEST*"
            dt = time.time() - t_start
            print(
                f"Ep {epoch:02d}/{args.epochs} ({dt:5.1f}s) | "
                f"tr_disc={loss_val_acc/n_batches:.3f} tr_pol={loss_pol_acc/n_batches:.3f} | "
                f"val_RMSE={val_m['rmse']:.3f} MAE={val_m['mae']:.3f} win={val_m['win_acc']:.1f}% "
                f"pol_CE={val_m['pol_ce']:.3f} top1={val_m['pol_top1']:.1f}% top3={val_m['pol_top3']:.1f}%{marker}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    final_val = evaluate_model(model, va_gpu)
    nbytes = model.export_q115_binary(args.out_bin)
    Path(args.save_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.save_pt)

    total_sec = time.time() - t_start
    print(
        f"\n[DONE] Trained in {total_sec:.1f}s ({total_sec/60.0:.2f} min) | "
        f"Exported {args.out_bin} ({nbytes} bytes = {nbytes/1024:.2f} KB <= 63.80 KB)\n"
        f"[VAL]  RMSE={final_val['rmse']:.3f} discs | MAE={final_val['mae']:.3f} | "
        f"WinAcc={final_val['win_acc']:.2f}% | Policy Top-1={final_val['pol_top1']:.2f}% | Top-3={final_val['pol_top3']:.2f}%"
    )

    if os.path.exists(args.engine_bin):
        verify_hip_parity(model, args.out_bin, args.engine_bin, raw_val_data, device)


if __name__ == "__main__":
    main()
