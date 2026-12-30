#!/usr/bin/env python3
"""
Aoi-64 V29 ("O29B") Full 76-Epoch Trainer, Balanced 3-Way Shared-Basin Corridor Souper,
& Exact De-Interleaved Offset-8 INT4 / Per-Row INT8 Binary Exporter (59,280 B = 57.891 KiB <= 63.800 KiB).

Architecture `O29B` (`arch=18`, magic `"O29B"` = `0x4239324F`, version `29`):
  - C=48 (CK=3, 239-244 VGPRs, 0 spills/scratch on gfx1201), PW_H=96, N_TICKS=6, N_SE=6,
    1-phase 5-Fam LUT, Val-Head Phase FiLM (N_VP=1), 6-Phase PolW2, VAL_H=32, POL_H=32 -> 83,264 params!
  - PW1/PW2: Per-Row Symmetric INT4 (`[-7..+7]`) with LSQ learnable per-row clip ratio folded 100%
    into the single per-row FP16 scale, packed in De-Interleaved Offset-8 format (#520):
      u = q + 8 in [1..15], byte[k] = u[k] | (u[k+4] << 4) for k=0..3 per 8-weight chunk (4B ds_load_b32!).
  - All other tensors (Pat/Stem/DW/Axial/SE/Pol/Val/f0): Per-Row FP16-Scaled INT8 (exact O28C format).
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
import torch.nn.functional as F

sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/bench")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v2")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v3")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v4")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v5")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v6")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v9")

from train_v2 import load_corpus
from train_v3 import build_extra_global_masks
from train_h13 import apply_d4, invert_d4_pol
from train_h21_softq import load_softq_corpus
from train_v25_swar_export import prep_gpu_v25, MP2SOptimizer
from screen_v28_int8_double import evaluate_v28
from train_v28_int8_export import quantize_per_row_int8, load_train_corpus, load_val_tensors, fit_ols_v28_full
from screen_v29_int4 import V29_CONFIGS, V38_SQ_CORPORA, Aoi64V29Mixed, q4_per_row_lsq_ste_soft
from screen_v30_int6 import (
    V30_CONFIGS,
    Aoi64V30Mixed,
    eval_val800,
    NF4_LUT_F32,
    q4_nf4_per_row_ste_soft,
    q4_lsq_nf4_per_row_ste_soft,
)
from harvest_v29_deep_d18 import V28_CLOSE_DT

INIT_BLACK_BB = np.uint64((1 << 28) | (1 << 35))
INIT_WHITE_BB = np.uint64((1 << 27) | (1 << 36))


def _apply_othello_move_py(P: int, O: int, sq: int):
    """Exact bitboard move application for generating proven exact-draw emp=58..60 opening anchors."""
    occ = P | O
    if (occ >> sq) & 1:
        return None
    r0, c0 = sq >> 3, sq & 7
    flips = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r, c = r0 + dr, c0 + dc
            line = 0
            while 0 <= r < 8 and 0 <= c < 8:
                bit = 1 << (r * 8 + c)
                if O & bit:
                    line |= bit
                elif P & bit:
                    flips |= line
                    break
                else:
                    break
                r += dr; c += dc
    if flips == 0:
        return None
    return (O ^ flips, P | (1 << sq) | flips)


def build_exact_draw_open_anchor(device: torch.device, masks) -> dict:
    """Build exact-draw emp=58..60 opening boards (ply 0, 1, 2: all mathematically proven 0.0-disc draws!)."""
    seen = set()
    Ps, Os, emps = [], [], []

    def add_pos(p: int, o: int, emp: int):
        if (p, o) not in seen:
            seen.add((p, o))
            Ps.append(np.uint64(p)); Os.append(np.uint64(o)); emps.append(float(emp))

    p0, o0 = int(INIT_BLACK_BB), int(INIT_WHITE_BB)
    add_pos(p0, o0, 60)
    add_pos(o0, p0, 60)
    # 1-ply (emp=59) and 2-ply (emp=58, Perpendicular / Diagonal / Parallel — all exact 0.0 draws)
    ply1 = []
    for sq in range(64):
        res = _apply_othello_move_py(p0, o0, sq)
        if res is not None:
            add_pos(res[0], res[1], 59)
            ply1.append(res)
    for p1, o1 in ply1:
        for sq in range(64):
            res = _apply_othello_move_py(p1, o1, sq)
            if res is not None:
                add_pos(res[0], res[1], 58)
    P_arr = np.array(Ps, dtype=np.uint64)
    O_arr = np.array(Os, dtype=np.uint64)
    raw = {
        "P": torch.from_numpy(P_arr.view(np.int64).copy()),
        "O": torch.from_numpy(O_arr.view(np.int64).copy()),
        "move": torch.zeros(len(Ps), dtype=torch.long),
        "value": torch.zeros(len(Ps), dtype=torch.float32),
        "empties": torch.tensor(emps, dtype=torch.float32),
    }
    d = prep_gpu_v25(raw, P_arr, O_arr, device, masks)
    d["N"] = len(Ps)
    return d


@torch.no_grad()
def eval_init_cv_v29(model, open_anc: dict, qat: bool = True) -> tuple[float, float]:
    model.eval()
    pv, _, _, _ = model(open_anc["swar16"][:2].float(), open_anc["glob"][:2], open_anc["empties"][:2], open_anc["eg7"][:2], qat=qat)
    return float(pv[0].item()), float(pv[1].item())

REPO = "/home/matt/Work/othello-sram-gpu"
MAGIC_O29B = 0x4239324F  # "O29B" (B0..B5 INT4 PW, 59,280 B)
MAGIC_O29C = 0x4339324F  # "O29C" (B0..B4 INT4 PW + B5 INT8 PW, 63,888 B)
MAGIC_O29N = 0x4E39324F  # "O29N" (B0..B4 QLoRA NF4 PW + B5 INT8 PW, 63,888 B)
VER_AOI64_V29 = 29
O29B_EXPECTED_BYTES = 59280
O29C_EXPECTED_BYTES = 63888
O29B_EXPECTED_SCALES = 1793


def quantize_per_row_nf4_sequential(w: torch.Tensor, nf4_scale: torch.Tensor | None = None, n_opt_steps: int = 4):
    """Quantize 2D [R, K] (K % 2 == 0) tensor to QLoRA NF4 sequential nibble-pair bytes + FP16 scales
    matching `q4_nf4_per_row_ste_soft` / `q4_lsq_nf4_per_row_ste_soft` & `#567` GPU M3 `lut256[256]` Pair-LUT 100% bit-for-bit!
      byte[k] = u[2k] | (u[2k+1] << 4), u in [0..15] indexing FP16(NF4_LUT_F32)."""
    wf = w.detach().float().cpu()
    assert wf.ndim == 2 and (wf.shape[1] % 2 == 0), f"NF4 matrix must be [R, K] with K%2==0, got {tuple(wf.shape)}"
    R, K = wf.shape
    lut_f16 = torch.tensor(NF4_LUT_F32, dtype=torch.float16).float()
    mids_f16 = 0.5 * (lut_f16[:-1] + lut_f16[1:])
    if nf4_scale is not None:
        s = nf4_scale.detach().float().cpu().abs().clamp_min(1e-6).unsqueeze(1)
    else:
        s = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-7)
        for _ in range(n_opt_steps):
            wn = wf / s.clamp_min(1e-7)
            idx = (wn.unsqueeze(-1) > mids_f16).sum(dim=-1)
            q = lut_f16[idx]
            num = (wf * q).sum(dim=1, keepdim=True)
            den = (q * q).sum(dim=1, keepdim=True).clamp_min(1e-12)
            s = (num / den).clamp_min(1e-7)
    sc_f16 = s.to(torch.float16)
    sc = sc_f16.float().clamp_min(1e-6)
    idx = ((wf / sc).unsqueeze(-1) > mids_f16).sum(dim=-1).to(torch.uint8).contiguous().numpy()  # [R, K] in [0..15]
    idx2 = idx.reshape(R, K // 2, 2)
    packed = (idx2[:, :, 0] | (idx2[:, :, 1] << 4)).astype(np.uint8).reshape(-1)
    sc_u16 = sc_f16.reshape(-1).contiguous().numpy().view(np.uint16)
    return packed, sc_u16


def quantize_per_row_int4_deinterleaved(w: torch.Tensor, clip_logit: torch.Tensor):
    """Quantize 2D [R, K] (K % 8 == 0) tensor to De-Interleaved Offset-8 INT4 bytes + FP16 scales
    matching `q4_per_row_lsq_ste_soft` & `#520` `ld_w_i4_as_f16x8` 100% bit-for-bit!"""
    wf = w.detach().float().cpu()
    cl = clip_logit.detach().float().cpu()
    assert wf.ndim == 2 and (wf.shape[1] % 8 == 0), f"INT4 matrix must be [R, K] with K%8==0, got {tuple(wf.shape)}"
    R, K = wf.shape
    amax = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    clip_frac = 0.50 + 0.55 * torch.sigmoid(cl).unsqueeze(1)
    sc_cont = (amax * clip_frac / 7.0).clamp_min(1e-6)
    sc_f16 = sc_cont.to(torch.float16)
    sc = sc_f16.float().clamp_min(1e-6)
    q = torch.clamp(torch.round(wf / sc), -7.0, 7.0).to(torch.int32)  # [-7..+7]
    u = (q + 8).to(torch.uint8).contiguous().numpy()                  # [1..15]
    # Pack each 8-weight chunk [w0..w7] into 4 bytes: byte[k] = u[k] | (u[k+4] << 4) for k=0..3
    u8 = u.reshape(R, K // 8, 8)
    packed = (u8[:, :, 0:4] | (u8[:, :, 4:8] << 4)).astype(np.uint8).reshape(-1)
    sc_u16 = sc_f16.reshape(-1).contiguous().numpy().view(np.uint16)
    return packed, sc_u16


def get_o29b_entries(model):
    """Exact ordered tensor + quant + alignment table matching model_spec_v29.hpp 1:1.
    Supports both O29B (all 6 blocks INT4 PW -> 59,280 B) and O29C (B0..B4 INT4 PW, B5 INT8 PW -> 63,888 B).
    Each item: (name, tensor, clip_logit_or_None, align8_before, align8_after)."""
    entries = [
        ("PAT_C24",    model.pat_c24,    None, False, False),
        ("PAT_EDGE",   model.pat_edge,   None, False, False),
        ("PAT_ROW2",   model.pat_row2,   None, False, False),
        ("PAT_D8",     model.pat_d8,     None, False, False),
        ("PAT_D7",     model.pat_d7,     None, False, False),
        ("STEM_W",     model.stem_w,     None, True,  False),
        ("STEM_PAT_G", model.stem_pat_g, None, False, False),
        ("STEM_POS_B", model.stem_pos_b, None, False, False),
        ("STEM_PH_W",  model.stem_ph_w,  None, False, False),
        ("STEM_Q_G",   model.stem_q_g,   None, False, False),
        ("GLOB_W",     model.glob_w,     None, True,  False),
        ("TICK_RMS_G", model.tick_rms_g, None, False, False),
        ("TICK_G",     model.tick_g,     None, False, False),
        ("TICK_B",     model.tick_b,     None, False, False),
        ("MID_POS_B",  model.mid_pos_b,  None, False, False),
    ]
    for b_idx, blk in enumerate(model.blocks):
        use_lsq_nf4 = bool(getattr(blk, "lsq_nf4", False))
        use_nf4 = bool(getattr(blk, "nf4", False)) and not use_lsq_nf4
        use_q4 = (getattr(blk, "pw_bits", 4) == 4) and not (use_nf4 or use_lsq_nf4)
        pw1_q = ("NF4_LSQ", blk.pw1_nf4_scale) if use_lsq_nf4 else ("NF4" if use_nf4 else (blk.pw1_clip_logit if use_q4 else None))
        pw2_q = ("NF4_LSQ", blk.pw2_nf4_scale) if use_lsq_nf4 else ("NF4" if use_nf4 else (blk.pw2_clip_logit if use_q4 else None))
        entries.extend([
            (f"B{b_idx}_DW_W",   blk.dw_w,   None,  True,  False),
            (f"B{b_idx}_AX_W",   blk.ax_w,   None,  False, False),
            (f"B{b_idx}_DW_B",   blk.dw_b,   None,  False, False),
            (f"B{b_idx}_PH_W",   blk.ph_w,   None,  False, False),
            (f"B{b_idx}_FILM_G", blk.film_g, None,  False, False),
            (f"B{b_idx}_PW1_W",  blk.pw1_w,  pw1_q, True,  False),  # Q4/NF4: 2,304 B | Q8 (B5 O29C/N): 4,608 B
            (f"B{b_idx}_PW1_B",  blk.pw1_b,  None,  False, False),
            (f"B{b_idx}_PW2_W",  blk.pw2_w,  pw2_q, True,  False),  # Q4/NF4: 2,304 B | Q8 (B5 O29C/N): 4,608 B (NO transpose!)
            (f"B{b_idx}_PW2_B",  blk.pw2_b,  None,  False, True),   # BLK_BYTES align8
        ])
    for s in range(model.N_SE):
        entries.extend([
            (f"SE{s}_W1", model.se_w1[s], None, False, False),
            (f"SE{s}_W2", model.se_w2[s], None, False, False),
        ])
    entries.extend([
        ("FINAL_RMS",  model.final_rms_g, None, False, False),
        ("POL_W1",     model.pol_w1,      None, True,  False),
        ("POL_POS_B1", model.pol_pos_b1,  None, False, False),
        ("POL_PH_W1",  model.pol_ph_w1,   None, False, False),
        ("POL_FILM_G1",model.pol_film_g1, None, False, False),
        ("POL_XM_W1",  model.pol_xm_w1,   None, False, False),
        ("POL_CTX_W2", model.pol_ctx_w2,  None, True,  False),
        ("POL_W2",     model.pol_w2,      None, False, False),
        ("POL_B2",     model.pol_b2,      None, False, False),
        ("VAL_SKIP",   model.val_skip,    None, False, False),
        ("VAL_W1",     model.val_w1,      None, False, False),
        ("VAL_B1",     model.val_b1,      None, False, False),
        ("VAL_FILM_G", model.val_film_g,  None, False, False),
        ("VAL_PH_B",   model.val_ph_b,    None, False, False),
        ("VAL_W2",     model.val_w2,      None, False, False),
        ("VAL_B2",     model.val_b2,      None, False, False),
        ("WIN_W2",     model.win_w2,      None, False, False),
        ("WIN_B2",     model.win_b2,      None, False, False),
        ("F0_LO",      model.f0_lo,       None, False, False),
        ("F0_HI",      model.f0_hi,       None, False, False),
    ])
    return entries


def export_v29b_q4_bin(model, out_path: str, print_layout: bool = False) -> int:
    """Export O29B (59,280 B), O29C (63,888 B, LastBlk-Q8), or O29N (63,888 B, B0..4 NF4 + B5 INT8) binary."""
    def align8(x: int) -> int:
        return ((x + 7) // 8) * 8

    def align16(x: int) -> int:
        return ((x + 15) // 16) * 16

    is_o29n = bool(getattr(model, "nf4", False))
    is_o29c = (getattr(model.blocks[-1], "pw_bits", 4) == 8) and not is_o29n
    magic = MAGIC_O29N if is_o29n else (MAGIC_O29C if is_o29c else MAGIC_O29B)
    tag_name = "O29N" if is_o29n else ("O29C" if is_o29c else "O29B")
    exp_bytes = O29C_EXPECTED_BYTES if (is_o29c or is_o29n) else O29B_EXPECTED_BYTES

    entries = get_o29b_entries(model)
    q_list = []
    sc_chunks = []
    sc_idx_map = []
    sc_cur = 0
    for nm, t, cl, a_pre, a_post in entries:
        if isinstance(cl, tuple) and cl[0] == "NF4_LSQ":
            q_bytes_arr, sc_u16 = quantize_per_row_nf4_sequential(t, nf4_scale=cl[1])
            q_tag = "N4"
        elif isinstance(cl, str) and cl == "NF4":
            q_bytes_arr, sc_u16 = quantize_per_row_nf4_sequential(t)
            q_tag = "N4"
        elif cl is not None:
            q_bytes_arr, sc_u16 = quantize_per_row_int4_deinterleaved(t, cl)
            q_tag = "Q4"
        else:
            q_bytes_arr, sc_u16 = quantize_per_row_int8(t)
            q_tag = "Q8"
        q_list.append((nm, q_tag, q_bytes_arr, a_pre, a_post))
        sc_chunks.append(sc_u16)
        sc_idx_map.append((nm, sc_cur, int(sc_u16.size)))
        sc_cur += int(sc_u16.size)

    sc_all = np.concatenate(sc_chunks, axis=0)
    n_scales = int(sc_all.size)
    assert n_scales == O29B_EXPECTED_SCALES, f"{tag_name} scale count mismatch: {n_scales} != {O29B_EXPECTED_SCALES}"

    scales_off = 64
    weights_off = align16(scales_off + n_scales * 2)  # 3664

    cur = weights_off
    placements = []
    for (nm, q_tag, q_arr, a_pre, a_post), (_, sc_off, sc_n) in zip(q_list, sc_idx_map):
        if a_pre:
            cur = align8(cur)
        qb = q_arr.tobytes()
        placements.append((nm, q_tag, cur, len(qb), sc_off, sc_n, qb))
        cur += len(qb)
        if a_post:
            cur = align8(cur)

    raw_bytes = cur
    tot_bytes = align16(raw_bytes)
    assert tot_bytes == exp_bytes, f"{tag_name} size mismatch: {tot_bytes} != {exp_bytes}"
    assert tot_bytes <= 65331 and (tot_bytes % 16 == 0)

    if print_layout:
        print(f"=== {tag_name} EXACT BINARY LAYOUT (TOTAL={tot_bytes} B, RAW={raw_bytes} B, N_SCALES={n_scales}, OFF_SCALES={scales_off}, OFF_WEIGHTS={weights_off}) ===")
        print(f"  Header (64 B, '<I8H4I28s'): magic=0x{magic:08X}('{tag_name}'), ver=29, c=48, pw=96, ticks=6, pat_ph=1, val_h=32, pol_h=32, n_se=6, total_bytes={tot_bytes}, n_scales=1793, off_scales=64, off_weights=3664")
        for nm, q_tag, off, nb, sc_off, sc_n, _ in placements:
            skip_blk = nm.startswith(("B1_", "B2_", "B3_", "B4_")) or (not (is_o29c or is_o29n) and nm.startswith("B5_"))
            skip_se  = nm.startswith(("SE1_", "SE2_", "SE3_", "SE4_", "SE5_"))
            if not (skip_blk or skip_se):
                print(f"  {nm:12s} [{q_tag}] | off={off:5d} (mod8={off%8}) bytes={nb:4d} | sc={sc_off:4d} (n={sc_n:3d})")
        b0_off = [p[2] for p in placements if p[0] == "B0_DW_W"][0]
        b1_off = [p[2] for p in placements if p[0] == "B1_DW_W"][0]
        b5_off = [p[2] for p in placements if p[0] == "B5_DW_W"][0]
        b0_sc  = [p[4] for p in placements if p[0] == "B0_DW_W"][0]
        b1_sc  = [p[4] for p in placements if p[0] == "B1_DW_W"][0]
        se0_off = [p[2] for p in placements if p[0] == "SE0_W1"][0]
        se1_off = [p[2] for p in placements if p[0] == "SE1_W1"][0]
        print(f"  BLK0..4_STRIDE={b1_off - b0_off} B (BLK_N_SC={b1_sc - b0_sc}) | B5_OFF={b5_off} BLK5_BYTES={se0_off - b5_off} B | SE_STRIDE={se1_off - se0_off} B | OFF_SE_BASE={se0_off}")

    if out_path:
        buf = bytearray(tot_bytes)
        struct.pack_into(
            "<I8H4I28s", buf, 0,
            magic, VER_AOI64_V29, model.C, model.PW_H, model.N_TICKS,
            model.N_PAT_PH, model.VAL_H, model.POL_H, model.N_SE,
            tot_bytes, n_scales, scales_off, weights_off, b"\x00" * 28,
        )
        sc_bytes = sc_all.tobytes()
        buf[scales_off:scales_off + len(sc_bytes)] = sc_bytes
        for _, _, off, _, _, _, qb in placements:
            buf[off:off + len(qb)] = qb
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp = out_path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(buf)
        os.replace(tmp, out_path)
    return tot_bytes


def cpu_self_test_export(last_blk_q8: bool = False, nf4_q4: bool = False, lsq_nf4: bool = False):
    """Zero-GPU bit-exact round-trip check of INT4/NF4/LSQ-NF4/INT8 packing + D4 equivariance + full layout dump."""
    if lsq_nf4:
        nf4_q4 = True
    if nf4_q4:
        last_blk_q8 = True
    tag = "O29N-LSQ" if lsq_nf4 else ("O29N" if nf4_q4 else ("O29C" if last_blk_q8 else "O29B"))
    pw_bits_list = [4, 4, 4, 4, 4, 8] if last_blk_q8 else [4, 4, 4, 4, 4, 4]
    torch.manual_seed(2941 if lsq_nf4 else (2940 if nf4_q4 else (2930 if last_blk_q8 else 2929)))
    m = Aoi64V30Mixed(48, 96, pw_bits_list, n_se=6, nf4=nf4_q4, lsq_nf4=lsq_nf4, aux_qw=nf4_q4, aux_b3=nf4_q4).eval()
    with torch.no_grad():
        for _, p in m.named_parameters():
            if p.abs().max() < 1e-6:
                p.normal_(0.0, 0.05)
    if lsq_nf4:
        m.init_lsq_nf4_scales()
    tmp_bin = f"/tmp/test_{tag.lower().replace('-', '_')}_layout.bin"
    tot = export_v29b_q4_bin(m, tmp_bin, print_layout=True)

    # Bit-exact unpack verification of PW1_W & PW2_W (NF4/LSQ-NF4/INT4 on B0..B4, INT8 on B5 if O29C/O29N)!
    qt1 = torch.tensor(1.0)
    max_err_q4 = 0.0
    max_err_q8 = 0.0
    from screen_v28_int8_double import q8_per_row_ste_soft
    lut_f16_np = np.array(NF4_LUT_F32, dtype=np.float16).astype(np.float32)
    for b_idx, blk in enumerate(m.blocks):
        if blk.lsq_nf4:
            for w, sc_p in ((blk.pw1_w, blk.pw1_nf4_scale), (blk.pw2_w, blk.pw2_nf4_scale)):
                ref = q4_lsq_nf4_per_row_ste_soft(w, sc_p, m.nf4_lut_f16, m.nf4_mids_f16, qt1).detach().float().cpu().numpy()
                packed, sc_u16 = quantize_per_row_nf4_sequential(w, nf4_scale=sc_p)
                R, K = w.shape
                pk = packed.reshape(R, K // 2)
                u_lo = (pk & 0x0F).astype(np.int32)
                u_hi = ((pk >> 4) & 0x0F).astype(np.int32)
                u_seq = np.stack([u_lo, u_hi], axis=2).reshape(R, K)
                q_rec = lut_f16_np[u_seq]
                sc_f32 = sc_u16.view(np.float16).astype(np.float32)[:, None]
                rec = q_rec * sc_f32
                max_err_q4 = max(max_err_q4, float(np.max(np.abs(ref - rec))))
        elif blk.nf4:
            for w in (blk.pw1_w, blk.pw2_w):
                ref = q4_nf4_per_row_ste_soft(w, m.nf4_lut_f16, m.nf4_mids_f16, qt1).detach().float().cpu().numpy()
                packed, sc_u16 = quantize_per_row_nf4_sequential(w)
                R, K = w.shape
                pk = packed.reshape(R, K // 2)
                u_lo = (pk & 0x0F).astype(np.int32)
                u_hi = ((pk >> 4) & 0x0F).astype(np.int32)
                u_seq = np.stack([u_lo, u_hi], axis=2).reshape(R, K)
                q_rec = lut_f16_np[u_seq]
                sc_f32 = sc_u16.view(np.float16).astype(np.float32)[:, None]
                rec = q_rec * sc_f32
                max_err_q4 = max(max_err_q4, float(np.max(np.abs(ref - rec))))
        elif blk.pw_bits == 4:
            for w, cl in ((blk.pw1_w, blk.pw1_clip_logit), (blk.pw2_w, blk.pw2_clip_logit)):
                ref = q4_per_row_lsq_ste_soft(w, cl, qt1).detach().float().cpu().numpy()
                packed, sc_u16 = quantize_per_row_int4_deinterleaved(w, cl)
                R, K = w.shape
                pk = packed.reshape(R, K // 8, 4)
                u_lo = (pk & 0x0F).astype(np.int32) - 8
                u_hi = ((pk >> 4) & 0x0F).astype(np.int32) - 8
                q_rec = np.concatenate([u_lo, u_hi], axis=2).reshape(R, K).astype(np.float32)
                sc_f32 = sc_u16.view(np.float16).astype(np.float32)[:, None]
                rec = q_rec * sc_f32
                max_err_q4 = max(max_err_q4, float(np.max(np.abs(ref - rec))))
        else:
            for w in (blk.pw1_w, blk.pw2_w):
                ref = q8_per_row_ste_soft(w, qt1).detach().float().cpu().numpy()
                q_arr, sc_u16 = quantize_per_row_int8(w)
                sc_f32 = sc_u16.view(np.float16).astype(np.float32)[:, None]
                rec = q_arr.reshape(w.shape).astype(np.float32) * sc_f32
                max_err_q8 = max(max_err_q8, float(np.max(np.abs(ref - rec))))
    assert max_err_q4 == 0.0 and max_err_q8 == 0.0, f"Round-trip mismatch q4={max_err_q4} q8={max_err_q8}"
    # Verify D4 equivariance on 8 real val_d18 boards!
    raw = load_corpus(f"{REPO}/data/val_d18.bin")
    sub = {k: v[:8] for k, v in raw.items()}
    masks = build_extra_global_masks(torch.device("cpu"))
    d = prep_gpu_v25(sub, sub["P"], sub["O"], torch.device("cpu"), masks)
    sw0 = d["swar16"].float(); gl0 = d["glob"]; em0 = d["empties"]; eg0 = d["eg7"]
    with torch.no_grad():
        v0, w0, p0, _ = m(sw0, gl0, em0, eg0, qat=True)
        dv = dw = dp = 0.0
        for sy in range(1, 8):
            vs, ws, ps, _ = m(apply_d4(sw0, sy), gl0, em0, eg0, qat=True)
            ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
            dv = max(dv, float((v0 - vs).abs().max()))
            dw = max(dw, float((w0 - ws).abs().max()))
            dp = max(dp, float((p0 - ps_inv).abs().max()))
        assert dv < 2e-5 and dw < 2e-5 and dp < 2e-5, f"D4 FAIL dv={dv} dw={dw} dp={dp}"
    os.remove(tmp_bin)
    print(f"[{tag} CPU EXPORT SELF-TEST PASS] bytes={tot:,d} B ({tot/1024:.3f} KiB, headroom={65331-tot:+d} B) | Q4/NF4 max_err={max_err_q4:.1e} Q8 max_err={max_err_q8:.1e} | D4 dv={dv:.2e} dw={dw:.2e} dp={dp:.2e}", flush=True)


def load_val800_optional(path: str, device: torch.device, masks):
    if not path or not os.path.isfile(path):
        return None
    arr8 = np.fromfile(path, dtype=V28_CLOSE_DT)
    v800 = prep_gpu_v25({
        "P": torch.from_numpy(arr8["P"].view(np.int64).copy()),
        "O": torch.from_numpy(arr8["O"].view(np.int64).copy()),
        "move": torch.from_numpy(arr8["move"].astype(np.int64)),
        "value": torch.from_numpy(arr8["val"].astype(np.float32)),
        "empties": torch.from_numpy(arr8["empties"].astype(np.int64)),
    }, arr8["P"].copy(), arr8["O"].copy(), device, masks)
    v800["N"] = len(arr8)
    return v800


def build_o29_model(last_blk_q8: bool, nf4_q4: bool = False, lsq_nf4: bool = False, aux_qw: bool = False, aux_b3: bool = False):
    if lsq_nf4:
        nf4_q4 = True
    if nf4_q4:
        last_blk_q8 = True
    pw_bits = [4, 4, 4, 4, 4, 8] if last_blk_q8 else [4, 4, 4, 4, 4, 4]
    return Aoi64V30Mixed(48, 96, pw_bits, n_se=6, nf4=nf4_q4, lsq_nf4=lsq_nf4, aux_qw=aux_qw, aux_b3=aux_b3)


def run_soup_mode(args, device: torch.device, masks):
    pts = [p.strip() for p in args.soup_ckpts.split(",") if p.strip()]
    assert len(pts) >= 2
    sds = []
    for p in pts:
        ck = torch.load(p, map_location=device, weights_only=False)
        sds.append(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)

    va18, va500 = load_val_tensors(device, masks)
    v800 = load_val800_optional(args.val_800, device, masks)
    tag = "O29C" if args.last_blk_q8 else "O29B"
    model = build_o29_model(args.last_blk_q8).to(device)
    print(f"=== [{tag} Shared-Basin Corridor Soup | N={len(sds)} | max_branch_w={args.max_branch_w:.2f}] ===", flush=True)
    for i, (p, sd) in enumerate(zip(pts, sds)):
        model.load_state_dict(sd)
        ev = evaluate_v28(model, va18, va500, qat=True)
        print(
            f"  [Parent {i}] {os.path.basename(p)} | MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} MAE23={ev['mae23']:.3f} "
            f"Cl27={ev['cl27_mae']:.3f}({ev['cl27_sgn']:.1f}%) Win23={ev['win23']:.2f}% BCE23={ev['bce23']:.4f} "
            f"T1={ev['t1']:.2f}% T1_23={ev['t1_23']:.2f}% Opt={ev['opt']:.1f}% T1R={ev['t1r']:.3f} KL1.3={ev['kl13']:.3f} | c={ev['comp']:.4f}",
            flush=True,
        )

    # Step 0.05 simplex grid for 3 parents so max_branch_w <= 0.45 has rich interior candidates!
    grid = []
    if len(sds) == 3:
        for i in range(21):
            for j in range(21 - i):
                k = 20 - i - j
                ws = (i / 20.0, j / 20.0, k / 20.0)
                if max(ws) <= args.max_branch_w + 1e-9:
                    grid.append(ws)
    elif len(sds) == 2:
        for i in range(11):
            ws = (i / 10.0, (10 - i) / 10.0)
            if max(ws) <= args.max_branch_w + 1e-9:
                grid.append(ws)
    if not grid:
        grid.append(tuple(1.0 / len(sds) for _ in sds))

    best_c = 1e9; best_w = None; best_sd = None
    ref_sd = sds[0]
    for ws in grid:
        cand_sd = {}
        for k, v0 in ref_sd.items():
            if v0.is_floating_point():
                acc = torch.zeros_like(v0, dtype=torch.float32)
                for w, sd in zip(ws, sds):
                    if w > 0.0:
                        acc.add_(sd[k].float(), alpha=w)
                cand_sd[k] = acc.to(v0.dtype)
            else:
                cand_sd[k] = v0.clone()
        model.load_state_dict(cand_sd)
        ev = evaluate_v28(model, va18, va500, qat=True)
        if ev["comp"] < best_c:
            best_c = ev["comp"]; best_w = ws; best_sd = cand_sd
            print(
                f"  [Soup BEST w=({','.join(f'{x:.2f}' for x in ws)})] MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} "
                f"MAE23={ev['mae23']:.3f} Cl27={ev['cl27_mae']:.3f}({ev['cl27_sgn']:.1f}%) Win23={ev['win23']:.2f}% "
                f"BCE23={ev['bce23']:.4f} T1={ev['t1']:.2f}% T1_23={ev['t1_23']:.2f}% Opt={ev['opt']:.1f}% T1R={ev['t1r']:.3f} KL1.3={ev['kl13']:.3f} | c={ev['comp']:.4f}",
                flush=True,
            )

    model.load_state_dict(best_sd)
    ev_q = evaluate_v28(model, va18, va500, qat=True)
    ev_f = evaluate_v28(model, va18, va500, qat=False)

    with torch.no_grad():
        sw0 = va18["swar16"][:16].float(); gl0 = va18["glob"][:16]; em0 = va18["empties"][:16]; eg0 = va18["eg7"][:16]
        v0, w0, p0, _ = model(sw0, gl0, em0, eg0, qat=True)
        dv = dw = dp = 0.0
        for sy in range(1, 8):
            vs, ws_o, ps, _ = model(apply_d4(sw0, sy), gl0, em0, eg0, qat=True)
            ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
            dv = max(dv, float((v0 - vs).abs().max()))
            dw = max(dw, float((w0 - ws_o).abs().max()))
            dp = max(dp, float((p0 - ps_inv).abs().max()))
        assert dv < 1e-3 and dw < 1e-3 and dp < 1e-3, f"D4 FAIL dv={dv} dw={dw} dp={dp}"

    sz = export_v29b_q4_bin(model, args.out_bin) if args.out_bin else 0
    tr = load_train_corpus(args.corpus, device, masks)
    w26, r26_all, r26_18, r26_22, n26 = fit_ols_v28_full(model, tr, va18, device, max_emp=26)
    w30, r30_all, r30_18, r30_22, n30 = fit_ols_v28_full(model, tr, va18, device, max_emp=30)
    if args.out_pt:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_pt)), exist_ok=True)
        torch.save({"model": best_sd, "weights": best_w, "ev_q": ev_q, "ols26": w26, "ols30": w30}, args.out_pt)

    print(
        f"\n=== [O29B SOUP COMPLETE ({sz:,} B = {sz/1024:.3f} KiB, w={best_w}, D4 dv={dv:.1e} dp={dp:.1e})] ===\n"
        f"  Exported: {args.out_bin}\n"
        f"  MID={ev_q['mid_r']:.3f} LA={ev_q['la_r']:.3f} MAE23={ev_q['mae23']:.3f} Cl27={ev_q['cl27_mae']:.3f}({ev_q['cl27_sgn']:.1f}%) "
        f"19-22={ev_q['mae_s22']:.3f}({ev_q['sv_s22']:.1f}%)\n"
        f"  Win23={ev_q['win23']:.2f}% BCE23={ev_q['bce23']:.4f} CE23={ev_q['ce23']:.3f} T1={ev_q['t1']:.2f}% T1_23={ev_q['t1_23']:.2f}% | "
        f"SQ: T1R={ev_q['t1r']:.3f} Exp={ev_q['exp']:.3f} Opt={ev_q['opt']:.1f}% KL1.3={ev_q['kl13']:.3f} | "
        f"FP32->Q4 dMAE23={ev_q['mae23']-ev_f['mae23']:+.4f}d | c={ev_q['comp']:.4f}\n"
        f"  2-Bucket 5-Fam OLS (10..26, n={n26:,}): ALL={r26_all:.4f} (18..21:{r26_18:.3f}, 22..26:{r26_22:.3f})\n"
        f"  2-Bucket 5-Fam OLS (10..30, n={n30:,}): ALL={r30_all:.4f} (18..21:{r30_18:.3f}, 22..26:{r30_22:.3f})",
        flush=True,
    )
    print("[OLS5_LO] " + ",".join(f"{x:.5f}" for x in w26[:12]), flush=True)
    print("[OLS5_HI] " + ",".join(f"{x:.5f}" for x in w26[12:]), flush=True)
    print("[OLS5_30_LO] " + ",".join(f"{x:.5f}" for x in w30[:12]), flush=True)
    print("[OLS5_30_HI] " + ",".join(f"{x:.5f}" for x in w30[12:]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-self-test", action="store_true", help="Zero-GPU layout dump & bit-exact INT4/NF4/INT8 round-trip test")
    ap.add_argument("--last-blk-q8", action="store_true", help="O29C mode: B0..B4 INT4 PW + B5 INT8 PW (63,888 B, magic='O29C')")
    ap.add_argument("--nf4-q4", action="store_true", help="O29N mode: B0..B4 QLoRA NF4 PW + B5 INT8 PW (63,888 B, magic='O29N')")
    ap.add_argument("--lsq-nf4", action="store_true", help="Learnable per-row LSQ-NF4 scale initialized ONCE from 4-step s* (eliminates QAT jitter!)")
    ap.add_argument("--aux-qw", action="store_true", help="+0 B deployed training-only per-square Q(s,a)+W(s,a) aux head on xf")
    ap.add_argument("--aux-b3", action="store_true", help="+0 B deployed training-only mid-trunk (B3) deep supervision head")
    ap.add_argument("--w-aux-qw", type=float, default=0.25, help="Weight for AuxQW per-square Q+W loss")
    ap.add_argument("--w-aux-b3", type=float, default=0.12, help="Weight for AuxB3 mid-trunk deep supervision loss")
    ap.add_argument("--soup-ckpts", default="", help="Comma-separated .pt files to soup instead of training")
    ap.add_argument("--max-branch-w", type=float, default=0.45, help="Balanced soup cap on any single parent weight")
    ap.add_argument("--corpus", default=f"{REPO}/results/v9_p2/v17_train_v38.v6train")
    ap.add_argument("--softq-corpora", default=V38_SQ_CORPORA)
    ap.add_argument("--val-800", default=f"{REPO}/results/v9_p2/val_d20_800.bin")
    ap.add_argument("--out-bin", default="")
    ap.add_argument("--out-pt", default="")
    ap.add_argument("--init-pt", default="")
    ap.add_argument("--save-preqat-pt", default="")
    ap.add_argument("--epochs", type=int, default=76)
    ap.add_argument("--qat-start", type=int, default=56)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--bs-sq", type=int, default=256)
    ap.add_argument("--w-sq", type=float, default=0.25)
    ap.add_argument("--pol-v9-mult", type=float, default=1.08)
    ap.add_argument("--kd-val-mult", type=float, default=1.0, help="Multiplier on teacher soft value KD weight tr['t_val_w'] (e.g. 3.0 -> ~35% soft t_val)")
    ap.add_argument("--kd-win-w", type=float, default=0.22, help="Weight on teacher soft win KD BCE(win_l, sigmoid(tw)) (e.g. 0.65 -> ~35% soft t_win)")
    ap.add_argument("--pol-v9-qat-mult", type=float, default=0.0, help="If >0, override pol_v9_mult during QAT (ep >= qat_start)")
    ap.add_argument("--sel-val800-w", type=float, default=0.0, help="If >0 and val_800 loaded, blend VAL800 RMSE/T1 into best-epoch selection")
    ap.add_argument("--lr", type=float, default=9.5e-3)
    ap.add_argument("--mp2s-lr-mult", type=float, default=0.40)
    ap.add_argument("--mp2s-qat-mult", type=float, default=0.15, help="Multiply MP2S LR during QAT (ep >= qat_start) to stop INT4 boundary thrash")
    ap.add_argument("--scale-lr-mult", type=float, default=0.02, help="AdamW LR multiplier for LSQ-NF4 scales (default 0.02 prevents scale overshoot!)")
    ap.add_argument("--eval-every", type=int, default=2, help="Eval frequency during QAT epochs")
    ap.add_argument("--wsd-stable-frac", type=float, default=0.38)
    ap.add_argument("--oth-wd", type=float, default=2.0e-4)
    ap.add_argument("--pat-wd", type=float, default=4.0e-3)
    ap.add_argument("--end-downw", type=float, default=0.80)
    ap.add_argument("--mid-upw", type=float, default=1.35)
    ap.add_argument("--ema-decay", type=float, default=0.9968)
    ap.add_argument("--swa-last", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0, help="If >0, slice first N balanced corpus rows (e.g. 1397409 on v19_train_v41)")
    ap.add_argument("--open-anchor-w", type=float, default=0.0, help="Weight for exact-draw emp=58..60 opening anchor (pins |INIT_cv| < 0.3 d)")
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    if args.lsq_nf4:
        args.nf4_q4 = True
    if args.nf4_q4:
        args.last_blk_q8 = True

    if args.cpu_self_test:
        cpu_self_test_export(last_blk_q8=args.last_blk_q8, nf4_q4=args.nf4_q4, lsq_nf4=args.lsq_nf4)
        return

    tag = "O29N" if args.nf4_q4 else ("O29C" if args.last_blk_q8 else "O29B")
    exp_bytes = O29C_EXPECTED_BYTES if (args.last_blk_q8 or args.nf4_q4) else O29B_EXPECTED_BYTES
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    masks = build_extra_global_masks(device)

    if args.soup_ckpts:
        run_soup_mode(args, device, masks)
        return

    t0 = time.time()
    tr = load_train_corpus(args.corpus, device, masks)
    if args.max_rows > 0 and tr["N"] > args.max_rows:
        old_n = tr["N"]
        for k, v in list(tr.items()):
            if torch.is_tensor(v) and v.shape[0] == old_n:
                tr[k] = v[:args.max_rows]
        tr["N"] = args.max_rows
        print(f"  [{tag}] Sliced balanced {tr['N']:,} / {old_n:,} corpus rows!", flush=True)
    N_all = tr["N"]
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

    Ps, Os, mvs, vals, emps, qs = [], [], [], [], [], []
    for pth in [p.strip() for p in args.softq_corpora.split(",") if p.strip()]:
        if not os.path.isfile(pth):
            continue
        d = load_softq_corpus(pth)
        Ps.append(d["P"].numpy().view(np.uint64)); Os.append(d["O"].numpy().view(np.uint64))
        mvs.append(d["move"]); vals.append(d["value"]); emps.append(d["empties"]); qs.append(d["q"])
    sq_P = np.concatenate(Ps); sq_O = np.concatenate(Os)
    sq_data = prep_gpu_v25({
        "P": torch.from_numpy(sq_P.view(np.int64).copy()),
        "O": torch.from_numpy(sq_O.view(np.int64).copy()),
        "move": torch.cat(mvs), "value": torch.cat(vals), "empties": torch.cat(emps),
    }, sq_P, sq_O, device, masks)
    sq_data["q_all"] = torch.cat(qs).reshape(-1, 8, 8).to(device)
    sq_data["N"] = len(sq_P)
    va18, va500 = load_val_tensors(device, masks)
    v800 = load_val800_optional(args.val_800, device, masks)
    open_anc = build_exact_draw_open_anchor(device, masks)
    v800_str = f" + val800={v800['N']:,}" if v800 is not None else ""
    print(f"[{tag}] Loaded N={N_all:,} + SoftQ={sq_data['N']:,}{v800_str} + OpenAnc(emp58..60)={open_anc['N']} in {time.time()-t0:.1f}s!", flush=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = build_o29_model(args.last_blk_q8, nf4_q4=args.nf4_q4, lsq_nf4=args.lsq_nf4, aux_qw=args.aux_qw, aux_b3=args.aux_b3).to(device)
    missing = []
    if args.init_pt and os.path.isfile(args.init_pt):
        ck_i = torch.load(args.init_pt, map_location=device, weights_only=False)
        sd_i = ck_i["model"] if isinstance(ck_i, dict) and "model" in ck_i else ck_i
        missing, unexpected = model.load_state_dict(sd_i, strict=False)
        print(f"  [{tag} Warm-Start] Loaded ckpt: {args.init_pt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    tot_b, n_par, n_sc = model.exact_lds_byte_size()
    assert tot_b == exp_bytes and tot_b <= 65331, f"{tag} bytes {tot_b} != {exp_bytes}"

    need_lsq_init = bool(args.lsq_nf4 and (not args.init_pt or any(k.endswith("_nf4_scale") for k in missing)))
    if need_lsq_init:
        model.init_lsq_nf4_scales()
    ema_model = copy.deepcopy(model)
    train_fn = torch.compile(model)
    qat_zero = torch.tensor(0.0, device=device, dtype=torch.float32)
    qat_one  = torch.tensor(1.0, device=device, dtype=torch.float32)

    mp2s_params, pat_params, f0_params, clip_params, oth_params = [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("pat_"):
            pat_params.append(p)
        elif n.startswith("f0_"):
            f0_params.append(p)
        elif n.endswith("_clip_logit") or n.endswith("_nf4_scale"):
            clip_params.append(p)
        elif (n == "stem_w") or (n.startswith("blocks.") and (n.endswith(".pw1_w") or n.endswith(".pw2_w"))):
            mp2s_params.append(p)
        else:
            oth_params.append(p)

    opt_mp2s = MP2SOptimizer(mp2s_params, lr=args.lr * args.mp2s_lr_mult, momentum=0.92, weight_decay=args.oth_wd, eps=1e-3, ns_iters=10)
    adam_groups = [
        {"params": oth_params,  "lr": args.lr,        "weight_decay": args.oth_wd},
        {"params": pat_params,  "lr": args.lr * 1.25, "weight_decay": args.pat_wd},
        {"params": f0_params,   "lr": args.lr * 0.20, "weight_decay": 1.0e-3},
    ]
    if clip_params:
        scale_lr_mult = args.scale_lr_mult if args.lsq_nf4 else 0.50
        adam_groups.append({"params": clip_params, "lr": args.lr * scale_lr_mult, "weight_decay": 0.0})
    opt_adam = torch.optim.AdamW(adam_groups, betas=(0.9, 0.98))

    spe = max(1, N_all // args.bs)
    n_drop = spe * args.bs
    total_steps = args.epochs * spe
    qat_step = max(0, (args.qat_start - 1) * spe)
    min_lr_frac = 6.0e-5 / args.lr
    w_steps = max(30, int(0.05 * total_steps))
    cool_start = int((0.05 + args.wsd_stable_frac) * total_steps)

    def lr_lam_adam(step: int) -> float:
        if step < w_steps:
            return float(step + 1) / float(w_steps)
        if step < cool_start:
            return 1.0
        q = min(1.0, max(0.0, float(step - cool_start) / float(max(1, total_steps - cool_start))))
        return min_lr_frac + (1.0 - min_lr_frac) * (1.0 - math.sqrt(q))

    def lr_lam_mp2s(step: int) -> float:
        base = lr_lam_adam(step)
        return base * args.mp2s_qat_mult if step >= qat_step else base

    sched_mp2s = torch.optim.lr_scheduler.LambdaLR(opt_mp2s, lr_lam_mp2s)
    sched_adam = torch.optim.lr_scheduler.LambdaLR(opt_adam, lr_lam_adam)

    desc_arch = "O29N-NF4-LastBlk-Q8" if args.nf4_q4 else ("O29b-LastBlk-Q8" if args.last_blk_q8 else "O29b-6B-Q4")
    use_aux = bool(args.aux_qw or args.aux_b3)
    print(
        f"=== [{tag} ({desc_arch})] params={n_par:,} scales={n_sc} "
        f"bytes={tot_b:,} B ({tot_b/1024:.3f} KiB) | ep={args.epochs} QAT>={args.qat_start} "
        f"mp2s_qat_mult={args.mp2s_qat_mult:.2f} pm={args.pol_v9_mult}/{args.pol_v9_qat_mult} "
        f"aux_qw={args.aux_qw} aux_b3={args.aux_b3} swa={args.swa_last} seed={args.seed} ===",
        flush=True,
    )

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
            r = torch.where(mv_f, 7 - r, r); c = torch.where(mh, 7 - c, c)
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
                print(f"  [{tag} Pre-QAT Snapshot @ ep={ep-1}] Saved -> {args.save_preqat_pt}", flush=True)
            if need_lsq_init:
                model.init_lsq_nf4_scales()
                ema_model.init_lsq_nf4_scales()
                print(f"  [{tag} LSQ-NF4] Initialized per-row learnable scales from 4-step MSE s* at ep={ep}", flush=True)
            model.f0_lo.data.copy_(ema_model.f0_lo.data)
            model.f0_hi.data.copy_(ema_model.f0_hi.data)
            model.f0_lo.requires_grad_(False)
            model.f0_hi.requires_grad_(False)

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
            s_idx = torch.randint(0, sq_data["N"], (args.bs_sq,), device=device)
            ssw = sq_data["swar16"][s_idx].float(); sgl = sq_data["glob"][s_idx]
            sem = sq_data["empties"][s_idx]; seg7 = sq_data["eg7"][s_idx]
            syv = sq_data["value"][s_idx].float(); sq_q = sq_data["q_all"][s_idx].float()
            ssw, _, sq_q_flat, _ = aug_d4_batch(ssw, None, sq_q, None)

            sw_cat = torch.cat([sw, ssw], dim=0); gl_cat = torch.cat([gl, sgl], dim=0)
            em_cat = torch.cat([em, sem], dim=0); eg_cat = torch.cat([eg7, seg7], dim=0)
            Bs = ssw.shape[0]
            Ba = 0
            if args.open_anchor_w > 0.0:
                asw = open_anc["swar16"].float(); agl = open_anc["glob"]
                aem = open_anc["empties"]; aeg = open_anc["eg7"]
                asw, _, _, _ = aug_d4_batch(asw, None, None, None)
                Ba = asw.shape[0]
                sw_cat = torch.cat([sw_cat, asw], dim=0); gl_cat = torch.cat([gl_cat, agl], dim=0)
                em_cat = torch.cat([em_cat, aem], dim=0); eg_cat = torch.cat([eg_cat, aeg], dim=0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_aux:
                    pv_all, wl_all, pol_all, peg_all, aux_dict = train_fn(sw_cat, gl_cat, em_cat, eg_cat, qat=uq, return_aux=True)
                else:
                    pv_all, wl_all, pol_all, peg_all = train_fn(sw_cat, gl_cat, em_cat, eg_cat, qat=uq)
                    aux_dict = None
            pv_all, wl_all, pol_all, peg_all = pv_all.float(), wl_all.float(), pol_all.float(), peg_all.float()

            pred_v = pv_all[:Bp]; win_l = wl_all[:Bp]; pol_l = pol_all[:Bp]; pred_eg = peg_all[:Bp]
            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * w_val).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * w_val).mean()
            loss_vw_cons = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(pred_v.detach() * 0.25), reduction="none") * w_val).mean() * 0.08
            loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * w_val * (tr["t_val_w"][idx] * args.kd_val_mult)).mean()
            loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * w_val * args.kd_win_w).mean()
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
            pol_m_cur = args.pol_v9_qat_mult if (args.pol_v9_qat_mult > 0.0 and ep >= args.qat_start) else args.pol_v9_mult
            loss = loss_v + loss_kd_v + 1.20 * loss_w + loss_vw_cons + loss_kd_w + pol_m_cur * (pol_per_b * w_pol).mean() + 0.18 * loss_eg

            spv = pv_all[Bp:Bp+Bs]; swl = wl_all[Bp:Bp+Bs]; spol = pol_all[Bp:Bp+Bs]; speg = peg_all[Bp:Bp+Bs]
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
            sloss_v = F.smooth_l1_loss(spv, syv, beta=1.5)
            sy_win = torch.where(syv > 0, torch.ones_like(syv), torch.where(syv < 0, torch.zeros_like(syv), torch.full_like(syv, 0.5)))
            sloss_w = F.binary_cross_entropy_with_logits(swl, sy_win)
            sloss_cons = F.binary_cross_entropy_with_logits(swl, torch.sigmoid(spv.detach() * 0.25)) * 0.08
            seg_m = ((sem >= 10.0) & (sem <= 26.0)).float()
            sloss_eg = (F.smooth_l1_loss(speg, syv, beta=2.0, reduction="none") * seg_m).sum() / (seg_m.sum() + 1e-6)
            loss = loss + args.w_sq * (sloss_v + 1.20 * sloss_w + sloss_cons + 1.10 * skl_sq20.mean() + 0.35 * sreg.mean() + 0.18 * sloss_eg)
            if Ba > 0:
                apv = pv_all[Bp+Bs:]; awl = wl_all[Bp+Bs:]
                aloss_v = F.smooth_l1_loss(apv, torch.zeros_like(apv), beta=0.5)
                aloss_w = F.binary_cross_entropy_with_logits(awl, torch.full_like(awl, 0.5))
                loss = loss + args.open_anchor_w * (aloss_v + 1.20 * aloss_w)

            if aux_dict is not None:
                if args.aux_qw and "q_sq" in aux_dict:
                    q_sq_m = aux_dict["q_sq"][:Bp].float(); w_sq_m = aux_dict["w_sq"][:Bp].float()
                    yw_sq = torch.where(q_flat > 0, torch.ones_like(q_flat), torch.where(q_flat < 0, torch.zeros_like(q_flat), torch.full_like(q_flat, 0.5)))
                    qf_cnt = q_valid.float().sum().clamp_min(1.0)
                    l_aq = (F.smooth_l1_loss(q_sq_m, q_flat, beta=2.0, reduction="none") * q_valid.float()).sum() / qf_cnt
                    l_aw = (F.binary_cross_entropy_with_logits(w_sq_m, yw_sq, reduction="none") * q_valid.float()).sum() / qf_cnt
                    q_sq_s = aux_dict["q_sq"][Bp:Bp+Bs].float(); w_sq_s = aux_dict["w_sq"][Bp:Bp+Bs].float()
                    syw_sq = torch.where(sq_q_flat > 0, torch.ones_like(sq_q_flat), torch.where(sq_q_flat < 0, torch.zeros_like(sq_q_flat), torch.full_like(sq_q_flat, 0.5)))
                    sq_cnt = sq_v.float().sum().clamp_min(1.0)
                    sl_aq = (F.smooth_l1_loss(q_sq_s, sq_q_flat, beta=2.0, reduction="none") * sq_v.float()).sum() / sq_cnt
                    sl_aw = (F.binary_cross_entropy_with_logits(w_sq_s, syw_sq, reduction="none") * sq_v.float()).sum() / sq_cnt
                    loss = loss + args.w_aux_qw * (0.20 * l_aq + 0.50 * l_aw + args.w_sq * (0.20 * sl_aq + 0.50 * sl_aw))
                if args.aux_b3 and "b3_val" in aux_dict:
                    b3_v = aux_dict["b3_val"][:Bp].float()
                    b3_w = aux_dict["b3_win"][:Bp].float()
                    b3_p = aux_dict["b3_pol"][:Bp].float()
                    l_b3v = (F.smooth_l1_loss(b3_v, yv, beta=2.0, reduction="none") * w_val).mean()
                    l_b3w = (F.binary_cross_entropy_with_logits(b3_w, y_win, reduction="none") * w_val).mean()
                    b3_ml = b3_p.masked_fill(~legal_m, -1e9)
                    b3_logp = F.log_softmax(b3_ml / T_kl, dim=1)
                    b3_kl = torch.where(legal_m, p_t * (torch.log(p_t.clamp_min(1e-8)) - b3_logp), torch.zeros_like(p_t)).sum(dim=1) * T_kl2
                    loss = loss + args.w_aux_b3 * (0.50 * l_b3v + 0.60 * l_b3w + 0.80 * (b3_kl * w_pol).mean())

            opt_mp2s.zero_grad(set_to_none=True); opt_adam.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt_mp2s.step(); opt_adam.step()
            sched_mp2s.step(); sched_adam.step()
            gstep += 1

            ema_d = args.ema_decay if args.init_pt else min(args.ema_decay, (1.0 + gstep) / (10.0 + gstep))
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

        if args.epochs <= 12 or ep in (1, 15, 30, 45, args.qat_start) or (ep >= args.qat_start and (ep % max(1, args.eval_every) == 0 or ep == args.epochs)):
            ev = evaluate_v28(ema_model, va18, va500, qat=True)
            e8_s = ""
            sel_metric = ev["comp"]
            if v800 is not None:
                e8 = eval_val800(ema_model, v800, qat=True)
                e8_s = f" | V800={e8['rmse800']:.3f}/{e8['win800']:.1f}%/{e8['t1_800']:.1f}%"
                if args.sel_val800_w > 0.0:
                    v8_term = e8["rmse800"] - 0.030 * (e8["win800"] - 87.5) - 0.010 * (e8["t1_800"] - 50.0)
                    sel_metric = (1.0 - args.sel_val800_w) * ev["comp"] + args.sel_val800_w * v8_term
            mark = ""
            if (args.epochs <= 12 or args.qat_start <= 1 or ep >= args.qat_start + 2) and sel_metric < best_sel:
                best_sel = sel_metric; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            cur_lr = sched_adam.get_last_lr()[0]
            cv_b, _ = eval_init_cv_v29(ema_model, open_anc, qat=True)
            print(
                f"  [{tag}] ep={ep:2d} ({(time.time()-t_loop)/60:.2f}m, lr={cur_lr:.2e}) | "
                f"MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} MAE23={ev['mae23']:.3f} Cl27={ev['cl27_mae']:.3f}({ev['cl27_sgn']:.1f}%) | "
                f"Win23={ev['win23']:.2f}% BCE23={ev['bce23']:.4f} T1={ev['t1']:.2f}% T1_23={ev['t1_23']:.2f}% | "
                f"SQ: Opt={ev['opt']:.1f}% T1R={ev['t1r']:.3f} KL1.3={ev['kl13']:.3f}{e8_s} | init={cv_b:+.2f}d | c={ev['comp']:.4f}{mark}",
                flush=True,
            )

    train_min = (time.time() - t_loop) / 60.0
    if best_state is not None:
        ema_model.load_state_dict(best_state)
    if swa_sum is not None and swa_cnt >= 2:
        swa_state = {k: (v / float(swa_cnt)).to(ema_model.state_dict()[k].dtype) for k, v in swa_sum.items()}
        ema_model.load_state_dict(swa_state)
        ev_swa = evaluate_v28(ema_model, va18, va500, qat=True)
        print(f"  [{tag} Tail-SWA ({swa_cnt} snaps)] MID={ev_swa['mid_r']:.3f} LA={ev_swa['la_r']:.3f} c={ev_swa['comp']:.4f} (vs best={best_sel:.4f})", flush=True)
        if ev_swa["comp"] >= best_sel and best_state is not None:
            ema_model.load_state_dict(best_state)
        else:
            best_sel = ev_swa["comp"]

    ev_q = evaluate_v28(ema_model, va18, va500, qat=True)
    ev_f = evaluate_v28(ema_model, va18, va500, qat=False)
    e8_q = eval_val800(ema_model, v800, qat=True) if v800 is not None else None
    cv_b, cv_w = eval_init_cv_v29(ema_model, open_anc, qat=True)
    with torch.no_grad():
        sw0 = va18["swar16"][:16].float(); gl0 = va18["glob"][:16]; em0 = va18["empties"][:16]; eg0 = va18["eg7"][:16]
        v0, w0, p0, _ = ema_model(sw0, gl0, em0, eg0, qat=True)
        dv = dw = dp = 0.0
        for sy in range(1, 8):
            vs, ws_o, ps, _ = ema_model(apply_d4(sw0, sy), gl0, em0, eg0, qat=True)
            ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
            dv = max(dv, float((v0 - vs).abs().max()))
            dw = max(dw, float((w0 - ws_o).abs().max()))
            dp = max(dp, float((p0 - ps_inv).abs().max()))
        assert dv < 1e-3 and dw < 1e-3 and dp < 1e-3, f"D4 FAIL dv={dv} dw={dw} dp={dp}"
    sz = export_v29b_q4_bin(ema_model, args.out_bin) if args.out_bin else 0
    w26, r26_all, r26_18, r26_22, n26 = fit_ols_v28_full(ema_model, tr, va18, device, max_emp=26)
    w30, r30_all, r30_18, r30_22, n30 = fit_ols_v28_full(ema_model, tr, va18, device, max_emp=30)
    if args.out_pt:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_pt)), exist_ok=True)
        torch.save({"model": ema_model.state_dict(), "ev_q": ev_q, "e8_q": e8_q, "ols26": w26, "ols30": w30, "best_ep": best_ep, "last_blk_q8": args.last_blk_q8}, args.out_pt)

    v800_line = (
        f"  VAL800(2K): RMSE={e8_q['rmse800']:.3f} MAE={e8_q['mae800']:.3f} Win={e8_q['win800']:.2f}% T1={e8_q['t1_800']:.2f}%\n"
        if e8_q is not None else ""
    )
    print(
        f"\n=== [{tag} COMPLETE ({sz:,} B = {sz/1024:.3f} KiB, {train_min:.2f}m, best_ep={best_ep}, D4 dv={dv:.1e} dp={dp:.1e}, INIT_cv={cv_b:+.3f}/{cv_w:+.3f}d)] ===\n"
        f"  Exported: {args.out_bin}\n"
        f"  MID={ev_q['mid_r']:.3f} LA={ev_q['la_r']:.3f} MAE23={ev_q['mae23']:.3f} Cl27={ev_q['cl27_mae']:.3f}({ev_q['cl27_sgn']:.1f}%) "
        f"19-22={ev_q['mae_s22']:.3f}({ev_q['sv_s22']:.1f}%)\n"
        f"  Win23={ev_q['win23']:.2f}% BCE23={ev_q['bce23']:.4f} CE23={ev_q['ce23']:.3f} T1={ev_q['t1']:.2f}% T1_23={ev_q['t1_23']:.2f}% | "
        f"SQ: T1R={ev_q['t1r']:.3f} Exp={ev_q['exp']:.3f} Opt={ev_q['opt']:.1f}% KL1.3={ev_q['kl13']:.3f} | "
        f"FP32->Q dMAE23={ev_q['mae23']-ev_f['mae23']:+.4f}d | c={ev_q['comp']:.4f}\n"
        f"{v800_line}"
        f"  2-Bucket 5-Fam OLS (10..26, n={n26:,}): ALL={r26_all:.4f} (18..21:{r26_18:.3f}, 22..26:{r26_22:.3f})",
        flush=True,
    )
    print("[OLS5_LO] " + ",".join(f"{x:.5f}" for x in w26[:12]), flush=True)
    print("[OLS5_HI] " + ",".join(f"{x:.5f}" for x in w26[12:]), flush=True)


if __name__ == "__main__":
    main()
