#!/usr/bin/env python3
"""
Aoi-64 V28 ("OX28") Full 76-Epoch Trainer, Shared-Basin 3-Way Corridor Souper, & Per-Row INT8 Exporter.

Supports BOTH double-capacity (1.87-1.89x OX25, <= 65,331 B CU-LDS) RDNA4 candidates:
  - variant "C" (OX28c, arch=16, magic "O28C"): C=48, PW=96, 4-blk, 1-phase 5-Fam LUT, VAL_H=32
  - variant "A" (OX28a, arch=17, magic "O28A"): C=48, PW=64, 4-blk, 2-phase 5-Fam LUT, VAL_H=48

Modes:
  1. Training (`--variant C|A --out-pt ... --out-bin ...`):
     Full MP-2S + AdamW WSD training + Late-QAT + Tail-SWA + optional `--save-preqat-pt` & `--init-pt`
     for shared-basin 3-way corridor souping (pm=1.08 base -> pm=1.02 & pm=1.14 18-ep branches!).
  2. Souping (`--variant C|A --soup-ckpts pt0,pt1,pt2 --out-bin ... --out-pt ...`):
     Simplex grid search over shared-basin FP32 checkpoints (step 0.10 by `comp`), exact 8-way D4 check,
     Per-Row + Per-(Phase,Family) INT8 `.bin` export matching `src/v9/model_spec_v28.hpp`, and 2-bucket
     5-Fam OLS fit (`emp=10..26` and `emp=10..30` for OX28a!).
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
from train_h21_softq import load_softq_corpus, VAL500_NPZ
from screen_v7g_vs_v7b import (
    load_v6train,
    REC_IS_D10, REC_IS_D9, REC_IS_DEEP, REC_EG_OK,
)
from train_v25_swar_export import prep_gpu_v25, MP2SOptimizer, apply_d4_bb_np, extract_swar16_np
from screen_v28_int8_double import (
    CAND_CONFIGS,
    DEFAULT_SQ_CORPORA,
    Aoi64V28Int8Double,
    evaluate_v28,
)

REPO = "/home/matt/Work/othello-sram-gpu"
MAGIC_O28C = 0x4338324F  # "O28C"
MAGIC_O28A = 0x4138324F  # "O28A"
VER_AOI64_V28 = 28


def quantize_per_row_int8(t: torch.Tensor):
    """Quantize tensor into (int8_bytes, fp16_scales_u16) matching q8_per_row_ste_soft bit-for-bit."""
    wf = t.detach().float().cpu()
    if wf.ndim == 2:
        amax = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
        sc_f16 = (amax / 127.0).to(torch.float16)
        sc = sc_f16.float().clamp_min(1e-7)
        q = torch.clamp(torch.round(wf / sc), -127.0, 127.0).to(torch.int8).contiguous().numpy()
        sc_u16 = sc_f16.reshape(-1).contiguous().numpy().view(np.uint16)
    elif wf.ndim == 3:
        amax = wf.abs().amax(dim=2, keepdim=True).clamp_min(1e-6)
        sc_f16 = (amax / 127.0).to(torch.float16)
        sc = sc_f16.float().clamp_min(1e-7)
        q = torch.clamp(torch.round(wf / sc), -127.0, 127.0).to(torch.int8).contiguous().numpy()
        sc_u16 = sc_f16.reshape(-1).contiguous().numpy().view(np.uint16)
    else:
        amax = wf.abs().amax().clamp_min(1e-6)
        sc_f16 = (amax / 127.0).to(torch.float16).reshape(1)
        sc = sc_f16.float().clamp_min(1e-7)
        q = torch.clamp(torch.round(wf / sc), -127.0, 127.0).to(torch.int8).contiguous().numpy()
        sc_u16 = sc_f16.contiguous().numpy().view(np.uint16)
    return q.reshape(-1), sc_u16.reshape(-1)


def export_v28_q8_bin(model: Aoi64V28Int8Double, variant: str, out_path: str) -> int:
    """Export Per-Row + Per-(Phase,Family) FP16-scaled INT8 binary matching src/v9/model_spec_v28.hpp 1:1."""
    def align8(x: int) -> int:
        return ((x + 7) // 8) * 8

    def align16(x: int) -> int:
        return ((x + 15) // 16) * 16

    # Exact tensor + alignment sequence matching Aoi64V28Layout in src/v9/model_spec_v28.hpp:
    # (tensor, align8_before, align8_after)
    entries = [
        (model.pat_c24,     False, False),
        (model.pat_edge,    False, False),
        (model.pat_row2,    False, False),
        (model.pat_d8,      False, False),
        (model.pat_d7,      False, False),
        (model.stem_w,      True,  False),
        (model.stem_pat_g,  False, False),
        (model.stem_pos_b,  False, False),
        (model.stem_ph_w,   False, False),
        (model.stem_q_g,    False, False),
        (model.glob_w,      True,  False),
        (model.tick_rms_g,  False, False),
        (model.tick_g,      False, False),
        (model.tick_b,      False, False),
        (model.mid_pos_b,   False, False),
    ]
    for blk in model.blocks:
        entries.extend([
            (blk.dw_w,   True,  False),
            (blk.ax_w,   False, False),
            (blk.dw_b,   False, False),
            (blk.ph_w,   False, False),
            (blk.film_g, False, False),
            (blk.pw1_w,  True,  False),
            (blk.pw1_b,  False, False),
            (blk.pw2_w,  True,  False),  # row-major [C, PW_H], NO transpose!
            (blk.pw2_b,  False, True),   # BLK_BYTES = align8(BO_PW2_B + C)
        ])
    for s in range(model.N_SE):
        entries.extend([
            (model.se_w1[s], False, False),
            (model.se_w2[s], False, False),
        ])
    entries.extend([
        (model.final_rms_g, False, False),
        (model.pol_w1,      True,  False),
        (model.pol_pos_b1,  False, False),
        (model.pol_ph_w1,   False, False),
        (model.pol_film_g1, False, False),
        (model.pol_xm_w1,   False, False),
        (model.pol_ctx_w2,  True,  False),
        (model.pol_w2,      False, False),
        (model.pol_b2,      False, False),
        (model.val_skip,    False, False),
        (model.val_w1,      False, False),
        (model.val_b1,      False, False),
        (model.val_w2,      False, False),
        (model.val_b2,      False, False),
        (model.win_w2,      False, False),
        (model.win_b2,      False, False),
        (model.f0_lo,       False, False),
        (model.f0_hi,       False, False),
    ])

    q_list = []
    sc_chunks = []
    for t, a_pre, a_post in entries:
        q, sc = quantize_per_row_int8(t)
        q_list.append((q, a_pre, a_post))
        sc_chunks.append(sc)
    sc_all = np.concatenate(sc_chunks, axis=0)
    n_scales = int(sc_all.size)

    scales_off = 64
    weights_off = align16(scales_off + n_scales * 2)

    cur = weights_off
    placements = []
    for q, a_pre, a_post in q_list:
        if a_pre:
            cur = align8(cur)
        placements.append((cur, q.tobytes()))
        cur += int(q.size)
        if a_post:
            cur = align8(cur)
    raw_bytes = cur
    tot_bytes = align16(raw_bytes)
    expected_bytes = 63760 if variant == "C" else 62928
    assert tot_bytes == expected_bytes, f"OX28{variant} size mismatch: {tot_bytes} != {expected_bytes}"
    assert tot_bytes <= 65331 and (tot_bytes % 16 == 0), f"OX28 size violation: {tot_bytes} > 65,331 B!"

    magic = MAGIC_O28C if variant == "C" else MAGIC_O28A
    buf = bytearray(tot_bytes)
    struct.pack_into(
        "<I8H4I28s", buf, 0,
        magic, VER_AOI64_V28, model.C, model.pw_list[0], model.N_TICKS,
        model.N_PAT_PH, model.VAL_H, model.POL_H, 0,
        tot_bytes, n_scales, scales_off, weights_off, b"\x00" * 28,
    )
    sc_bytes = sc_all.tobytes()
    buf[scales_off:scales_off + len(sc_bytes)] = sc_bytes
    for off, qb in placements:
        buf[off:off + len(qb)] = qb

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(buf)
    os.replace(tmp, out_path)
    return tot_bytes


@torch.no_grad()
def fit_ols_v28_full(model: Aoi64V28Int8Double, tr: dict, va18: dict, device: torch.device, max_emp: int = 26):
    """Exact 2-Bucket 5-Fam OLS fit on emp=10..max_emp returning full 24-float [LO, HI] + RMSEs."""
    model.eval()
    qt1 = torch.tensor(1.0, device=device)
    m_tr = (tr["empties"] >= 10.0) & (tr["empties"] <= float(max_emp)) & tr["eg_ok"]
    idx = torch.where(m_tr)[0]
    Xs, Ys, Es = [], [], []
    for s in range(0, len(idx), 16384):
        bi = idx[s:s + 16384]
        ps, _, _ = model.compute_pat_sums(tr["swar16"][bi].float(), tr["empties"][bi], qt1)
        Xs.append(torch.cat([ps, tr["eg7"][bi]], dim=1).cpu().numpy())
        Ys.append(tr["value"][bi].cpu().numpy())
        Es.append(tr["empties"][bi].cpu().numpy())
    X = np.concatenate(Xs); y = np.concatenate(Ys); e = np.concatenate(Es)
    span = float(max_emp - 10)
    t = np.clip((e - 10.0) / span, 0.0, 1.0)[:, None]

    m_va = (va18["empties"] >= 10.0) & (va18["empties"] <= float(max_emp))
    vi = torch.where(m_va)[0]
    ps_v, _, _ = model.compute_pat_sums(va18["swar16"][vi].float(), va18["empties"][vi], qt1)
    Xv = torch.cat([ps_v, va18["eg7"][vi]], dim=1).cpu().numpy()
    yv = va18["value"][vi].cpu().numpy(); ev = va18["empties"][vi].cpu().numpy()
    tv = np.clip((ev - 10.0) / span, 0.0, 1.0)[:, None]

    Phi_tr = np.concatenate([(1.0 - t) * X, t * X], axis=1)
    Phi_va = np.concatenate([(1.0 - tv) * Xv, tv * Xv], axis=1)
    w = np.linalg.solve(Phi_tr.T @ Phi_tr + 1e-3 * np.eye(Phi_tr.shape[1]), Phi_tr.T @ y)
    pred = Phi_va @ w
    r_all = float(np.sqrt(np.mean((pred - yv) ** 2)))
    m18 = (ev >= 18) & (ev <= 21)
    m22 = (ev >= 22) & (ev <= 26)
    r18 = float(np.sqrt(np.mean((pred[m18] - yv[m18]) ** 2)))
    r22 = float(np.sqrt(np.mean((pred[m22] - yv[m22]) ** 2)))
    return w, r_all, r18, r22, len(y)


def load_val_tensors(device, masks):
    raw_v18 = load_corpus(f"{REPO}/data/val_d18.bin")
    va18 = prep_gpu_v25(raw_v18, raw_v18["P"].numpy().view(np.uint64), raw_v18["O"].numpy().view(np.uint64), device, masks)
    val500_npz = dict(np.load(VAL500_NPZ))
    v5_P = val500_npz["P"].astype(np.uint64); v5_O = val500_npz["O"].astype(np.uint64)
    va500 = prep_gpu_v25({
        "P": torch.from_numpy(v5_P.view(np.int64).copy()),
        "O": torch.from_numpy(v5_O.view(np.int64).copy()),
        "move": torch.from_numpy(val500_npz["bm_val18"].astype(np.int64)),
        "value": torch.from_numpy(val500_npz["val_val18"].astype(np.float32)),
        "empties": torch.from_numpy(val500_npz["emp"].astype(np.float32)),
    }, v5_P, v5_O, device, masks)
    va500["q_all"] = torch.from_numpy(val500_npz["q_d16"].astype(np.float32)).reshape(len(v5_P), 64).to(device)
    return va18, va500


def load_train_corpus(corpus_path: str, device, masks):
    recs = load_v6train(corpus_path)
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
    tr["N"] = N_all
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
    return tr


def run_soup_mode(args, cfg, device, masks):
    va18, va500 = load_val_tensors(device, masks)
    paths = [p.strip() for p in args.soup_ckpts.split(",") if p.strip()]
    assert len(paths) >= 2, "--soup-ckpts requires >= 2 .pt files"
    sds = []
    model = Aoi64V28Int8Double(cfg["C"], cfg["pw_list"], cfg["n_pat_phases"], cfg["val_h"], cfg["pol_h"]).to(device).eval()

    print(f"=== [OX28-{args.variant} ({cfg['name']}) Shared-Basin Corridor Soup | N={len(paths)}] ===", flush=True)
    for pi, pth in enumerate(paths):
        ck = torch.load(pth, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        sds.append(sd)
        model.load_state_dict(sd)
        ev = evaluate_v28(model, va18, va500, qat=True)
        print(
            f"  [Parent {pi}] {os.path.basename(pth)} | MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} MAE23={ev['mae23']:.3f} "
            f"Cl27={ev['cl27_mae']:.3f} Win23={ev['win23']:.2f}% BCE23={ev['bce23']:.4f} "
            f"T1={ev['t1']:.2f}% T1_23={ev['t1_23']:.2f}% Opt={ev['opt']:.1f}% KL1.3={ev['kl13']:.3f} | c={ev['comp']:.4f}",
            flush=True,
        )

    # Build simplex grid (step=0.10) for 2 or 3 parents
    grid = []
    if len(sds) == 2:
        for i in range(11):
            grid.append((i / 10.0, (10 - i) / 10.0))
    elif len(sds) == 3:
        for i in range(11):
            for j in range(11 - i):
                k = 10 - i - j
                grid.append((i / 10.0, j / 10.0, k / 10.0))
    else:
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
                f"MAE23={ev['mae23']:.3f} Cl27={ev['cl27_mae']:.3f} Win23={ev['win23']:.2f}% BCE23={ev['bce23']:.4f} "
                f"T1={ev['t1']:.2f}% T1_23={ev['t1_23']:.2f}% Opt={ev['opt']:.1f}% KL1.3={ev['kl13']:.3f} | c={ev['comp']:.4f}",
                flush=True,
            )

    model.load_state_dict(best_sd)
    ev_q = evaluate_v28(model, va18, va500, qat=True)
    ev_f = evaluate_v28(model, va18, va500, qat=False)

    # Exact 8-way D4 check on GPU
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

    sz = export_v28_q8_bin(model, args.variant, args.out_bin) if args.out_bin else 0
    tr = load_train_corpus(args.corpus, device, masks)
    w26, r26_all, r26_18, r26_22, n26 = fit_ols_v28_full(model, tr, va18, device, max_emp=26)
    w30, r30_all, r30_18, r30_22, n30 = fit_ols_v28_full(model, tr, va18, device, max_emp=30)
    if args.out_pt:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_pt)), exist_ok=True)
        torch.save({"model": best_sd, "variant": args.variant, "weights": best_w, "ev_q": ev_q, "ols26": w26, "ols30": w30}, args.out_pt)

    print(
        f"\n=== [OX28-{args.variant} SOUP COMPLETE ({sz:,} B = {sz/1024:.3f} KiB, w={best_w}, D4 dv={dv:.1e} dp={dp:.1e})] ===\n"
        f"  Exported: {args.out_bin}\n"
        f"  MID={ev_q['mid_r']:.3f} LA={ev_q['la_r']:.3f} MAE23={ev_q['mae23']:.3f} Cl27={ev_q['cl27_mae']:.3f}({ev_q['cl27_sgn']:.1f}%) "
        f"19-22={ev_q['mae_s22']:.3f}({ev_q['sv_s22']:.1f}%)\n"
        f"  Win23={ev_q['win23']:.2f}% BCE23={ev_q['bce23']:.4f} CE23={ev_q['ce23']:.3f} T1={ev_q['t1']:.2f}% T1_23={ev_q['t1_23']:.2f}% | "
        f"SQ: T1R={ev_q['t1r']:.3f} Exp={ev_q['exp']:.3f} Opt={ev_q['opt']:.1f}% KL1.3={ev_q['kl13']:.3f} | "
        f"FP32->INT8 dMAE23={ev_q['mae23']-ev_f['mae23']:+.4f}d | c={ev_q['comp']:.4f}\n"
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
    ap.add_argument("--variant", choices=["C", "A"], required=True, help="C=OX28c (PW=96, 1-ph), A=OX28a (PW=64, 2-ph)")
    ap.add_argument("--soup-ckpts", default="", help="Comma-separated .pt files to soup instead of training")
    ap.add_argument("--corpus", default=f"{REPO}/results/v9_p2/v16_train_v37.v6train")
    ap.add_argument("--softq-corpora", default=DEFAULT_SQ_CORPORA)
    ap.add_argument("--out-bin", default="")
    ap.add_argument("--out-pt", default="")
    ap.add_argument("--init-pt", default="")
    ap.add_argument("--save-preqat-pt", default="")
    ap.add_argument("--epochs", type=int, default=76)
    ap.add_argument("--qat-start", type=int, default=60)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--bs-sq", type=int, default=256)
    ap.add_argument("--w-sq", type=float, default=0.25)
    ap.add_argument("--pol-v9-mult", type=float, default=1.08)
    ap.add_argument("--lr", type=float, default=9.5e-3)
    ap.add_argument("--mp2s-lr-mult", type=float, default=0.40)
    ap.add_argument("--wsd-stable-frac", type=float, default=0.40)
    ap.add_argument("--oth-wd", type=float, default=2.0e-4)
    ap.add_argument("--pat-wd", type=float, default=4.0e-3)
    ap.add_argument("--end-downw", type=float, default=0.80)
    ap.add_argument("--mid-upw", type=float, default=1.35)
    ap.add_argument("--close-upw", type=float, default=0.0, help="Close-game (|y|<=6d, emp>=21) value/win precision upweight (e.g. 0.45 for OX28d)")
    ap.add_argument("--close-pol-upw", type=float, default=0.0, help="Close-game (|y|<=8d, emp>=23) policy precision upweight (e.g. 0.25 for OX28d)")
    ap.add_argument("--ema-decay", type=float, default=0.9968)
    ap.add_argument("--swa-last", type=int, default=7)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    cfg = CAND_CONFIGS[args.variant]
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    masks = build_extra_global_masks(device)

    if args.soup_ckpts:
        run_soup_mode(args, cfg, device, masks)
        return

    t0 = time.time()
    tr = load_train_corpus(args.corpus, device, masks)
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
    if args.close_upw > 0.0:
        cl_v = torch.where(em_all >= 21.0, 1.0 + args.close_upw * torch.exp(-((tr["value"] / 6.0) ** 2)), torch.ones_like(em_all))
        tr["w_val"] = tr["w_val"] * (cl_v / cl_v.mean())
    if args.close_pol_upw > 0.0:
        cl_p = torch.where(em_all >= 23.0, 1.0 + args.close_pol_upw * torch.exp(-((tr["value"] / 8.0) ** 2)), torch.ones_like(em_all))
        tr["w_pol"] = tr["w_pol"] * (cl_p / cl_p.mean())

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
    print(f"[OX28-{args.variant}] Loaded N={N_all:,} + SoftQ={sq_data['N']:,} in {time.time()-t0:.1f}s!", flush=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = Aoi64V28Int8Double(cfg["C"], cfg["pw_list"], cfg["n_pat_phases"], cfg["val_h"], cfg["pol_h"]).to(device)
    if args.init_pt and os.path.isfile(args.init_pt):
        ck_i = torch.load(args.init_pt, map_location=device, weights_only=False)
        model.load_state_dict(ck_i["model"] if isinstance(ck_i, dict) and "model" in ck_i else ck_i)
        print(f"  [OX28-{args.variant} Warm-Start] Loaded shared-basin ckpt: {args.init_pt}", flush=True)
    b_flat, _, n_par, n_sc = model.int8_g32_byte_size()
    assert b_flat <= 65331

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
        elif (n == "stem_w") or (n.startswith("blocks.") and (n.endswith(".pw1_w") or n.endswith(".pw2_w"))):
            mp2s_params.append(p)
        else:
            oth_params.append(p)

    opt_mp2s = MP2SOptimizer(mp2s_params, lr=args.lr * args.mp2s_lr_mult, momentum=0.92, weight_decay=args.oth_wd, eps=1e-3, ns_iters=10)
    opt_adam = torch.optim.AdamW([
        {"params": oth_params, "lr": args.lr,        "weight_decay": args.oth_wd},
        {"params": pat_params, "lr": args.lr * 1.25, "weight_decay": args.pat_wd},
        {"params": f0_params,  "lr": args.lr * 0.20, "weight_decay": 1.0e-3},
    ], betas=(0.9, 0.98))

    spe = max(1, N_all // args.bs)
    n_drop = spe * args.bs
    total_steps = args.epochs * spe
    min_lr_frac = 6.0e-5 / args.lr
    w_steps = max(30, int(0.05 * total_steps))
    cool_start = int((0.05 + args.wsd_stable_frac) * total_steps)

    def lr_lam(step: int) -> float:
        if step < w_steps:
            return float(step + 1) / float(w_steps)
        if step < cool_start:
            return 1.0
        q = min(1.0, max(0.0, float(step - cool_start) / float(max(1, total_steps - cool_start))))
        return min_lr_frac + (1.0 - min_lr_frac) * (1.0 - math.sqrt(q))

    sched_mp2s = torch.optim.lr_scheduler.LambdaLR(opt_mp2s, lr_lam)
    sched_adam = torch.optim.lr_scheduler.LambdaLR(opt_adam, lr_lam)

    print(
        f"=== [OX28-{args.variant} ({cfg['name']})] params={n_par:,} scales={n_sc} bytes={b_flat:,} B ({b_flat/1024:.2f} KiB) | "
        f"ep={args.epochs} QAT>={args.qat_start} pm={args.pol_v9_mult} seed={args.seed} ===",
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
                print(f"  [OX28-{args.variant} Pre-QAT Snapshot @ ep={ep-1}] Saved -> {args.save_preqat_pt}", flush=True)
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pv_all, wl_all, pol_all, peg_all = train_fn(sw_cat, gl_cat, em_cat, eg_cat, qat=uq)
            pv_all, wl_all, pol_all, peg_all = pv_all.float(), wl_all.float(), pol_all.float(), peg_all.float()

            pred_v = pv_all[:Bp]; win_l = wl_all[:Bp]; pol_l = pol_all[:Bp]; pred_eg = peg_all[:Bp]
            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * w_val).mean()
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
            loss = loss_v + loss_kd_v + 1.20 * loss_w + loss_vw_cons + loss_kd_w + args.pol_v9_mult * (pol_per_b * w_pol).mean() + 0.18 * loss_eg

            spv = pv_all[Bp:]; swl = wl_all[Bp:]; spol = pol_all[Bp:]; speg = peg_all[Bp:]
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

            opt_mp2s.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt_mp2s.step(); opt_adam.step()
            sched_mp2s.step(); sched_adam.step()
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
            ev = evaluate_v28(ema_model, va18, va500, qat=True)
            mark = ""
            if ep >= args.qat_start + 2 and ev["comp"] < best_sel:
                best_sel = ev["comp"]; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            cur_lr = sched_adam.get_last_lr()[0]
            print(
                f"  [OX28-{args.variant}] ep={ep:2d} ({(time.time()-t_loop)/60:.2f}m, lr={cur_lr:.2e}) | "
                f"MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} MAE23={ev['mae23']:.3f} Cl27={ev['cl27_mae']:.3f} | "
                f"Win23={ev['win23']:.2f}% BCE23={ev['bce23']:.4f} T1={ev['t1']:.2f}% T1_23={ev['t1_23']:.2f}% | "
                f"SQ: Opt={ev['opt']:.1f}% Exp={ev['exp']:.3f} KL1.3={ev['kl13']:.3f} | c={ev['comp']:.4f}{mark}",
                flush=True,
            )

    train_min = (time.time() - t_loop) / 60.0
    if best_state is not None:
        ema_model.load_state_dict(best_state)
    if swa_sum is not None and swa_cnt >= 2:
        swa_state = {k: (v / float(swa_cnt)).to(ema_model.state_dict()[k].dtype) for k, v in swa_sum.items()}
        ema_model.load_state_dict(swa_state)
        ev_swa = evaluate_v28(ema_model, va18, va500, qat=True)
        print(f"  [OX28-{args.variant} Tail-SWA ({swa_cnt} snaps)] MID={ev_swa['mid_r']:.3f} LA={ev_swa['la_r']:.3f} c={ev_swa['comp']:.4f} (vs best={best_sel:.4f})", flush=True)
        if ev_swa["comp"] >= best_sel and best_state is not None:
            ema_model.load_state_dict(best_state)
        else:
            best_sel = ev_swa["comp"]

    ev_q = evaluate_v28(ema_model, va18, va500, qat=True)
    ev_f = evaluate_v28(ema_model, va18, va500, qat=False)
    sz = export_v28_q8_bin(ema_model, args.variant, args.out_bin) if args.out_bin else 0
    w26, r26_all, r26_18, r26_22, n26 = fit_ols_v28_full(ema_model, tr, va18, device, max_emp=26)
    w30, r30_all, r30_18, r30_22, n30 = fit_ols_v28_full(ema_model, tr, va18, device, max_emp=30)
    if args.out_pt:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_pt)), exist_ok=True)
        torch.save({"model": ema_model.state_dict(), "variant": args.variant, "ev_q": ev_q, "ols26": w26, "ols30": w30, "best_ep": best_ep}, args.out_pt)

    print(
        f"\n=== [OX28-{args.variant} ({cfg['name']}) COMPLETE ({sz:,} B = {sz/1024:.3f} KiB, {train_min:.2f}m, best_ep={best_ep})] ===\n"
        f"  Exported: {args.out_bin}\n"
        f"  MID={ev_q['mid_r']:.3f} LA={ev_q['la_r']:.3f} MAE23={ev_q['mae23']:.3f} Cl27={ev_q['cl27_mae']:.3f}({ev_q['cl27_sgn']:.1f}%) "
        f"19-22={ev_q['mae_s22']:.3f}({ev_q['sv_s22']:.1f}%)\n"
        f"  Win23={ev_q['win23']:.2f}% BCE23={ev_q['bce23']:.4f} CE23={ev_q['ce23']:.3f} T1={ev_q['t1']:.2f}% T1_23={ev_q['t1_23']:.2f}% | "
        f"SQ: T1R={ev_q['t1r']:.3f} Exp={ev_q['exp']:.3f} Opt={ev_q['opt']:.1f}% KL1.3={ev_q['kl13']:.3f} | "
        f"FP32->INT8 dMAE23={ev_q['mae23']-ev_f['mae23']:+.4f}d | c={ev_q['comp']:.4f}\n"
        f"  2-Bucket 5-Fam OLS (10..26, n={n26:,}): ALL={r26_all:.4f} (18..21:{r26_18:.3f}, 22..26:{r26_22:.3f})\n"
        f"  2-Bucket 5-Fam OLS (10..30, n={n30:,}): ALL={r30_all:.4f} (18..21:{r30_18:.3f}, 22..26:{r30_22:.3f})",
        flush=True,
    )
    print("[OLS5_LO] " + ",".join(f"{x:.5f}" for x in w26[:12]), flush=True)
    print("[OLS5_HI] " + ",".join(f"{x:.5f}" for x in w26[12:]), flush=True)
    print("[OLS5_30_LO] " + ",".join(f"{x:.5f}" for x in w30[:12]), flush=True)
    print("[OLS5_30_HI] " + ",".join(f"{x:.5f}" for x in w30[12:]), flush=True)


if __name__ == "__main__":
    main()
