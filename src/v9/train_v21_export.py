#!/usr/bin/env python3
"""
Aoi-64 V21-5Fam-Pol ("OX20" compatible, 64,832 B = 63.312 KB, 95.9 us @ B=256!) Trainer & Exporter.

Upgrades over V20-5Fam-Pol (42.19%, LA=4.235 d, MID=3.420 d, +82.3 Elo over v12):
  1. Scales clean 0-overlap Egaroucid l=14 midgame corpus 2.6x:
       corpus_v19_l16_mid.bin (104K) + corpus_v21_l14_mid.bin (~170K) = ~275K novel emp=21..54 boards!
  2. Denoises legacy DEEP=0 (d8/d10) v9_train value labels in emp=23..38 (0.60x) now that ~200K clean l=14
     boards directly cover emp=23..38!
  3. Upgrades Soft-Q + KD Policy precision (1.20x v9_train Soft-Q/KD + gentler 0.30x ls=0.10 CE on l=14 extra)
     to lift T1 / SoftQ500 Opt & T1R while driving MID <= 3.30 d and LA <= 4.10 d!
  4. Keeps exact "OX20" binary format (64,832 B, 70/80 scales, 0 spills, 95.9 us @ B=256) -> 100% plug-and-play
     in /tmp/engine_aoi64_v20_test with zero kernel/engine risk!
"""

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "bench")
sys.path.insert(0, "src")
sys.path.insert(0, "src/v2")
sys.path.insert(0, "src/v3")
sys.path.insert(0, "src/v4")
sys.path.insert(0, "src/v5")
sys.path.insert(0, "src/v6")
sys.path.insert(0, "src/v9")

from train_v2 import load_corpus
from train_v3 import build_extra_global_masks
from train_v4 import prep_gpu_v4
from train_h13 import apply_d4, invert_d4_pol
from train_h21_softq import VAL500_NPZ
from screen_v7g_vs_v7b import (
    load_v6train, REC_IS_D10, REC_IS_D9, REC_IS_DEEP, REC_EG_OK,
)
from train_v19_vonly_export import fit_ols_v19
from train_v20_export import Aoi64V20Pol, export_v20_q115_bin, evaluate_v20


def load_extra_v5_list(paths: list[str], device, masks):
    dt = np.dtype([
        ("P", "<u8"), ("O", "<u8"), ("move", "i1"), ("val", "i1"),
        ("empties", "u1"), ("game_res", "i1"), ("num_legal", "u1"), ("flags", "u1"), ("gid", "<u2"),
    ])
    arrs = []
    for p in paths:
        if p and os.path.isfile(p):
            a = np.fromfile(p, dtype=dt)
            arrs.append(a)
            print(f"[V21 Extra] Loaded {len(a):,} recs from {p}", flush=True)
    if not arrs:
        return None
    raw_ex_np = np.concatenate(arrs, axis=0)
    is_off = (raw_ex_np["flags"] & 8) != 0
    v_eval = raw_ex_np["val"].astype(np.float32)
    v_res  = raw_ex_np["game_res"].astype(np.float32)
    # Exact l=14 minimax eval (0.75) + exact game outcome (0.25) -> ultra-low-variance minimax target!
    y_ex = np.where(is_off, 0.85 * v_eval + 0.15 * v_res, 0.75 * v_eval + 0.25 * v_res).astype(np.float32)
    raw_ex = {
        "P": torch.from_numpy(raw_ex_np["P"].view(np.int64).copy()),
        "O": torch.from_numpy(raw_ex_np["O"].view(np.int64).copy()),
        "move": torch.from_numpy(raw_ex_np["move"].astype(np.int64)),
        "value": torch.from_numpy(y_ex),
        "empties": torch.from_numpy(raw_ex_np["empties"].astype(np.float32)),
    }
    ex = prep_gpu_v4(raw_ex, device, masks)
    ex["is_off"] = torch.from_numpy(is_off).to(device)
    # Extra emphasis on emp=23..38 (core/late midgame) & 47+ openings!
    eem = ex["empties"]
    ew = torch.ones_like(eem)
    ew = torch.where((eem >= 23.0) & (eem <= 38.0), torch.full_like(ew, 1.25), ew)
    ew = torch.where(eem >= 47.0, torch.full_like(ew, 1.15), ew)
    ex["w_ex"] = ew
    print(f"[V21 Extra Total] {ex['N']:,} unique 0-overlap l=14/l=12 recs (onpol={int((~is_off).sum()):,}, offpol={int(is_off.sum()):,})", flush=True)
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=str, default="results/v9_p2/v9_train.v6train")
    ap.add_argument("--extra-corpora", type=str,
                    default="results/v9_p2/corpus_v19_l16_mid.bin,results/v9_p2/corpus_v21_l14_mid.bin")
    ap.add_argument("--out-bin", type=str, required=True)
    ap.add_argument("--out-pt", type=str, default="")
    ap.add_argument("--epochs", type=int, default=84)
    ap.add_argument("--qat-start", type=int, default=66)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--bs-extra", type=int, default=1536)
    ap.add_argument("--w-extra", type=float, default=0.95)
    ap.add_argument("--pol-extra-w", type=float, default=0.30)
    ap.add_argument("--pol-v9-mult", type=float, default=1.18)
    ap.add_argument("--denoise-legacy", type=float, default=0.65)
    ap.add_argument("--lr", type=float, default=9.5e-3)
    ap.add_argument("--pat-wd", type=float, default=4.0e-3)
    ap.add_argument("--oth-wd", type=float, default=1.8e-4)
    ap.add_argument("--end-downw", type=float, default=0.75)
    ap.add_argument("--mid-upw", type=float, default=1.40)
    ap.add_argument("--eg-weight", type=float, default=0.16)
    ap.add_argument("--ema-decay", type=float, default=0.9968)
    ap.add_argument("--swa-last", type=int, default=8)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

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

    em_all = tr["empties"]
    # Denoise legacy non-deep v9_train value labels in emp=23..38 now that ~200K clean l=14 boards cover them!
    if args.denoise_legacy < 1.0:
        leg_mid = (~tr["is_deep"]) & (~tr["is_d10_sq"]) & (~tr["is_d9_sq"]) & (em_all >= 23.0) & (em_all <= 38.0)
        tr["w_val"] = torch.where(leg_mid, tr["w_val"] * args.denoise_legacy, tr["w_val"])
    m_e1 = em_all <= 14.0
    m_e2 = (em_all > 14.0) & (em_all <= 18.0)
    tr["w_val"] = torch.where(m_e1, tr["w_val"] * args.end_downw, tr["w_val"])
    tr["w_pol"] = torch.where(m_e1, tr["w_pol"] * args.end_downw, tr["w_pol"])
    tr["w_val"] = torch.where(m_e2, tr["w_val"] * (0.5 * (1.0 + args.end_downw)), tr["w_val"])
    tr["w_pol"] = torch.where(m_e2, tr["w_pol"] * (0.5 * (1.0 + args.end_downw)), tr["w_pol"])
    m_mid = em_all >= 23.0
    tr["w_val"] = torch.where(m_mid, tr["w_val"] * args.mid_upw, tr["w_val"])
    tr["w_pol"] = torch.where(m_mid, tr["w_pol"] * (0.60 + 0.40 * args.mid_upw), tr["w_pol"])

    extra_paths = [p.strip() for p in args.extra_corpora.split(",") if p.strip()]
    ex = load_extra_v5_list(extra_paths, device, masks)

    raw_v18 = load_corpus("data/val_d18.bin")
    va18 = prep_gpu_v4(raw_v18, device, masks)
    print(f"[V21-5Fam-Pol Train] Loaded {N_all:,} v9_train recs in {time.time()-t0:.1f}s", flush=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = Aoi64V20Pol().to(device)
    nb, nsc, _ = model.q115_byte_size()
    assert nb == 64832 and nb <= 65331 and nsc == 70

    model.eval()
    with torch.no_grad():
        pl0 = va18["planes"][:16].float(); gl0 = va18["glob"][:16]; em0 = va18["empties"][:16]
        v0, w0, p0, _ = model(pl0, gl0, em0, qat=True)
        dv = dw = dp = 0.0
        for sy in range(1, 8):
            vs, ws, ps, _ = model(apply_d4(pl0, sy), gl0, em0, qat=True)
            ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
            dv = max(dv, float((v0 - vs).abs().max()))
            dw = max(dw, float((w0 - ws).abs().max()))
            dp = max(dp, float((p0 - ps_inv).abs().max()))
        assert dv < 1e-3 and dw < 1e-3 and dp < 1e-3, f"D4 FAIL dv={dv} dw={dw} dp={dp}"
    print(f"=== [Aoi-64 V21-5Fam-Pol ('OX20')] bytes={nb:,} B ({nb/1024:.3f} KB <= 63.80 KB, {nsc}/80 scales) | "
          f"D4 dv={dv:.1e} dp={dp:.1e} | ep={args.epochs} (QAT>={args.qat_start}) extra={ex['N'] if ex else 0:,} ===", flush=True)

    ema_model = copy.deepcopy(model)
    train_fn = torch.compile(model)
    qat_zero = torch.tensor(0.0, device=device, dtype=torch.float32)
    qat_one  = torch.tensor(1.0, device=device, dtype=torch.float32)

    pat_params = [p for n, p in model.named_parameters() if n.startswith("pat_")]
    oth_params = [p for n, p in model.named_parameters() if not n.startswith("pat_")]
    opt = torch.optim.AdamW([
        {"params": oth_params, "lr": args.lr, "weight_decay": args.oth_wd},
        {"params": pat_params, "lr": args.lr * 1.25, "weight_decay": args.pat_wd},
    ], betas=(0.9, 0.98))

    spe = max(1, N_all // args.bs)
    n_drop = spe * args.bs
    total_steps = args.epochs * spe
    min_lr = 6.0e-5

    def lr_lam(step):
        w = min(350, max(30, total_steps // 16))
        if step < w:
            return float(step + 1) / w
        prog = (step - w) / max(1, total_steps - w)
        return (min_lr / args.lr) + (1.0 - min_lr / args.lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)
    T_kl = 1.25; T_kl2 = T_kl * T_kl
    best_sel = 1e9; best_state = None; best_ep = 0; gstep = 0
    swa_sum = None; swa_cnt = 0
    t_loop = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        uq = qat_one if (ep >= args.qat_start) else qat_zero
        perm = torch.randperm(N_all, device=device)[:n_drop]

        for s in range(0, n_drop, args.bs):
            idx = perm[s:s + args.bs]
            pl = tr["planes"][idx].float(); gl = tr["glob"][idx]; em = tr["empties"][idx]
            mv = tr["move"][idx]; yv = tr["value"][idx]
            w_val = tr["w_val"][idx]; w_pol = tr["w_pol"][idx]
            is_d10 = tr["is_d10_sq"][idx]; is_d9 = tr["is_d9_sq"][idx]
            is_deep = tr["is_deep"][idx]; eg_ok = tr["eg_ok"][idx]
            q_mat = tr["q_soft"][idx].float(); tv = tr["t_val"][idx].float()
            tw = tr["t_win"][idx].float(); tp = tr["t_pol"][idx].float()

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

            Bp = pl.shape[0]
            if ex is not None:
                e_idx = torch.randint(0, ex["N"], (args.bs_extra,), device=device)
                epl = ex["planes"][e_idx].float(); egl = ex["glob"][e_idx]; eem = ex["empties"][e_idx]
                eyv = ex["value"][e_idx]; emv = ex["move"][e_idx]; ew = ex["w_ex"][e_idx]
                esym = torch.randint(0, 8, (epl.shape[0],), device=device)
                er, ec = emv // 8, emv % 8
                emt, emvf, emh = (esym & 4) != 0, (esym & 2) != 0, (esym & 1) != 0
                epl = torch.where(emt[:, None, None, None], epl.transpose(2, 3), epl)
                er, ec = torch.where(emt, ec, er), torch.where(emt, er, ec)
                epl = torch.where(emvf[:, None, None, None], epl.flip(2), epl)
                er = torch.where(emvf, 7 - er, er)
                epl = torch.where(emh[:, None, None, None], epl.flip(3), epl)
                ec = torch.where(emh, 7 - ec, ec)
                emv_aug = er * 8 + ec

                pl_cat = torch.cat([pl, epl], dim=0)
                gl_cat = torch.cat([gl, egl], dim=0)
                em_cat = torch.cat([em, eem], dim=0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pv_all, wl_all, pol_all, peg_all = train_fn(pl_cat, gl_cat, em_cat, qat=uq)
                pred_v, win_l, pol_l, pred_eg = pv_all[:Bp].float(), wl_all[:Bp].float(), pol_all[:Bp].float(), peg_all[:Bp].float()
                epv, ewl, epol, epeg = pv_all[Bp:].float(), wl_all[Bp:].float(), pol_all[Bp:].float(), peg_all[Bp:].float()
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred_v, win_l, pol_l, pred_eg = train_fn(pl, gl, em, qat=uq)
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
            reg_loss = (F.smooth_l1_loss(pol_l - pol_opt, tgt_reg, beta=1.0, reduction="none") * q_valid.float()).sum(dim=1) / q_valid.float().sum(dim=1).clamp_min(1.0)

            ce_raw = F.cross_entropy(ml, mv_aug, reduction="none")
            mean_log_p = (log_p_s1 * legal_m.float()).sum(dim=1) / legal_m.float().sum(dim=1).clamp_min(1.0)
            ce_ls05 = 0.95 * ce_raw - 0.05 * mean_log_p

            f_d10 = is_d10.float(); f_d9 = is_d9.float(); f_non = (1.0 - f_d10 - f_d9).clamp_min(0.0)
            pol_per_b = (
                f_d10 * (0.65 * kl_sq18 + 0.25 * reg_loss + 0.95 * kl_kd)
                + f_d9 * (0.15 * kl_sq20 + 1.05 * kl_kd)
                + f_non * (1.05 * kl_kd)
                + is_deep.float() * (0.35 * ce_ls05)
            )
            loss = loss_v + loss_kd_v + 1.20 * loss_w + loss_kd_w + args.pol_v9_mult * (pol_per_b * w_pol).mean() + args.eg_weight * loss_eg

            if ex is not None:
                ey_win = torch.where(eyv > 0, torch.ones_like(eyv), torch.where(eyv < 0, torch.zeros_like(eyv), torch.full_like(eyv, 0.5)))
                eloss_v = (F.smooth_l1_loss(epv, eyv, beta=1.5, reduction="none") * ew).mean()
                eloss_w = (F.binary_cross_entropy_with_logits(ewl, ey_win, reduction="none") * ew).mean()
                eleg_m = epl[:, 3].reshape(-1, 64) > 0.5
                eml = epol.masked_fill(~eleg_m, -1e9)
                elogp = F.log_softmax(eml, dim=1)
                ece_raw = F.cross_entropy(eml, emv_aug, reduction="none")
                emean_lp = (elogp * eleg_m.float()).sum(dim=1) / eleg_m.float().sum(dim=1).clamp_min(1.0)
                eloss_p = ((0.90 * ece_raw - 0.10 * emean_lp) * ew).mean()
                eeg_m = ((eem >= 10.0) & (eem <= 26.0)).float()
                eloss_eg = (F.smooth_l1_loss(epeg, eyv, beta=2.0, reduction="none") * eeg_m).sum() / (eeg_m.sum() + 1e-6)
                loss = loss + args.w_extra * (eloss_v + 1.20 * eloss_w + args.pol_extra_w * eloss_p + args.eg_weight * eloss_eg)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            gstep += 1

            ema_d = min(args.ema_decay, (1.0 + gstep) / (10.0 + gstep))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_d).add_(pm.data, alpha=1.0 - ema_d)

        if args.swa_last > 0 and ep > args.epochs - args.swa_last:
            if swa_sum is None:
                swa_sum = {k: v.detach().float().clone() for k, v in ema_model.state_dict().items()}
            else:
                for k, v in ema_model.state_dict().items():
                    swa_sum[k].add_(v.detach().float())
            swa_cnt += 1

        if ep in (1, 15, 30, 48, args.qat_start) or (ep >= args.qat_start + 2 and (ep % 3 == 0 or ep == args.epochs)):
            ev = evaluate_v20(ema_model, va18, val500, qat=True)
            mark = ""
            if ep >= args.qat_start + 2 and ev["comp_v20"] < best_sel:
                best_sel = ev["comp_v20"]; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(f"  [V21] ep={ep:2d} ({(time.time()-t_loop)/60:.2f}m) | MAE23={ev['mae23']:.3f} "
                  f"[47+:{ev['mae_op']:.3f} 39-46:{ev['mae_em']:.3f} 33-38:{ev['mae_cm']:.3f} 28-32:{ev['mae_lm']:.3f} 23-27:{ev['mae_pe']:.3f}] | "
                  f"MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} | Win23={ev['win23']:.2f}% T1_23={ev['t1_23']:.2f}% | "
                  f"SQ: T1R={ev['t1r']:.3f} Exp={ev['exp']:.3f} Opt={ev['opt']:.1f}% | c20={ev['comp_v20']:.4f}{mark}", flush=True)

    train_min = (time.time() - t_loop) / 60.0
    if best_state is not None:
        ema_model.load_state_dict(best_state)
    if swa_sum is not None and swa_cnt >= 2:
        swa_state = {k: (v / float(swa_cnt)).to(ema_model.state_dict()[k].dtype) for k, v in swa_sum.items()}
        ema_model.load_state_dict(swa_state)
        ev_swa = evaluate_v20(ema_model, va18, val500, qat=True)
        print(f"  [V21 Tail-SWA ({swa_cnt} snaps)] MAE23={ev_swa['mae23']:.3f} MID={ev_swa['mid_r']:.3f} LA={ev_swa['la_r']:.3f} Win23={ev_swa['win23']:.2f}% T1_23={ev_swa['t1_23']:.2f}% c20={ev_swa['comp_v20']:.4f} (vs best={best_sel:.4f})", flush=True)
        if ev_swa["comp_v20"] >= best_sel and best_state is not None:
            ema_model.load_state_dict(best_state)

    ev_q = evaluate_v20(ema_model, va18, val500, qat=True)
    ev_f = evaluate_v20(ema_model, va18, val500, qat=False)
    sz = export_v20_q115_bin(ema_model, args.out_bin)
    (w24_5, r5_all, r5_18, r5_22), (w20_3, r3_all, r3_18, r3_22), n_ols = fit_ols_v19(ema_model, recs, va18, raw_v18, device, masks)
    if args.out_pt:
        torch.save({"model": ema_model.state_dict(), "ev_q": ev_q, "ols5": w24_5, "ols3": w20_3, "best_ep": best_ep}, args.out_pt)

    print(f"\n=== [V21-5Fam-Pol COMPLETE ({sz:,} B = {sz/1024:.3f} KB, {train_min:.2f}m, best_ep={best_ep})] ===", flush=True)
    print(f"  Exported: {args.out_bin}", flush=True)
    print(f"  val_d18 (Q1.15, emp>=23): MAE23={ev_q['mae23']:.3f} [47+:{ev_q['mae_op']:.3f}({ev_q['sv_op']:.1f}%) 39-46:{ev_q['mae_em']:.3f}({ev_q['sv_em']:.1f}%) "
          f"33-38:{ev_q['mae_cm']:.3f}({ev_q['sv_cm']:.1f}%) 28-32:{ev_q['mae_lm']:.3f}({ev_q['sv_lm']:.1f}%) 23-27:{ev_q['mae_pe']:.3f}({ev_q['sv_pe']:.1f}%)]", flush=True)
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
