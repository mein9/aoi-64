#!/usr/bin/env python3
"""
H22.2 Decoupled Value/Policy Supervision + ~300K Hybrid-Depth Soft-Q Training:
  - ZERO Value Overwrite: keeps 100% of d18/d20/h13_d16 exact high-depth value, move, w_val (3.0/4.5/2.5),
    attaching D4-aligned q_soft[8,8] from H21+H22 (~180K matched GM boards + ~123K fresh on-policy Soft-Q boards).
  - Decoupled w_val vs w_pol: pure on-policy d9/d10 boards get w_val=0.70 (t_val_w=0.35, excluded from aux_eg
    for emp>=19 & excluded from 2-Bucket OLS), while ALL ~300K Soft-Q boards get full w_pol=3.5!
  - Kills 1-Hot Over-Sharpening:
      * Stage 1 Oracle-Big-SoftQ-v2 (45ep): 1-hot policy weight cut to 0.20 * CE(label_smoothing=0.08) (>85% Soft-Q grad!)
      * 4x D4-TTA Oracle teacher cache across all ~940K boards
      * Stage 2 V5-D-SoftQ-v2 (95ep, 64,000 B OX5D, ZERO kernel rewrite!, aux_eg=0.06, T_kl=1.0):
          - Soft-Q boards: 0.90*kl_softq + 0.35*reg_loss + 0.40*kl_kd
          - 1-hot boards:  0.10*ce_1hot  + 1.00*kl_kd
      * Fits exact 2-Bucket 7-Fam+st2d OLS strictly on d18+d20+h13_d16!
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

import generate_corpus_d18 as g18
from train_v2 import load_corpus
from train_v3 import build_extra_global_masks
from train_v4 import prep_gpu_v4
from train_v5_axial import OthelloSuperAxialV5, evaluate_ax5, fit_ols_endgame_weights_ax5
from screen_h12 import OthelloH12Net, evaluate_h12
from train_h13 import build_oracle_teacher_cache, fit_v5d_2bucket_ols
from train_h21_softq import load_softq_corpus, VAL500_NPZ


def find_d4_sym(p_src: int, o_src: int, p_dst: int, o_dst: int) -> int:
    if p_src == p_dst and o_src == o_dst:
        return 0
    p0, o0 = p_src, o_src
    cands = (
        (p0, o0),
        (g18.flip_h(p0), g18.flip_h(o0)),
        (g18.flip_v(p0), g18.flip_v(o0)),
        (g18.flip_h(g18.flip_v(p0)), g18.flip_h(g18.flip_v(o0))),
    )
    for s in range(1, 4):
        if cands[s][0] == p_dst and cands[s][1] == o_dst:
            return s
    p4, o4 = g18.flip_diag_a1h8(p0), g18.flip_diag_a1h8(o0)
    cands4 = (
        (p4, o4),
        (g18.flip_h(p4), g18.flip_h(o4)),
        (g18.flip_v(p4), g18.flip_v(o4)),
        (g18.flip_h(g18.flip_v(p4)), g18.flip_h(g18.flip_v(o4))),
    )
    for s in range(4):
        if cands4[s][0] == p_dst and cands4[s][1] == o_dst:
            return 4 + s
    return -1


def apply_d4_np8x8(q8: np.ndarray, sym: int) -> np.ndarray:
    out = q8
    if sym & 4: out = out.T
    if sym & 2: out = out[::-1, :]
    if sym & 1: out = out[:, ::-1]
    return np.ascontiguousarray(out)


@torch.no_grad()
def evaluate_full_h22(model, va18, val500, is_ax5=False, qat=True, label=""):
    model.eval()
    device = va18["planes"].device
    N = va18["N"]
    pvs, pws, pps = [], [], []
    for s in range(0, N, 4096):
        e = min(N, s + 4096)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(va18["planes"][s:e].float(), va18["glob"][s:e], va18["empties"][s:e], qat=qat)
        pvs.append(out[0].float().cpu())
        pws.append(out[1].float().cpu())
        pps.append(out[2].float().cpu())
    pv = torch.cat(pvs); pw = torch.cat(pws); pp = torch.cat(pps)
    yv = va18["value"].cpu(); em = va18["empties"].cpu(); mv = va18["move"].cpu()
    lm = (va18["planes"][:, 3].reshape(N, 64).cpu() > 0.5)
    ae = (pv - yv).abs()
    def rm(mask): return float(torch.sqrt((ae[mask] ** 2).mean()).item())
    m_open = em >= 47; m_mid = (em >= 23) & (em <= 46); m_late = (em >= 15) & (em <= 22); m_end = em <= 14; m_cl = yv.abs() <= 12
    ml = pp.masked_fill(~lm, -1e9)
    ce = float(F.cross_entropy(ml, mv).item())
    t1 = float((ml.argmax(1) == mv).float().mean().item() * 100.0)
    t3 = float((ml.topk(3, 1).indices == mv.unsqueeze(1)).any(1).float().mean().item() * 100.0)
    nz = yv != 0
    wacc = float(((pw[nz] > 0) == (yv[nz] > 0)).float().mean().item() * 100.0)
    abs_w = float(pw.abs().mean().item())

    # SoftQ500 at T=1.0, 1.2, 1.3
    idx = val500["idx"]; Q16 = val500["q_d16"]; ems = val500["emp"]
    pp5 = pp[idx].numpy(); legal = (Q16 > -100); qf = Q16.astype(np.float32)
    qmax = np.where(legal, qf, -1e9).max(1); reg = np.where(legal, qmax[:, None] - qf, 0.0)
    t_sh = np.where(legal, (qf - qmax[:, None]) / 2.0, -1e9)
    tex = np.where(legal, np.exp(np.clip(t_sh, -50, 0)), 0.0)
    pt_ = tex / np.maximum(1e-12, tex.sum(1, keepdims=True))
    mm = (ems >= 23) & (ems <= 46); ml_ = (ems >= 15) & (ems <= 22)

    sq_res = {}
    for T in (1.0, 1.2, 1.3):
        sm = np.where(legal, pp5 / T, -1e9)
        top1_reg = reg[np.arange(len(Q16)), sm.argmax(1)]
        s_sh = sm - sm.max(1, keepdims=True)
        ex = np.where(legal, np.exp(np.clip(s_sh, -50, 0)), 0.0)
        p = ex / np.maximum(1e-12, ex.sum(1, keepdims=True))
        exp_reg = (p * reg).sum(1)
        kl = np.where(legal & (pt_ > 1e-9), pt_ * (np.log(np.maximum(1e-9, pt_)) - np.log(np.maximum(1e-9, p))), 0.0).sum(1)
        sq_res[T] = {
            "top1_reg": float(top1_reg.mean()), "mid_top1_reg": float(top1_reg[mm].mean()), "late_top1_reg": float(top1_reg[ml_].mean()),
            "exp_reg": float(exp_reg.mean()), "mid_exp_reg": float(exp_reg[mm].mean()), "late_exp_reg": float(exp_reg[ml_].mean()),
            "opt_pct": float((top1_reg == 0).mean() * 100.0), "kl2": float(kl.mean()),
        }

    res = {
        "all": rm(torch.ones_like(m_open)), "open": rm(m_open), "mid": rm(m_mid), "late": rm(m_late), "end": rm(m_end),
        "close": rm(m_cl), "late_cl": rm(m_late & m_cl), "win": wacc, "abs_w": abs_w,
        "ce": ce, "top1": t1, "top3": t3, "softq500": sq_res,
    }
    if label:
        print(f"\n=== FULL EVAL: {label} ===", flush=True)
        print(f"  val_d18: ALL={res['all']:.3f} OPEN={res['open']:.3f} MID={res['mid']:.3f} LATE={res['late']:.3f} END={res['end']:.3f} | "
              f"Close={res['close']:.3f} LATE_Cl={res['late_cl']:.3f} | Win={res['win']:.2f}% |W|={res['abs_w']:.2f} | CE={res['ce']:.3f} Top1={res['top1']:.2f}% Top3={res['top3']:.2f}%", flush=True)
        for T in (1.0, 1.2, 1.3):
            r = sq_res[T]
            print(f"  SoftQ500 T={T:.1f}: Top1Reg={r['top1_reg']:.3f}d (MID={r['mid_top1_reg']:.3f}d LATE={r['late_top1_reg']:.3f}d) | "
                  f"ExpReg={r['exp_reg']:.3f}d (MID={r['mid_exp_reg']:.3f}d LATE={r['late_exp_reg']:.3f}d) | Opt={r['opt_pct']:.1f}% | KL2={r['kl2']:.3f}", flush=True)
    return res


def train_h22_model(name, model, tr, va18, va12, val500, epochs, bs, lr, is_oracle, t_cache, aux_eg_lam, is_ax5=False):
    device = tr["planes"].device
    nbytes = model.q115_byte_size() if hasattr(model, "q115_byte_size") else 64000
    print(f"\n=== [H22.2:{name}] epochs={epochs} lr={lr} qat={not is_oracle} kd={t_cache is not None} bytes={nbytes:,} ({nbytes/1024:.2f} KB) ===", flush=True)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    train_fn = torch.compile(model)

    pat_params = [p for n, p in model.named_parameters() if n.startswith("pat_")]
    oth_params = [p for n, p in model.named_parameters() if not n.startswith("pat_")]
    groups = [{"params": oth_params, "lr": lr, "weight_decay": 3.0e-4 if is_oracle else 2.0e-4}]
    if pat_params:
        groups.append({"params": pat_params, "lr": lr * 1.25, "weight_decay": 4.0e-3})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98))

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

        for start in range(0, n_drop, bs):
            idx = perm[start:start + bs]
            pl = tr["planes"][idx].float()
            gl = tr["glob"][idx]
            em = tr["empties"][idx]
            mv = tr["move"][idx]
            yv = tr["value"][idx]
            w_val = tr["w_val"][idx]
            w_pol = tr["w_pol"][idx]
            has_sq = tr["has_softq"][idx]
            eg_ok = tr["eg_ok"][idx]
            q_mat = tr["q_soft"][idx].float()

            # D4 symmetry augmentation across planes, move, q_soft (and teacher policy below)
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

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = train_fn(pl, gl, em, qat=use_qat)
            if is_ax5:
                pred_v, win_l, pol_l, pred_eg = out[0].float(), out[1].float(), out[2].float(), out[3].float()
            else:
                pred_v, win_l, pol_l = out[0].float(), out[1].float(), out[2].float()
                pred_eg = None

            # DECOUPLED Value & Win losses (strictly weighted by w_val: high-depth d18/d20/h13 protected!)
            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * w_val).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * w_val).mean()

            legal_m = pl[:, 3].reshape(-1, 64) > 0.5
            ml = pol_l.masked_fill(~legal_m, -1e9)
            log_p_s1 = F.log_softmax(ml, dim=1)

            # Label-smoothed 1-hot CE strictly over LEGAL moves (eps=0.08 in Stage 1 to prevent over-sharpening!)
            ce_1hot_raw = F.cross_entropy(ml, mv_aug, reduction="none")
            if is_oracle:
                n_leg_all = legal_m.float().sum(dim=1).clamp_min(1.0)
                mean_log_p = (log_p_s1 * legal_m.float()).sum(dim=1) / n_leg_all
                ce_1hot_s = 0.92 * ce_1hot_raw - 0.08 * mean_log_p
            else:
                ce_1hot_s = ce_1hot_raw

            # Dense Soft-Q Policy KL (tau=2.0) + Per-Move Q-Regret SmoothL1 on has_sq boards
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
                # Stage 2 V5-D-SoftQ-v2 with T_kl = 1.0 (preserving exact tau=2.0 Soft-Q calibration!)
                t_val, t_win, t_pol = t_cache
                tv, tw, tp = t_val[idx].float(), t_win[idx].float(), t_pol[idx].float()
                tp = torch.where(mt[:, None, None], tp.transpose(1, 2), tp)
                tp = torch.where(mv_f[:, None, None], tp.flip(1), tp)
                tp = torch.where(mh[:, None, None], tp.flip(2), tp)
                tp_m = tp.reshape(-1, 64).masked_fill(~legal_m, -1e9)

                loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * w_val * tr["t_val_w"][idx]).mean()
                loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * w_val * 0.20).mean()

                p_t = F.softmax(tp_m, dim=1)
                kl_kd = torch.where(legal_m, p_t * (torch.log(p_t.clamp_min(1e-8)) - log_p_s1), torch.zeros_like(p_t)).sum(dim=1)

                pol_per_b = sq_f * (0.90 * kl_softq + 0.35 * reg_loss + 0.40 * kl_kd) + (1.0 - sq_f) * (0.10 * ce_1hot_s + 1.00 * kl_kd)
                loss_p = (pol_per_b * w_pol).mean()
                loss = loss_v + loss_kd_v + 1.15 * loss_w + loss_kd_w + loss_p
            else:
                # Stage 1 Oracle-Big-SoftQ-v2: >85% Soft-Q policy gradient!
                pol_per_b = sq_f * (1.05 * kl_softq + 0.35 * reg_loss) + (1.0 - sq_f) * (0.20 * ce_1hot_s)
                loss_p = (pol_per_b * w_pol).mean()
                loss = loss_v + 1.15 * loss_w + loss_p

            if aux_eg_lam > 0.0 and pred_eg is not None:
                eg_m = ((em >= 10.0) & (em <= 26.0) & eg_ok).float()
                loss_eg = (F.smooth_l1_loss(pred_eg, yv, beta=2.0, reduction="none") * w_val * eg_m).sum() / (eg_m.sum() + 1e-6)
                loss = loss + aux_eg_lam * loss_eg

            opt.zero_grad(set_to_none=True)
            loss.backward()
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
            print(f"  ep={epoch:3d} ({(time.time()-t_loop)/60:.2f}m) | val_d18: ALL={ev['all']:.3f} MID={ev['mid']:.3f} LATE={ev['late']:.3f} Win={ev['win']:.2f}% Top1={ev['top1']:.2f}% | "
                  f"SoftQ500@1.0: Top1Reg={r1['top1_reg']:.3f}d ExpReg={r1['exp_reg']:.3f}d Opt={r1['opt_pct']:.1f}% KL2={r1['kl2']:.3f}{mark}", flush=True)

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ev18 = evaluate_full_h22(ema_model, va18, val500, is_ax5=is_ax5, qat=(not is_oracle), label=name)
    m12 = evaluate_ax5(ema_model, va12) if is_ax5 else evaluate_h12(ema_model, va12, qat=(not is_oracle))
    t_min = (time.time() - t_loop) / 60.0
    print(f"[SUMMARY:{name}] train={t_min:.2f}m | bytes={nbytes:,} ({nbytes/1024:.2f}KB) | val_d12: RMSE={m12['rmse']:.3f} Top1={m12['pol_top1']:.2f}%", flush=True)
    return ema_model, ev18, m12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h21-data", type=str, default="data/corpus_v5_h21_softq.bin")
    ap.add_argument("--h22-data", type=str, default="data/corpus_v5_h22_softq2.bin")
    ap.add_argument("--out-dir", type=str, default="artifacts/v5")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--oracle-epochs", type=int, default=45)
    ap.add_argument("--student-epochs", type=int, default=95)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    masks = build_extra_global_masks(device)
    val500 = dict(np.load(VAL500_NPZ))

    # 1. Load H21 + H22 Soft-Q corpora and index by D4-canonical key (preferring d10 over d9 if ever duplicated)
    raw_h21 = load_softq_corpus(args.h21_data)
    raw_h22 = load_softq_corpus(args.h22_data)

    sq_map = {}  # canon_key -> (p_sq, o_sq, q_8x8_np, move, value, empties, flags)
    for src_name, r_sq in [("h21", raw_h21), ("h22", raw_h22)]:
        Ps = r_sq["P"].numpy().view(np.uint64)
        Os = r_sq["O"].numpy().view(np.uint64)
        Qs = r_sq["q"].numpy()
        Ms = r_sq["move"].numpy()
        Vs = r_sq["value"].numpy()
        Es = r_sq["empties"].numpy()
        Fs = r_sq["flags"].numpy()
        for i in range(len(Ps)):
            p, o = int(Ps[i]), int(Os[i])
            k = g18.d4_canonical(p, o)
            if k not in sq_map:
                sq_map[k] = [p, o, Qs[i], int(Ms[i]), float(Vs[i]), float(Es[i]), int(Fs[i]), False]
    print(f"[H22.2] Indexed {len(sq_map):,} unique Soft-Q boards (H21={len(raw_h21['P']):,}, H22={len(raw_h22['P']):,}) in {time.time()-t0:.1f}s", flush=True)

    # 2. Load ALL H13 base corpora UNTOUCHED (ZERO value overwrite!) and attach D4-aligned q_soft wherever matched!
    raw_d12 = load_corpus("data/corpus_d12.bin")
    raw_d18 = load_corpus("data/corpus_d18.bin")
    raw_d20 = load_corpus("data/corpus_d20.bin")
    raw_h13 = load_corpus("data/corpus_v5_h13_d16.bin")
    raw_v12 = load_corpus("data/val_corpus.bin")
    raw_v18 = load_corpus("data/val_d18.bin")

    def attach_softq_to_base(raw_base, tag):
        P_u = raw_base["P"].numpy().view(np.uint64)
        O_u = raw_base["O"].numpy().view(np.uint64)
        N = len(P_u)
        q_out = np.full((N, 8, 8), -128, dtype=np.int8)
        has_out = np.zeros(N, dtype=bool)
        matched = 0
        for i in range(N):
            p, o = int(P_u[i]), int(O_u[i])
            k = g18.d4_canonical(p, o)
            ent = sq_map.get(k)
            if ent is not None:
                sym = find_d4_sym(ent[0], ent[1], p, o)
                assert sym >= 0, f"D4 sym not found for {tag}[{i}]"
                q_out[i] = apply_d4_np8x8(ent[2], sym)
                has_out[i] = True
                ent[7] = True
                matched += 1
        print(f"  [ATTACH {tag:4s}] total={N:7,d} | matched_SoftQ={matched:7,d} ({100.0*matched/N:.1f}%) — KEPT exact {tag} value/move!", flush=True)
        return torch.from_numpy(q_out), torch.from_numpy(has_out)

    q_d12, h_d12 = attach_softq_to_base(raw_d12, "d12")
    q_d18, h_d18 = attach_softq_to_base(raw_d18, "d18")
    q_d20, h_d20 = attach_softq_to_base(raw_d20, "d20")
    q_h13, h_h13 = attach_softq_to_base(raw_h13, "h13")

    # 3. Collect remaining unmatched Soft-Q boards (pure fresh on-policy V5-D-DataPlus & V5-D-SoftQ!)
    rem_P, rem_O, rem_M, rem_V, rem_E, rem_Q = [], [], [], [], [], []
    for ent in sq_map.values():
        if not ent[7]:
            rem_P.append(ent[0]); rem_O.append(ent[1]); rem_Q.append(ent[2])
            rem_M.append(ent[3]); rem_V.append(ent[4]); rem_E.append(ent[5])
    raw_onpol = {
        "P": torch.from_numpy(np.array(rem_P, dtype=np.uint64).view(np.int64)),
        "O": torch.from_numpy(np.array(rem_O, dtype=np.uint64).view(np.int64)),
        "move": torch.tensor(rem_M, dtype=torch.long),
        "value": torch.tensor(rem_V, dtype=torch.float32),
        "empties": torch.tensor(rem_E, dtype=torch.float32),
    }
    q_onpol = torch.from_numpy(np.stack(rem_Q, axis=0))  # [N_op, 8, 8] int8
    h_onpol = torch.ones(len(rem_P), dtype=torch.bool)
    print(f"  [ONPOL_SQ ] pure fresh on-policy Soft-Q boards={len(rem_P):,} (w_val=0.70, w_pol=3.50, excluded from aux_eg emp>=19 & OLS)", flush=True)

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

    # STRICT 100% legal-mask assertion after D4 alignment across ALL ~300K Soft-Q boards!
    lm_sq = (pl_all[has_sq, 3] > 0.5)
    assert torch.equal(lm_sq, q_all[has_sq] > -100), "FATAL: D4-aligned Soft-Q legal mask mismatch!"

    emp_all = torch.cat([d12["empties"], d18["empties"], d20["empties"], h13["empties"], opd["empties"]], dim=0)
    late_mid_boost = torch.where((emp_all >= 16.0) & (emp_all <= 30.0), 1.35, 1.0)

    # Decoupled w_val vs w_pol!
    base_w_val = torch.cat([
        torch.full((d12["N"],), 1.0, device=device),
        torch.full((d18["N"],), 3.0, device=device),
        torch.full((d20["N"],), 4.5, device=device),
        torch.full((h13["N"],), 2.5, device=device),
        torch.full((opd["N"],), 0.70, device=device),
    ], dim=0)
    base_w_pol = torch.where(has_sq, torch.full_like(base_w_val, 3.5), torch.ones_like(base_w_val))

    # Exclude pure on-policy d9/d10 boards from aux_eg for emp >= 19!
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
        "w_val":   base_w_val * late_mid_boost,
        "w_pol":   base_w_pol * late_mid_boost,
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
    n_sq_tot = int(has_sq.sum().item())
    sq_grad_pct = 100.0 * (n_sq_tot * 3.5) / (n_sq_tot * 3.5 + (N_tot - n_sq_tot) * 0.20)
    print(f"[H22.2] Prepped decoupled corpus in {time.time()-t0:.1f}s: total={N_tot:,} | Soft-Q={n_sq_tot:,} ({100.0*n_sq_tot/N_tot:.1f}% boards, ~{sq_grad_pct:.1f}% Stage-1 pol grad!) | D4 legal-mask verify=100%", flush=True)

    # Stage 1: Oracle-Big-SoftQ-v2 (318 KB FP32)
    torch.manual_seed(2242); np.random.seed(2242)
    oracle = OthelloH12Net("oracle_big").to(device)
    oracle_ema, ev18_o, m12_o = train_h22_model(
        "oracle_big_h22_softq2", oracle, tr, va18, va12, val500,
        epochs=args.oracle_epochs, bs=args.batch_size, lr=4.0e-3,
        is_oracle=True, t_cache=None, aux_eg_lam=0.0, is_ax5=False,
    )
    torch.save(
        {"model": oracle_ema.state_dict(), "val_d18": ev18_o, "val_d12": m12_o},
        os.path.join(args.out_dir, "h22_oracle_big_softq2.pt"),
    )
    t_cache = build_oracle_teacher_cache(oracle_ema, tr, bs=args.batch_size, n_tta=4)
    del oracle, oracle_ema
    torch.cuda.empty_cache()

    # Stage 2: V5-D-SoftQ-v2 (64,000 B OX5D, ZERO kernel rewrite!)
    torch.manual_seed(2242); np.random.seed(2242)
    v5d = OthelloSuperAxialV5(arch="v5d").to(device)
    v5d_ema, ev18_d, m12_d = train_h22_model(
        "v5d_h22_softq2", v5d, tr, va18, va12, val500,
        epochs=args.student_epochs, bs=args.batch_size, lr=1.0e-2,
        is_oracle=False, t_cache=t_cache, aux_eg_lam=0.06, is_ax5=True,
    )
    # Header OLS strictly on high-depth base boards (excluding pure on-policy d9/d10!)
    tr_hdr_ols = {k: v[:-opd["N"]] for k, v in tr.items() if torch.is_tensor(v)}
    tr_hdr_ols["N"] = N_tot - opd["N"]
    ols_w = fit_ols_endgame_weights_ax5(v5d_ema, tr_hdr_ols)
    out_bin = os.path.join(args.out_dir, "v5d_h22_softq2_q115.bin")
    nbytes = v5d_ema.export_q115_bin(out_bin, ols_w=ols_w)
    torch.save(
        {"model": v5d_ema.state_dict(), "arch": "v5d", "ols_w": ols_w, "val_d18": ev18_d, "val_d12": m12_d},
        os.path.join(args.out_dir, "v5d_h22_softq2_q115.pt"),
    )
    print(f"[H22.2] Exported V5-D-SoftQ-v2 -> {out_bin} ({nbytes:,} B = {nbytes/1024:.3f} KB <= 63.80 KB)", flush=True)

    # Fit exact 2-Bucket 7-Fam+st2d OLS STRICTLY on d18 + d20 + h13_d16 -> val_d18!
    fit_v5d_2bucket_ols(v5d_ema, [raw_d18, raw_d20, raw_h13, raw_v18], device, masks)
    del v5d, v5d_ema, t_cache
    torch.cuda.empty_cache()
    print(f"[H22.2 ALL DONE] total_wall={(time.time()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
