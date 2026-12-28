#!/usr/bin/env python3
"""
H21.2 All-Legal-Moves Soft-Q & Per-Move Regret Supervision Training Pipeline:
  Stage 1: Train Oracle-Big-SoftQ (8-Block C=64 PW_H=128, 318KB FP32) on
           H13 base corpus (d12 + d18 + d20 + h13_d16, ZERO blowout h14_d16!)
           + H21 Soft-Q corpus (3.5x weight, Dense Soft-Q KL tau=2.0 + Per-Move Q-Regret SmoothL1).
           Cache 4x D4-TTA soft predictions (val, win, pol) across ALL ~890K boards!
  Stage 2: Train V5-D-SoftQ (64,000 B OX5D, ZERO kernel rewrite!) with:
           - True Soft-Q KL (tau=2.0) + Per-Move Q-Regret SmoothL1 on H21 Soft-Q boards
           - 4x D4-TTA Oracle-Big-SoftQ KD across all boards (propagating Soft-Q calibration to 1-hot boards!)
           - aux_eg_lam=0.06 for crisp 2-Bucket 7-Fam+st2d Endgame OLS!
           Export artifacts/v5/v5d_h21_softq_q115.bin & fit exact 2-Bucket OLS weights.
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

SOFTQ_STRUCT = struct.Struct("<QQbbBB64b")
assert SOFTQ_STRUCT.size == 84

VAL500_NPZ = os.environ.get("VAL500_NPZ", "data/val_d18_500_softq.npz")


def load_softq_corpus(path: str):
    raw_bytes = open(path, "rb").read()
    assert len(raw_bytes) % 84 == 0
    N = len(raw_bytes) // 84
    dt = np.dtype([
        ("P", "<u8"), ("O", "<u8"), ("move", "i1"), ("value", "i1"),
        ("empties", "u1"), ("flags", "u1"), ("q", "i1", (64,)),
    ])
    arr = np.frombuffer(raw_bytes, dtype=dt)
    # Match load_corpus() dict format for prep_gpu_v4(), plus dense q[N, 8, 8]
    raw = {
        "P": torch.from_numpy(arr["P"].copy().view(np.int64)),
        "O": torch.from_numpy(arr["O"].copy().view(np.int64)),
        "move": torch.from_numpy(arr["move"].astype(np.int64)),
        "value": torch.from_numpy(arr["value"].astype(np.float32)),
        "empties": torch.from_numpy(arr["empties"].astype(np.float32)),
        "flags": torch.from_numpy(arr["flags"].copy()),
        "q": torch.from_numpy(arr["q"].copy().reshape(N, 8, 8)),  # int8
    }
    return raw


def filter_out_keys(raw: dict, exclude_keys: set) -> dict:
    P_u = raw["P"].numpy().view(np.uint64)
    O_u = raw["O"].numpy().view(np.uint64)
    keep = [i for i in range(len(P_u)) if g18.d4_canonical(int(P_u[i]), int(O_u[i])) not in exclude_keys]
    idx = torch.tensor(keep, dtype=torch.long)
    return {k: v[idx] for k, v in raw.items()}


@torch.no_grad()
def evaluate_regret_500(model, va18, val500, is_ax5=False, qat=True):
    model.eval()
    device = va18["planes"].device
    idx_t = torch.from_numpy(val500["idx"]).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(va18["planes"][idx_t].float(), va18["glob"][idx_t], va18["empties"][idx_t], qat=qat)
    pp = out[2].float().cpu().numpy()
    Q16 = val500["q_d16"]
    emps = val500["emp"]

    legal = (Q16 > -100)
    qf = Q16.astype(np.float32)
    qmax = np.where(legal, qf, -1e9).max(axis=1)
    reg = np.where(legal, qmax[:, None] - qf, 0.0)

    sm = np.where(legal, pp, -1e9)
    top1 = sm.argmax(axis=1)
    top1_reg = reg[np.arange(len(Q16)), top1]
    opt = (top1_reg == 0.0)

    s_sh = sm - sm.max(axis=1, keepdims=True)
    ex = np.where(legal, np.exp(np.clip(s_sh, -50, 0)), 0.0)
    p = ex / np.maximum(1e-12, ex.sum(axis=1, keepdims=True))
    exp_reg = (p * reg).sum(axis=1)

    t_sh = np.where(legal, (qf - qmax[:, None]) / 2.0, -1e9)
    tex = np.where(legal, np.exp(np.clip(t_sh, -50, 0)), 0.0)
    pt = tex / np.maximum(1e-12, tex.sum(axis=1, keepdims=True))
    kl = np.where(legal & (pt > 1e-9), pt * (np.log(np.maximum(1e-9, pt)) - np.log(np.maximum(1e-9, p))), 0.0).sum(axis=1)

    m_mid  = (emps >= 23) & (emps <= 46)
    m_late = (emps >= 15) & (emps <= 22)
    return {
        "top1_reg": float(top1_reg.mean()),
        "exp_reg": float(exp_reg.mean()),
        "opt_pct": float(opt.mean() * 100.0),
        "kl2": float(kl.mean()),
        "mid_top1_reg": float(top1_reg[m_mid].mean()),
        "mid_exp_reg": float(exp_reg[m_mid].mean()),
        "late_top1_reg": float(top1_reg[m_late].mean()),
        "late_exp_reg": float(exp_reg[m_late].mean()),
    }


def train_softq_model(name, model, tr, va18, va12, val500, epochs, bs, lr, is_oracle, t_cache, aux_eg_lam, is_ax5=False):
    device = tr["planes"].device
    nbytes = model.q115_byte_size() if hasattr(model, "q115_byte_size") else 64000
    print(f"\n=== [H21.2:{name}] epochs={epochs} lr={lr} qat={not is_oracle} kd={t_cache is not None} bytes={nbytes:,} ({nbytes/1024:.2f} KB) ===", flush=True)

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
    T_kl = 1.25  # Preserves Soft-Q tau=2.0 calibration from Oracle-Big-SoftQ!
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
            ws = tr["weight"][idx]
            has_sq = tr["has_softq"][idx]        # [B] bool
            q_mat = tr["q_soft"][idx].float()    # [B, 8, 8]

            # Exact D4 symmetry augmentation across planes, move, q_soft (and teacher policy below)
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

            # Value & Win losses (proven H13 formulation)
            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * ws).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * ws).mean()

            legal_m = pl[:, 3].reshape(-1, 64) > 0.5
            ml = pol_l.masked_fill(~legal_m, -1e9)
            ce_1hot = F.cross_entropy(ml, mv_aug, reduction="none")

            # Dense Soft-Q Policy KL (tau=2.0) + Per-Move Q-Regret SmoothL1 on has_sq boards!
            q_valid = legal_m & (q_flat > -100.0) & has_sq.unsqueeze(1)
            q_max = q_flat.masked_fill(~q_valid, -1e9).amax(dim=1, keepdim=True)
            adv = (q_flat - q_max).masked_fill(~q_valid, 0.0)  # <= 0 on legal moves

            # Soft-Q target distribution tau=2.0 discs
            p_softq = F.softmax((adv / 2.0).masked_fill(~q_valid, -1e9), dim=1)
            log_p_s1 = F.log_softmax(ml, dim=1)
            kl_softq = torch.where(
                q_valid,
                p_softq * (torch.log(p_softq.clamp_min(1e-8)) - log_p_s1),
                torch.zeros_like(p_softq),
            ).sum(dim=1)

            # Per-move Q-regret calibration: (pol[m] - pol[m*]) vs clamp(q[m] - q_max, -16, 0) / 2.0
            opt_m = q_valid & (adv >= -1e-4)
            pol_opt = (pol_l * opt_m.float()).sum(dim=1, keepdim=True) / opt_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            tgt_reg = adv.clamp(-16.0, 0.0) * 0.5
            n_leg = q_valid.float().sum(dim=1).clamp_min(1.0)
            reg_loss = (F.smooth_l1_loss(pol_l - pol_opt, tgt_reg, beta=1.0, reduction="none") * q_valid.float()).sum(dim=1) / n_leg

            sq_f = has_sq.float()
            if t_cache is not None:
                t_val, t_win, t_pol = t_cache
                tv, tw, tp = t_val[idx].float(), t_win[idx].float(), t_pol[idx].float()
                tp = torch.where(mt[:, None, None], tp.transpose(1, 2), tp)
                tp = torch.where(mv_f[:, None, None], tp.flip(1), tp)
                tp = torch.where(mh[:, None, None], tp.flip(2), tp)
                tp_m = tp.reshape(-1, 64).masked_fill(~legal_m, -1e9)

                loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * ws * tr["t_val_w"][idx]).mean()
                loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * ws * 0.20).mean()

                log_p_st = F.log_softmax(ml / T_kl, dim=1)
                p_t = F.softmax(tp_m / T_kl, dim=1)
                kl_kd = torch.where(legal_m, p_t * (torch.log(p_t.clamp_min(1e-8)) - log_p_st), torch.zeros_like(p_t)).sum(dim=1) * (T_kl * T_kl)

                # On Soft-Q boards: true Soft-Q KL + Q-regret + Oracle KD; on 1-hot boards: soft Oracle-SoftQ KD + light 1-hot CE
                pol_per_b = sq_f * (0.85 * kl_softq + 0.30 * reg_loss + 0.45 * kl_kd) + (1.0 - sq_f) * (0.40 * ce_1hot + 0.85 * kl_kd)
                loss_p = (pol_per_b * ws).mean()
                loss = loss_v + loss_kd_v + 1.15 * loss_w + loss_kd_w + loss_p
            else:
                # Stage 1 Oracle-Big-SoftQ: true Soft-Q KL + Q-regret on H21 boards, 1-hot CE on base boards
                pol_per_b = sq_f * (1.05 * kl_softq + 0.35 * reg_loss) + (1.0 - sq_f) * (0.75 * ce_1hot)
                loss_p = (pol_per_b * ws).mean()
                loss = loss_v + 1.15 * loss_w + loss_p

            if aux_eg_lam > 0.0 and pred_eg is not None:
                eg_m = ((em >= 10.0) & (em <= 26.0)).float()
                loss_eg = (F.smooth_l1_loss(pred_eg, yv, beta=2.0, reduction="none") * ws * eg_m).sum() / (eg_m.sum() + 1e-6)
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
            m18 = evaluate_ax5(ema_model, va18) if is_ax5 else evaluate_h12(ema_model, va18, qat=(not is_oracle))
            rg = evaluate_regret_500(ema_model, va18, val500, is_ax5=is_ax5, qat=(not is_oracle))
            # Composite score balances val_d18 value accuracy + Soft-Q policy quality (without biasing to overconfident 1-hot CE!)
            comp = 0.60 * m18["rmse"] + 0.35 * m18["mid_rmse"] + 0.40 * rg["kl2"] + 0.15 * rg["top1_reg"]
            mark = ""
            if epoch >= 10 and comp < best_score:
                best_score = comp
                best_state = copy.deepcopy(ema_model.state_dict())
                mark = " *BEST*"
            eg_s = f" aux_eg={m18['eg_rmse']:.3f}" if is_ax5 else ""
            print(f"  ep={epoch:3d} ({(time.time()-t_loop)/60:.2f}m) | val_d18: RMSE={m18['rmse']:.3f} mid={m18['mid_rmse']:.3f} Win={m18['win_acc']:.2f}% CE={m18['pol_ce']:.3f} Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}%{eg_s} | "
                  f"SoftQ500: Top1Reg={rg['top1_reg']:.3f}d ExpReg={rg['exp_reg']:.3f}d Opt={rg['opt_pct']:.1f}% KL2={rg['kl2']:.3f}{mark}", flush=True)

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    m18 = evaluate_ax5(ema_model, va18) if is_ax5 else evaluate_h12(ema_model, va18, qat=(not is_oracle))
    m12 = evaluate_ax5(ema_model, va12) if is_ax5 else evaluate_h12(ema_model, va12, qat=(not is_oracle))
    rg = evaluate_regret_500(ema_model, va18, val500, is_ax5=is_ax5, qat=(not is_oracle))
    t_min = (time.time() - t_loop) / 60.0
    print(f"[SUMMARY:{name}] train={t_min:.2f}m | bytes={nbytes:,} ({nbytes/1024:.2f}KB) | "
          f"val_d18: RMSE={m18['rmse']:.3f} mid={m18['mid_rmse']:.3f} Win={m18['win_acc']:.2f}% CE={m18['pol_ce']:.3f} Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}% | "
          f"SoftQ500: Top1Reg={rg['top1_reg']:.3f}d (MID={rg['mid_top1_reg']:.3f}d LATE={rg['late_top1_reg']:.3f}d) ExpReg={rg['exp_reg']:.3f}d (MID={rg['mid_exp_reg']:.3f}d LATE={rg['late_exp_reg']:.3f}d) Opt={rg['opt_pct']:.1f}% KL2={rg['kl2']:.3f} | "
          f"val_d12: RMSE={m12['rmse']:.3f} Top1={m12['pol_top1']:.2f}%", flush=True)
    return ema_model, m18, m12, rg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--softq-data", type=str, default="data/corpus_v5_h21_softq.bin")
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

    # Load Soft-Q corpus first & build its D4-canonical key set so we avoid duplicate GM boards from d18/d20/h13
    raw_sq = load_softq_corpus(args.softq_data)
    P_sq = raw_sq["P"].numpy().view(np.uint64)
    O_sq = raw_sq["O"].numpy().view(np.uint64)
    sq_keys = {g18.d4_canonical(int(P_sq[i]), int(O_sq[i])) for i in range(len(P_sq))}

    raw_d12 = filter_out_keys(load_corpus("data/corpus_d12.bin"), sq_keys)
    raw_d18 = filter_out_keys(load_corpus("data/corpus_d18.bin"), sq_keys)
    raw_d20 = filter_out_keys(load_corpus("data/corpus_d20.bin"), sq_keys)
    raw_h13 = filter_out_keys(load_corpus("data/corpus_v5_h13_d16.bin"), sq_keys)
    raw_v12 = load_corpus("data/val_corpus.bin")
    raw_v18 = load_corpus("data/val_d18.bin")

    d12 = prep_gpu_v4(raw_d12, device, masks)
    d18 = prep_gpu_v4(raw_d18, device, masks)
    d20 = prep_gpu_v4(raw_d20, device, masks)
    h13 = prep_gpu_v4(raw_h13, device, masks)
    sqd = prep_gpu_v4(raw_sq,  device, masks)
    va12 = prep_gpu_v4(raw_v12, device, masks)
    va18 = prep_gpu_v4(raw_v18, device, masks)

    # Sanity check: q_soft legal mask must match planes[:, 3] 100% on Soft-Q records!
    q_sq_dev = raw_sq["q"].to(device)  # [N_sq, 8, 8] int8
    lm_sq = (sqd["planes"][:, 3] > 0.5)
    assert torch.equal(lm_sq, q_sq_dev > -100), "FATAL: Soft-Q legal move mask mismatch!"

    N_1hot = d12["N"] + d18["N"] + d20["N"] + h13["N"]
    N_sq = sqd["N"]
    N_tot = N_1hot + N_sq

    q_all = torch.full((N_tot, 8, 8), -128, dtype=torch.int8, device=device)
    q_all[N_1hot:] = q_sq_dev
    has_sq = torch.zeros(N_tot, dtype=torch.bool, device=device)
    has_sq[N_1hot:] = True

    emp_all = torch.cat([d12["empties"], d18["empties"], d20["empties"], h13["empties"], sqd["empties"]], dim=0)
    base_w = torch.cat([
        torch.full((d12["N"],), 1.0, device=device),
        torch.full((d18["N"],), 3.0, device=device),
        torch.full((d20["N"],), 4.5, device=device),
        torch.full((h13["N"],), 2.5, device=device),
        torch.full((sqd["N"],), 3.5, device=device),
    ], dim=0)
    late_mid_boost = torch.where((emp_all >= 16.0) & (emp_all <= 30.0), 1.35, 1.0)

    tr = {
        "planes":  torch.cat([d12["planes"],  d18["planes"],  d20["planes"],  h13["planes"],  sqd["planes"]],  dim=0),
        "glob":    torch.cat([d12["glob"],    d18["glob"],    d20["glob"],    h13["glob"],    sqd["glob"]],    dim=0),
        "empties": emp_all,
        "move":    torch.cat([d12["move"],    d18["move"],    d20["move"],    h13["move"],    sqd["move"]],    dim=0),
        "value":   torch.cat([d12["value"],   d18["value"],   d20["value"],   h13["value"],   sqd["value"]],   dim=0),
        "weight":  base_w * late_mid_boost,
        "t_val_w": torch.cat([
            torch.full((d12["N"],), 0.30, device=device),
            torch.full((d18["N"],), 0.14, device=device),
            torch.full((d20["N"],), 0.08, device=device),
            torch.full((h13["N"],), 0.18, device=device),
            torch.full((sqd["N"],), 0.22, device=device),
        ], dim=0),
        "q_soft": q_all,
        "has_softq": has_sq,
        "N": N_tot,
    }
    print(f"[H21.2] Prepped Soft-Q + H13 corpus in {time.time()-t0:.1f}s: total={N_tot:,} (d12={d12['N']:,}, d18={d18['N']:,}, d20={d20['N']:,}, h13={h13['N']:,}, h21_softq={N_sq:,}) | SoftQ legal-mask verify=100%", flush=True)

    # Stage 1: Oracle-Big-SoftQ (318 KB FP32)
    torch.manual_seed(2142); np.random.seed(2142)
    oracle = OthelloH12Net("oracle_big").to(device)
    oracle_ema, m18_o, m12_o, rg_o = train_softq_model(
        "oracle_big_h21_softq", oracle, tr, va18, va12, val500,
        epochs=args.oracle_epochs, bs=args.batch_size, lr=4.0e-3,
        is_oracle=True, t_cache=None, aux_eg_lam=0.0, is_ax5=False,
    )
    torch.save(
        {"model": oracle_ema.state_dict(), "val_d18": m18_o, "val_d12": m12_o, "softq500": rg_o},
        os.path.join(args.out_dir, "h21_oracle_big_softq.pt"),
    )
    t_cache = build_oracle_teacher_cache(oracle_ema, tr, bs=args.batch_size, n_tta=4)
    del oracle, oracle_ema
    torch.cuda.empty_cache()

    # Stage 2: V5-D-SoftQ (64,000 B OX5D, ZERO kernel rewrite!)
    torch.manual_seed(2142); np.random.seed(2142)
    v5d = OthelloSuperAxialV5(arch="v5d").to(device)
    v5d_ema, m18_d, m12_d, rg_d = train_softq_model(
        "v5d_h21_softq", v5d, tr, va18, va12, val500,
        epochs=args.student_epochs, bs=args.batch_size, lr=1.0e-2,
        is_oracle=False, t_cache=t_cache, aux_eg_lam=0.06, is_ax5=True,
    )
    ols_w = fit_ols_endgame_weights_ax5(v5d_ema, tr)
    out_bin = os.path.join(args.out_dir, "v5d_h21_softq_q115.bin")
    nbytes = v5d_ema.export_q115_bin(out_bin, ols_w=ols_w)
    torch.save(
        {"model": v5d_ema.state_dict(), "arch": "v5d", "ols_w": ols_w, "val_d18": m18_d, "val_d12": m12_d, "softq500": rg_d},
        os.path.join(args.out_dir, "v5d_h21_softq_q115.pt"),
    )
    print(f"[H21.2] Exported V5-D-SoftQ -> {out_bin} ({nbytes:,} B = {nbytes/1024:.3f} KB <= 63.80 KB)", flush=True)

    # Fit exact 2-Bucket 7-Fam + st2d OLS weights on high-depth endgame boards (d18+d20+h13+h21_softq -> val_d18)
    raw_sq_ols = {k: raw_sq[k] for k in ("P", "O", "move", "value", "empties")}
    fit_v5d_2bucket_ols(v5d_ema, [raw_d18, raw_d20, raw_h13, raw_sq_ols, raw_v18], device, masks)
    del v5d, v5d_ema, t_cache
    torch.cuda.empty_cache()
    print(f"[H21.2 ALL DONE] total_wall={(time.time()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
