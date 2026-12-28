#!/usr/bin/env python3
"""
H13.2 Training Pipeline on Enriched Corpus (d12 + d18 + d20 + h13_d16 on-policy):
  Stage 1: Train Oracle-Big (8-Block C=64 PW_H=128, 318KB FP32) on pure GT -> cache 4x D4-TTA soft labels!
  Stage 2: Train V5-D-DataPlus (64,000 B OX5D, ZERO kernel rewrite!) with Oracle-Big KD + aux_eg=0.06,
           export artifacts/v5/v5d_h13_q115.bin, and fit exact 2-Bucket 7-Fam + st2d OLS endgame LUT!
  Stage 3: Screen wide3b_c48 (60,864 B) & wide2b_c48_litepat (60,176 B) with Oracle-Big KD on val_d18 & val_d12!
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

sys.path.insert(0, "src")
sys.path.insert(0, "src/v2")
sys.path.insert(0, "src/v3")
sys.path.insert(0, "src/v4")
sys.path.insert(0, "src/v5")

from train_q115 import build_d4_orbit_map, build_edge_mask, q115_ste
from train_v2 import load_corpus, build_exact_canon_tables
from train_v3 import build_extra_global_masks, phase_buckets_4
from train_v4 import PAT_SQS_26, prep_gpu_v4
from train_v5_axial import OthelloSuperAxialV5, evaluate_ax5, fit_ols_endgame_weights_ax5
from screen_h12 import OthelloH12Net, AxialFiLMBlockH12, evaluate_h12

ORBITS = 10
SZ_HDR = 80


class Wide2BC48LitePat(nn.Module):
    """2-Block C=48 PW_H=64 + 13.1 KB {C24, Edge8, Diag8} = 60,176 B (58.77 KB <= 63.80 KB, 100% WMMA-16 aligned!)."""
    def __init__(self):
        super().__init__()
        C, pw_h, n_blocks = 48, 64, 2
        self.c_mid, self.pw_h, self.n_blocks = C, pw_h, n_blocks
        self.pol_h, self.val_h = 32, 32
        self.val_in = 3 * C + 24 + 3 + 2  # 173

        self.pat_c24   = nn.Parameter(torch.randn(3280) * 0.02)
        self.pat_edge  = nn.Parameter(torch.randn(1640) * 0.02)
        self.pat_diag8 = nn.Parameter(torch.randn(1640) * 0.02)
        self.stem_pat_g = nn.Parameter(torch.randn(C) * 0.1)
        self.val_skip   = nn.Parameter(torch.zeros(4, 3))

        self.stem_w     = nn.Parameter(torch.randn(C, 16) * math.sqrt(2.0 / 16))
        self.stem_pos_b = nn.Parameter(torch.zeros(ORBITS, C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, C))

        self.blocks = nn.ModuleList([AxialFiLMBlockH12(C, pw_h, n_blocks) for _ in range(n_blocks)])
        self.final_rms_g = nn.Parameter(torch.ones(C))

        self.pol_w1     = nn.Parameter(torch.randn(32, C) * math.sqrt(2.0 / C))
        self.pol_pos_b1 = nn.Parameter(torch.zeros(ORBITS, 32))
        self.pol_ph_w1  = nn.Parameter(torch.zeros(32))
        self.pol_w2     = nn.Parameter(torch.randn(32) * math.sqrt(1.0 / 32))
        self.pol_b2     = nn.Parameter(torch.zeros(1))

        self.val_w1 = nn.Parameter(torch.randn(32, self.val_in) * math.sqrt(2.0 / self.val_in))
        self.val_b1 = nn.Parameter(torch.zeros(32))
        self.val_w2 = nn.Parameter(torch.randn(4, 32) * math.sqrt(1.0 / 32))
        self.val_b2 = nn.Parameter(torch.zeros(4))
        self.win_w2 = nn.Parameter(torch.randn(4, 32) * math.sqrt(1.0 / 32))
        self.win_b2 = nn.Parameter(torch.zeros(4))

        (lc, sc), (lp8, sp8), _ = build_exact_canon_tables()
        self.register_buffer("lut_c24", torch.from_numpy(lc));  self.register_buffer("sgn_c24", torch.from_numpy(sc))
        self.register_buffer("lut_p8",  torch.from_numpy(lp8)); self.register_buffer("sgn_p8",  torch.from_numpy(sp8))
        self.register_buffer("pat_sqs", torch.tensor(PAT_SQS_26[:14], dtype=torch.long))
        p8 = [3 ** (7 - k) for k in range(8)]
        self.register_buffer("pat_pows", torch.tensor([p8] * 14, dtype=torch.long))
        self.register_buffer("sq_q", torch.tensor([((sq // 8 >= 4) * 2 + (sq % 8 >= 4)) for sq in range(64)], dtype=torch.long))
        self.register_buffer("orbit_map", build_d4_orbit_map())
        self.register_buffer("edge_mask", build_edge_mask().view(1, 1, 8, 8))
        cx = torch.zeros(8, 8)
        for r, c in [(0,0),(0,7),(7,0),(7,7)]: cx[r, c] = 1.0
        for r, c in [(1,1),(1,6),(6,1),(6,6)]: cx[r, c] = -1.0
        self.register_buffer("cx_mask", cx.view(1, 1, 8, 8))

    def q115_byte_size(self) -> int:
        n_i16 = SZ_HDR + sum(p.numel() for p in self.parameters())
        return ((n_i16 + 7) // 8) * 8 * 2

    def forward(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat: bool = True):
        B = planes14.shape[0]
        C = self.c_mid
        trits = planes14[:, 0].reshape(B, 64).long() + 2 * planes14[:, 1].reshape(B, 64).long()
        raw = (trits[:, self.pat_sqs] * self.pat_pows.unsqueeze(0)).sum(dim=-1)
        z1 = torch.zeros(1, device=planes14.device)
        def lk1(tbl, lut, sgn, r):
            return torch.cat([z1, q115_ste(tbl, qat)])[lut[r]] * sgn[r]
        v0 = lk1(self.pat_c24,   self.lut_c24, self.sgn_c24, raw[:, 0:8])
        v1 = lk1(self.pat_edge,  self.lut_p8,  self.sgn_p8,  raw[:, 8:12])
        v2 = lk1(self.pat_diag8, self.lut_p8,  self.sgn_p8,  raw[:, 12:14])
        q24 = v0[:, 0:4] + v0[:, 4:8]
        p_sums = torch.stack([q24.sum(1), v1.sum(1), v2.sum(1)], dim=1)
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
            self.cx_mask.expand(B, 1, 8, 8),
        ], dim=1)

        ph = glob24[:, 1]; ph2 = ph * ph
        x = F.linear(pl16.permute(0, 2, 3, 1).contiguous(), q115_ste(self.stem_w, qat)).permute(0, 3, 1, 2)
        x = x + pat_tot.view(B, 1, 1, 1) * q115_ste(self.stem_pat_g, qat).view(1, C, 1, 1)
        x = x + q115_ste(self.stem_pos_b, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        sph = q115_ste(self.stem_ph_w, qat)
        x = F.hardswish(x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, C, 1, 1))

        for blk in self.blocks:
            x = blk(x, ph, ph2, qat=qat)
        x = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * q115_ste(self.final_rms_g, qat).view(1, C, 1, 1)

        p1 = F.linear(x.permute(0, 2, 3, 1).contiguous(), q115_ste(self.pol_w1, qat)).permute(0, 3, 1, 2)
        p1 = p1 + q115_ste(self.pol_pos_b1, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        p1 = F.hardswish(p1 + (ph.unsqueeze(1) * q115_ste(self.pol_ph_w1, qat)).view(B, 32, 1, 1))
        pol_logits = F.linear(p1.permute(0, 2, 3, 1).contiguous(), q115_ste(self.pol_w2, qat).view(1, 32), q115_ste(self.pol_b2, qat)).reshape(B, 64)

        vin = torch.cat([
            x.mean(dim=(2, 3)),
            (x * self.edge_mask).sum(dim=(2, 3)) * (1.0 / 28.0),
            x.amax(dim=(2, 3)),
            glob24,
            p_sums,
            q24.amax(dim=1, keepdim=True),
            q24.amin(dim=1, keepdim=True),
        ], dim=1)
        vh = F.hardswish(F.linear(vin, q115_ste(self.val_w1, qat), q115_ste(self.val_b1, qat)))
        vb = F.linear(vh, q115_ste(self.val_w2, qat), q115_ste(self.val_b2, qat)) + F.linear(p_sums, q115_ste(self.val_skip, qat))
        wb = F.linear(vh, q115_ste(self.win_w2, qat), q115_ste(self.win_b2, qat))
        pbw = phase_buckets_4(empties)
        return 64.0 * torch.tanh((vb * pbw).sum(1)), (wb * pbw).sum(1), pol_logits


def apply_d4(pl, sym_i):
    if sym_i & 4: pl = pl.transpose(2, 3)
    if sym_i & 2: pl = pl.flip(2)
    if sym_i & 1: pl = pl.flip(3)
    return pl


def invert_d4_pol(pol_8x8, sym_i):
    if sym_i & 1: pol_8x8 = pol_8x8.flip(2)
    if sym_i & 2: pol_8x8 = pol_8x8.flip(1)
    if sym_i & 4: pol_8x8 = pol_8x8.transpose(1, 2)
    return pol_8x8


@torch.no_grad()
def build_oracle_teacher_cache(oracle_model, tr, bs=4096, n_tta=4):
    """Compute 4x D4-TTA soft predictions (val, win, pol) from Oracle-Big for all train pos (~15s)."""
    t0 = time.time()
    oracle_model.eval()
    N = tr["N"]
    dev = tr["planes"].device
    tr_v = torch.empty(N, dtype=torch.float16, device=dev)
    tr_w = torch.empty(N, dtype=torch.float16, device=dev)
    tr_p = torch.empty((N, 8, 8), dtype=torch.float16, device=dev)
    syms = [0, 3, 5, 6] if n_tta == 4 else list(range(8))
    inv_n = 1.0 / len(syms)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        pl0 = tr["planes"][s:e].float(); gl = tr["glob"][s:e]; em = tr["empties"][s:e]
        sv = torch.zeros(e - s, device=dev)
        sw = torch.zeros(e - s, device=dev)
        sp = torch.zeros((e - s, 8, 8), device=dev)
        for sy in syms:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pv, pw, pp = oracle_model(apply_d4(pl0, sy), gl, em, qat=False)
            sv += pv.float() * inv_n
            sw += pw.float() * inv_n
            sp += invert_d4_pol(pp.float().view(-1, 8, 8), sy) * inv_n
        tr_v[s:e] = sv.half()
        tr_w[s:e] = sw.half()
        tr_p[s:e] = sp.half()
    print(f"[H13.2] Built {len(syms)}x D4-TTA Oracle-Big teacher cache ({N:,} pos) in {time.time()-t0:.1f}s", flush=True)
    return tr_v, tr_w, tr_p


@torch.no_grad()
def fit_v5d_2bucket_ols(model, raw_eg_bins, device, masks):
    """Fit exact 2-bucket 7-family + st2d OLS weights on emp 10..26 and evaluate on val_d18!"""
    import ctypes
    # Reuse exact bitboard stable_discs_2d & frontier via Python helper
    sys.path.insert(0, "bench")
    import generate_corpus_d18 as g18

    def popcnt(x): return x.bit_count()

    def stable_2d(bb):
        # Exact match of bitboard_v4.hpp stable_discs_2d (fast Python bitboard ops)
        # Edge stable + 4-direction iterative closure
        FULL = 0xFFFFFFFFFFFFFFFF
        NOT_A = 0xFEFEFEFEFEFEFEFE
        NOT_H = 0x7F7F7F7F7F7F7F7F
        # 4 full-line masks
        def full_dir(m, sh, mask_l, mask_r):
            a = m
            for _ in range(7): a &= ((a << sh) & mask_l) | (~mask_l & FULL)
            b = m
            for _ in range(7): b &= ((b >> sh) & mask_r) | (~mask_r & FULL)
            return a & b
        # Use iterative anchor propagation from corners (exact match to C++ stable_discs_2d)
        st = bb & 0x8100000000000081
        if not st: return 0
        # Full rows/cols/diags
        for _ in range(6):
            # Horizontal: bit is stable in H if (left is stable or col 0) or (right is stable or col 7)
            lh = ((st << 1) & NOT_A) | 0x0101010101010101
            rh = ((st >> 1) & NOT_H) | 0x8080808080808080
            uv = ((st << 8) & FULL)  | 0x00000000000000FF
            dv = (st >> 8)           | 0xFF00000000000000
            d1u = ((st << 9) & NOT_A) | 0x01010101010101FF
            d1d = ((st >> 9) & NOT_H) | 0xFF80808080808080
            d2u = ((st << 7) & NOT_H) | 0x80808080808080FF
            d2d = ((st >> 7) & NOT_A) | 0xFF01010101010101
            nxt = st | (bb & (lh | rh) & (uv | dv) & (d1u | d1d) & (d2u | d2d))
            if nxt == st: break
            st = nxt
        return st

    def frontier(bb, emp):
        NOT_A = 0xFEFEFEFEFEFEFEFE; NOT_H = 0x7F7F7F7F7F7F7F7F; FULL = 0xFFFFFFFFFFFFFFFF
        adj = (((emp << 1) & NOT_A) | ((emp >> 1) & NOT_H) | ((emp << 8) & FULL) | (emp >> 8) |
               ((emp << 9) & NOT_A) | ((emp >> 9) & NOT_H) | ((emp << 7) & NOT_H) | ((emp >> 7) & NOT_A))
        return bb & adj

    def extract_Xy(raw_list):
        Xs, ys, es = [], [], []
        model.eval()
        for raw in raw_list:
            d = prep_gpu_v4(raw, device, masks)
            em_np = d["empties"].cpu().numpy()
            keep = np.where((em_np >= 10) & (em_np <= 26))[0]
            if len(keep) == 0: continue
            P_u = raw["P"].numpy().view(np.uint64)[keep]
            O_u = raw["O"].numpy().view(np.uint64)[keep]
            y_v = d["value"].cpu().numpy()[keep]
            em_k = em_np[keep]
            ps_chunks = []
            for s in range(0, len(keep), 4096):
                idx = torch.from_numpy(keep[s:s+4096]).to(device)
                ps, _, _ = model.compute_pat_sums(d["planes"][idx].float(), d["empties"][idx], qat=True)
                ps_chunks.append(ps.cpu().numpy())
            PS = np.concatenate(ps_chunks, axis=0)
            sc = np.zeros((len(keep), 7), dtype=np.float32)
            for i in range(len(keep)):
                p, o = int(P_u[i]), int(O_u[i])
                emp_bb = (~(p | o)) & 0xFFFFFFFFFFFFFFFF
                mp = g18.legal_moves_bb(p, o); mo = g18.legal_moves_bb(o, p)
                sc[i, 0] = popcnt(p) - popcnt(o)
                sc[i, 1] = popcnt(mp) - popcnt(mo)
                sc[i, 2] = popcnt(stable_2d(p)) - popcnt(stable_2d(o))
                sc[i, 3] = popcnt(frontier(p, emp_bb)) - popcnt(frontier(o, emp_bb))
                sc[i, 4] = popcnt(p & 0x8100000000000081) - popcnt(o & 0x8100000000000081)
                sc[i, 5] = 1.0 if (int(em_k[i]) & 1) else -1.0
                sc[i, 6] = 1.0
            feat = np.concatenate([PS, sc], axis=1)  # [M, 14]
            t = np.clip((em_k - 10.0) / 16.0, 0.0, 1.0)[:, None]
            X_2b = np.concatenate([(1.0 - t) * feat, t * feat], axis=1)  # [M, 28]
            Xs.append(X_2b); ys.append(y_v); es.append(em_k)
        return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(es, axis=0)

    X_tr, y_tr, _ = extract_Xy(raw_eg_bins[:-1])
    X_va, y_va, e_va = extract_Xy([raw_eg_bins[-1]])
    w, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    pred = X_va @ w
    rmse_all = float(np.sqrt(np.mean((pred - y_va) ** 2)))
    b_str = []
    for lo, hi in [(10,13),(14,17),(18,21),(22,26)]:
        m = (e_va >= lo) & (e_va <= hi)
        b_str.append(f"{lo}..{hi}:{float(np.sqrt(np.mean((pred[m]-y_va[m])**2))):.3f}")
    print(f"[H13.2 OLS] Fitted 2-Bucket 7-Fam+st2d on n={len(y_tr):,} -> val_d18 (n={len(y_va)}) RMSE={rmse_all:.4f} ({' | '.join(b_str)})", flush=True)
    w_lo, w_hi = w[:14], w[14:]
    print("  W_LO[7] =", ", ".join(f"{x:+.5f}f" for x in w_lo[:7]), flush=True)
    print("  W_HI[7] =", ", ".join(f"{x:+.5f}f" for x in w_hi[:7]), flush=True)
    print("  SC_LO[7] (dd,md,st2d,frd,cor,par,bias) =", ", ".join(f"{x:+.5f}f" for x in w_lo[7:]), flush=True)
    print("  SC_HI[7] (dd,md,st2d,frd,cor,par,bias) =", ", ".join(f"{x:+.5f}f" for x in w_hi[7:]), flush=True)
    return w_lo, w_hi, rmse_all


def train_model(name, model, tr, va18, va12, epochs, bs, lr, is_oracle, t_cache, aux_eg_lam, out_dir, is_ax5=False):
    device = tr["planes"].device
    nbytes = model.q115_byte_size() if hasattr(model, "q115_byte_size") else 64000
    print(f"\n=== [H13.2:{name}] epochs={epochs} lr={lr} qat={not is_oracle} kd={t_cache is not None} bytes={nbytes:,} ({nbytes/1024:.2f} KB) ===", flush=True)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters(): p.requires_grad_(False)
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
        if step < warmup: return float(step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return (min_lr / lr) + (1.0 - min_lr / lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_score, best_state, global_step, T_kl = 1e9, None, 0, 1.5
    t_loop = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        use_qat = (not is_oracle) and (epoch > 10)
        perm = torch.randperm(N_train, device=device)[:n_drop]

        for start in range(0, n_drop, bs):
            idx = perm[start:start + bs]
            pl = tr["planes"][idx].float(); gl = tr["glob"][idx]; em = tr["empties"][idx]
            mv = tr["move"][idx]; yv = tr["value"][idx]; ws = tr["weight"][idx]

            sym = torch.randint(0, 8, (pl.shape[0],), device=device)
            r, c = mv // 8, mv % 8
            mt, mv_f, mh = (sym & 4) != 0, (sym & 2) != 0, (sym & 1) != 0
            pl = torch.where(mt[:, None, None, None], pl.transpose(2, 3), pl); r, c = torch.where(mt, c, r), torch.where(mt, r, c)
            pl = torch.where(mv_f[:, None, None, None], pl.flip(2), pl); r = torch.where(mv_f, 7 - r, r)
            pl = torch.where(mh[:, None, None, None], pl.flip(3), pl); c = torch.where(mh, 7 - c, c)
            mv_aug = r * 8 + c

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = train_fn(pl, gl, em, qat=use_qat)
            if is_ax5:
                pred_v, win_l, pol_l, pred_eg = out[0].float(), out[1].float(), out[2].float(), out[3].float()
            else:
                pred_v, win_l, pol_l = out[0].float(), out[1].float(), out[2].float()
                pred_eg = None

            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * ws).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * ws).mean()
            legal_m = pl[:, 3].reshape(-1, 64) > 0.5
            ml = pol_l.masked_fill(~legal_m, -1e9)
            loss_p = (F.cross_entropy(ml, mv_aug, reduction="none") * ws).mean()

            if t_cache is not None:
                t_val, t_win, t_pol = t_cache
                tv, tw, tp = t_val[idx].float(), t_win[idx].float(), t_pol[idx].float()
                tp = torch.where(mt[:, None, None], tp.transpose(1, 2), tp)
                tp = torch.where(mv_f[:, None, None], tp.flip(1), tp)
                tp = torch.where(mh[:, None, None], tp.flip(2), tp)
                tp_m = tp.reshape(-1, 64).masked_fill(~legal_m, -1e9)
                loss_kd_v = (F.smooth_l1_loss(pred_v, tv, beta=2.0, reduction="none") * ws * tr["t_val_w"][idx]).mean()
                loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw), reduction="none") * ws * 0.20).mean()
                log_p_s = F.log_softmax(ml / T_kl, dim=1)
                p_t = F.softmax(tp_m / T_kl, dim=1)
                kl = torch.where(legal_m, p_t * (torch.log(p_t.clamp_min(1e-8)) - log_p_s), torch.zeros_like(p_t)).sum(dim=1)
                loss_kd_p = (kl * (T_kl * T_kl) * ws).mean()
                loss = loss_v + loss_kd_v + 1.15 * loss_w + loss_kd_w + 0.65 * loss_p + 0.60 * loss_kd_p
            else:
                loss = loss_v + 1.15 * loss_w + 0.75 * loss_p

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
            comp = 0.65 * m18["rmse"] + 0.35 * m18["mid_rmse"] + 0.45 * m18["pol_ce"]
            mark = ""
            if epoch >= 10 and comp < best_score:
                best_score = comp
                best_state = copy.deepcopy(ema_model.state_dict())
                mark = " *BEST*"
            eg_s = f" aux_eg={m18['eg_rmse']:.3f}" if is_ax5 else ""
            print(f"  ep={epoch:3d} ({(time.time()-t_loop)/60:.2f}m) | val_d18: RMSE={m18['rmse']:.3f} mid={m18['mid_rmse']:.3f} Win={m18['win_acc']:.2f}% CE={m18['pol_ce']:.3f} Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}%{eg_s}{mark}", flush=True)

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    m18 = evaluate_ax5(ema_model, va18) if is_ax5 else evaluate_h12(ema_model, va18, qat=(not is_oracle))
    m12 = evaluate_ax5(ema_model, va12) if is_ax5 else evaluate_h12(ema_model, va12, qat=(not is_oracle))
    t_min = (time.time() - t_loop) / 60.0
    print(f"[SUMMARY:{name}] train={t_min:.2f}m | bytes={nbytes:,} ({nbytes/1024:.2f}KB) | "
          f"val_d18: RMSE={m18['rmse']:.3f} mid={m18['mid_rmse']:.3f} Win={m18['win_acc']:.2f}% CE={m18['pol_ce']:.3f} Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}% | "
          f"val_d12: RMSE={m12['rmse']:.3f} Top1={m12['pol_top1']:.2f}%", flush=True)
    return ema_model, m18, m12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h13-data", type=str, default="data/corpus_v5_h13_d16.bin")
    ap.add_argument("--out-dir", type=str, default="artifacts/v5")
    ap.add_argument("--batch-size", type=int, default=4096)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    masks = build_extra_global_masks(device)

    raw_d12 = load_corpus("data/corpus_d12.bin")
    raw_d18 = load_corpus("data/corpus_d18.bin")
    raw_d20 = load_corpus("data/corpus_d20.bin")
    raw_h13 = load_corpus(args.h13_data)
    raw_v12 = load_corpus("data/val_corpus.bin")
    raw_v18 = load_corpus("data/val_d18.bin")

    d12 = prep_gpu_v4(raw_d12, device, masks)
    d18 = prep_gpu_v4(raw_d18, device, masks)
    d20 = prep_gpu_v4(raw_d20, device, masks)
    h13 = prep_gpu_v4(raw_h13, device, masks)
    va12 = prep_gpu_v4(raw_v12, device, masks)
    va18 = prep_gpu_v4(raw_v18, device, masks)

    emp_all = torch.cat([d12["empties"], d18["empties"], d20["empties"], h13["empties"]], dim=0)
    base_w = torch.cat([
        torch.full((d12["N"],), 1.0, device=device),
        torch.full((d18["N"],), 3.0, device=device),
        torch.full((d20["N"],), 4.5, device=device),
        torch.full((h13["N"],), 2.5, device=device),
    ], dim=0)
    late_mid_boost = torch.where((emp_all >= 16.0) & (emp_all <= 30.0), 1.35, 1.0)
    tr = {
        "planes":  torch.cat([d12["planes"],  d18["planes"],  d20["planes"],  h13["planes"]],  dim=0),
        "glob":    torch.cat([d12["glob"],    d18["glob"],    d20["glob"],    h13["glob"]],    dim=0),
        "empties": emp_all,
        "move":    torch.cat([d12["move"],    d18["move"],    d20["move"],    h13["move"]],    dim=0),
        "value":   torch.cat([d12["value"],   d18["value"],   d20["value"],   h13["value"]],   dim=0),
        "weight":  base_w * late_mid_boost,
        "t_val_w": torch.cat([
            torch.full((d12["N"],), 0.30, device=device),
            torch.full((d18["N"],), 0.14, device=device),
            torch.full((d20["N"],), 0.08, device=device),
            torch.full((h13["N"],), 0.18, device=device),
        ], dim=0),
        "N": d12["N"] + d18["N"] + d20["N"] + h13["N"],
    }
    print(f"[H13.2] Enriched corpus prepped in {time.time()-t0:.1f}s: total={tr['N']:,} (d12={d12['N']:,}, d18={d18['N']:,}, d20={d20['N']:,}, h13_d16={h13['N']:,})", flush=True)

    # 1. Oracle-Big Super-Teacher (pure GT on enriched corpus!)
    torch.manual_seed(42); np.random.seed(42)
    oracle = OthelloH12Net("oracle_big").to(device)
    oracle_ema, m18_o, m12_o = train_model("oracle_big_h13", oracle, tr, va18, va12, epochs=45, bs=args.batch_size, lr=4.0e-3, is_oracle=True, t_cache=None, aux_eg_lam=0.0, out_dir=args.out_dir)
    torch.save({"model": oracle_ema.state_dict(), "val_d18": m18_o, "val_d12": m12_o}, os.path.join(args.out_dir, "h13_oracle_big.pt"))
    t_cache = build_oracle_teacher_cache(oracle_ema, tr, bs=args.batch_size, n_tta=4)
    del oracle, oracle_ema
    torch.cuda.empty_cache()

    # 2. V5-D-DataPlus (64,000 B OX5D, ZERO kernel rewrite!) with Oracle-Big KD + aux_eg=0.06
    torch.manual_seed(42); np.random.seed(42)
    v5d = OthelloSuperAxialV5(arch="v5d").to(device)
    v5d_ema, m18_d, m12_d = train_model("v5d_h13", v5d, tr, va18, va12, epochs=95, bs=args.batch_size, lr=1.0e-2, is_oracle=False, t_cache=t_cache, aux_eg_lam=0.06, out_dir=args.out_dir, is_ax5=True)
    ols_w = fit_ols_endgame_weights_ax5(v5d_ema, tr)
    out_bin = os.path.join(args.out_dir, "v5d_h13_q115.bin")
    nbytes = v5d_ema.export_q115_bin(out_bin, ols_w=ols_w)
    torch.save({"model": v5d_ema.state_dict(), "arch": "v5d", "ols_w": ols_w, "val_d18": m18_d, "val_d12": m12_d}, os.path.join(args.out_dir, "v5d_h13_q115.pt"))
    print(f"[H13.2] Exported V5-D-DataPlus -> {out_bin} ({nbytes:,} B = {nbytes/1024:.3f} KB <= 63.80 KB)", flush=True)
    fit_v5d_2bucket_ols(v5d_ema, [raw_d18, raw_d20, raw_h13, raw_v18], device, masks)
    del v5d, v5d_ema
    torch.cuda.empty_cache()

    # 3. Screen wide2b_c48_litepat (60,176 B) with Oracle-Big KD
    torch.manual_seed(42); np.random.seed(42)
    w2 = Wide2BC48LitePat().to(device)
    w2_ema, m18_w2, m12_w2 = train_model("wide2b_c48_litepat_h13", w2, tr, va18, va12, epochs=75, bs=args.batch_size, lr=8.0e-3, is_oracle=False, t_cache=t_cache, aux_eg_lam=0.0, out_dir=args.out_dir)
    torch.save({"model": w2_ema.state_dict(), "bytes": w2.q115_byte_size(), "val_d18": m18_w2, "val_d12": m12_w2}, os.path.join(args.out_dir, "h13_wide2b_c48_litepat.pt"))
    del w2, w2_ema
    torch.cuda.empty_cache()

    # 4. Screen wide3b_c48 (60,864 B) with Oracle-Big KD
    torch.manual_seed(42); np.random.seed(42)
    w3 = OthelloH12Net("wide3b_c48").to(device)
    w3_ema, m18_w3, m12_w3 = train_model("wide3b_c48_h13", w3, tr, va18, va12, epochs=75, bs=args.batch_size, lr=8.0e-3, is_oracle=False, t_cache=t_cache, aux_eg_lam=0.0, out_dir=args.out_dir)
    torch.save({"model": w3_ema.state_dict(), "bytes": w3.q115_byte_size(), "val_d18": m18_w3, "val_d12": m12_w3}, os.path.join(args.out_dir, "h13_wide3b_c48.pt"))
    del w3, w3_ema
    torch.cuda.empty_cache()
    print(f"[H13.2 ALL DONE] total_wall={(time.time()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
