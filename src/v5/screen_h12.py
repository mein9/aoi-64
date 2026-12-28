#!/usr/bin/env python3
"""
H12.1 Capacity-vs-Data Oracle + Radical <=63.80 KB Deep/Wide Neural Screen:
  - oracle_big:  8-Block C=64, PW_H=128, 0 patterns (~500 KB, diagnostic ceiling!)
  - pure5b:      5-Block C=32, PW_H=64,  0 patterns (60,800 B = 59.375 KB <= 63.80 KB)
  - wide3b_c48:  3-Block C=48, PW_H=64,  0 patterns (60,864 B = 59.438 KB <= 63.80 KB)
  - litepat4b:   4-Block C=32, PW_H=64,  13.1 KB {C24, Edge8, Diag8} (64,784 B = 63.266 KB <= 63.80 KB)
Pure ground-truth labels (zero weak-teacher cap!), bf16 + torch.compile, HardSwish + FiLM,
full x.amax Value Head, Q1.15 QAT (after ep 10) for <=63.80 KB models (FP32 for oracle_big).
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

from train_q115 import build_d4_orbit_map, build_edge_mask, q115_ste, quantize_tensor_q115
from train_v2 import load_corpus, build_exact_canon_tables
from train_v3 import build_extra_global_masks, phase_buckets_4
from train_v4 import PAT_SQS_26, prep_gpu_v4

ORBITS = 10
SZ_HDR = 80


class AxialFiLMBlockH12(nn.Module):
    def __init__(self, c_mid: int, pw_h: int, n_blocks: int):
        super().__init__()
        self.c_mid = c_mid
        self.pw_h = pw_h
        self.rms_g  = nn.Parameter(torch.ones(c_mid))
        self.dw_w   = nn.Parameter(torch.randn(c_mid, 9) * (1.0 / 3.0))
        self.ax_w   = nn.Parameter(torch.zeros(3, c_mid))
        self.dw_b   = nn.Parameter(torch.zeros(c_mid))
        self.ph_w   = nn.Parameter(torch.zeros(2, c_mid))
        self.film_g = nn.Parameter(torch.zeros(2, c_mid))
        self.pw1_w  = nn.Parameter(torch.randn(pw_h, c_mid) * math.sqrt(2.0 / c_mid))
        self.pw1_b  = nn.Parameter(torch.zeros(pw_h))
        self.pw2_w  = nn.Parameter(torch.randn(pw_h, c_mid) * math.sqrt(1.0 / (pw_h * n_blocks)))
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


class OthelloH12Net(nn.Module):
    def __init__(self, arch: str):
        super().__init__()
        self.arch = arch
        if arch == "oracle_big":
            self.c_mid, self.n_blocks, self.pw_h, self.pol_h, self.val_h, self.use_lite_pat = 64, 8, 128, 64, 64, False
        elif arch == "pure5b":
            self.c_mid, self.n_blocks, self.pw_h, self.pol_h, self.val_h, self.use_lite_pat = 32, 5, 64, 32, 32, False
        elif arch == "wide3b_c48":
            self.c_mid, self.n_blocks, self.pw_h, self.pol_h, self.val_h, self.use_lite_pat = 48, 3, 64, 32, 32, False
        elif arch == "litepat4b":
            self.c_mid, self.n_blocks, self.pw_h, self.pol_h, self.val_h, self.use_lite_pat = 32, 4, 64, 32, 32, True
        else:
            raise ValueError(arch)

        C = self.c_mid
        self.c_in = 16
        self.pat_fams = 3 if self.use_lite_pat else 0
        self.val_in = 3 * C + 24 + (self.pat_fams + 2 if self.use_lite_pat else 0)

        if self.use_lite_pat:
            self.pat_c24   = nn.Parameter(torch.randn(3280) * 0.02)
            self.pat_edge  = nn.Parameter(torch.randn(1640) * 0.02)
            self.pat_diag8 = nn.Parameter(torch.randn(1640) * 0.02)
            self.stem_pat_g = nn.Parameter(torch.randn(C) * 0.1)
            self.val_skip   = nn.Parameter(torch.zeros(4, 3))
            (lc, sc), (lp8, sp8), _ = build_exact_canon_tables()
            self.register_buffer("lut_c24", torch.from_numpy(lc));  self.register_buffer("sgn_c24", torch.from_numpy(sc))
            self.register_buffer("lut_p8",  torch.from_numpy(lp8)); self.register_buffer("sgn_p8",  torch.from_numpy(sp8))
            self.register_buffer("pat_sqs", torch.tensor(PAT_SQS_26[:14], dtype=torch.long))
            p8 = [3 ** (7 - k) for k in range(8)]
            self.register_buffer("pat_pows", torch.tensor([p8] * 14, dtype=torch.long))
            self.register_buffer("sq_q", torch.tensor([((sq // 8 >= 4) * 2 + (sq % 8 >= 4)) for sq in range(64)], dtype=torch.long))

        self.stem_w     = nn.Parameter(torch.randn(C, self.c_in) * math.sqrt(2.0 / self.c_in))
        self.stem_pos_b = nn.Parameter(torch.zeros(ORBITS, C))
        self.stem_ph_w  = nn.Parameter(torch.zeros(2, C))

        self.blocks = nn.ModuleList([AxialFiLMBlockH12(C, self.pw_h, self.n_blocks) for _ in range(self.n_blocks)])
        self.final_rms_g = nn.Parameter(torch.ones(C))

        self.pol_w1     = nn.Parameter(torch.randn(self.pol_h, C) * math.sqrt(2.0 / C))
        self.pol_pos_b1 = nn.Parameter(torch.zeros(ORBITS, self.pol_h))
        self.pol_ph_w1  = nn.Parameter(torch.zeros(self.pol_h))
        self.pol_w2     = nn.Parameter(torch.randn(self.pol_h) * math.sqrt(1.0 / self.pol_h))
        self.pol_b2     = nn.Parameter(torch.zeros(1))

        self.val_w1 = nn.Parameter(torch.randn(self.val_h, self.val_in) * math.sqrt(2.0 / self.val_in))
        self.val_b1 = nn.Parameter(torch.zeros(self.val_h))
        self.val_w2 = nn.Parameter(torch.randn(4, self.val_h) * math.sqrt(1.0 / self.val_h))
        self.val_b2 = nn.Parameter(torch.zeros(4))
        self.win_w2 = nn.Parameter(torch.randn(4, self.val_h) * math.sqrt(1.0 / self.val_h))
        self.win_b2 = nn.Parameter(torch.zeros(4))

        self.register_buffer("orbit_map", build_d4_orbit_map())
        em = build_edge_mask().view(1, 1, 8, 8)
        self.register_buffer("edge_mask", em)
        cx = torch.zeros(8, 8)
        for r, c in [(0,0),(0,7),(7,0),(7,7)]: cx[r, c] = 1.0
        for r, c in [(1,1),(1,6),(6,1),(6,6)]: cx[r, c] = -1.0
        self.register_buffer("cx_mask", cx.view(1, 1, 8, 8))

    def q115_byte_size(self) -> int:
        n_i16 = SZ_HDR + sum(p.numel() for p in self.parameters())
        tot_i16 = ((n_i16 + 7) // 8) * 8
        return tot_i16 * 2

    def forward(self, planes14: torch.Tensor, glob24: torch.Tensor, empties: torch.Tensor, qat: bool = True):
        B = planes14.shape[0]
        C = self.c_mid
        em_b = self.edge_mask.expand(B, 1, 8, 8)
        cx_b = self.cx_mask.expand(B, 1, 8, 8)

        if self.use_lite_pat:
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
            extra2 = [q24[:, self.sq_q].view(B, 1, 8, 8), cx_b]
        else:
            p_sums = None; q24 = None; pat_tot = None
            extra2 = [em_b, cx_b]

        pl16 = torch.cat([
            planes14[:, :8],
            planes14[:, 8:9]   * (1.0 / 16.0),
            planes14[:, 9:10]  * (1.0 / 8.0),
            planes14[:, 10:11] * (1.0 / 16.0),
            planes14[:, 11:12] * (1.0 / 8.0),
            planes14[:, 12:13] * (1.0 / 8.0),
            planes14[:, 13:14] * (1.0 / 8.0),
            extra2[0], extra2[1],
        ], dim=1)

        ph = glob24[:, 1]
        ph2 = ph * ph
        x = F.linear(pl16.permute(0, 2, 3, 1).contiguous(), q115_ste(self.stem_w, qat)).permute(0, 3, 1, 2)
        if self.use_lite_pat:
            x = x + pat_tot.view(B, 1, 1, 1) * q115_ste(self.stem_pat_g, qat).view(1, C, 1, 1)
        x = x + q115_ste(self.stem_pos_b, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        sph = q115_ste(self.stem_ph_w, qat)
        x = F.hardswish(x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, C, 1, 1))

        for blk in self.blocks:
            x = blk(x, ph, ph2, qat=qat)
        x = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * q115_ste(self.final_rms_g, qat).view(1, C, 1, 1)

        p1 = F.linear(x.permute(0, 2, 3, 1).contiguous(), q115_ste(self.pol_w1, qat)).permute(0, 3, 1, 2)
        p1 = p1 + q115_ste(self.pol_pos_b1, qat)[self.orbit_map].permute(2, 0, 1).unsqueeze(0)
        p1 = F.hardswish(p1 + (ph.unsqueeze(1) * q115_ste(self.pol_ph_w1, qat)).view(B, self.pol_h, 1, 1))
        pol_logits = F.linear(
            p1.permute(0, 2, 3, 1).contiguous(),
            q115_ste(self.pol_w2, qat).view(1, self.pol_h),
            q115_ste(self.pol_b2, qat)
        ).reshape(B, 64)

        vparts = [
            x.mean(dim=(2, 3)),
            (x * self.edge_mask).sum(dim=(2, 3)) * (1.0 / 28.0),
            x.amax(dim=(2, 3)),
            glob24,
        ]
        if self.use_lite_pat:
            vparts.extend([p_sums, q24.amax(dim=1, keepdim=True), q24.amin(dim=1, keepdim=True)])
        vin = torch.cat(vparts, dim=1)
        vh = F.hardswish(F.linear(vin, q115_ste(self.val_w1, qat), q115_ste(self.val_b1, qat)))
        vb = F.linear(vh, q115_ste(self.val_w2, qat), q115_ste(self.val_b2, qat))
        if self.use_lite_pat:
            vb = vb + F.linear(p_sums, q115_ste(self.val_skip, qat))
        wb = F.linear(vh, q115_ste(self.win_w2, qat), q115_ste(self.win_b2, qat))
        pbw = phase_buckets_4(empties)
        return 64.0 * torch.tanh((vb * pbw).sum(1)), (wb * pbw).sum(1), pol_logits


@torch.no_grad()
def evaluate_h12(model: OthelloH12Net, va: dict, qat: bool, bs: int = 4096):
    model.eval()
    sq_e = abs_e = pol_ce = mid_sq = 0.0
    t1 = t3 = wc = wt_n = mid_n = 0
    for s in range(0, va["N"], bs):
        e = min(va["N"], s + bs)
        pl, em = va["planes"][s:e].float(), va["empties"][s:e]
        pred, win_l, logits = model(pl, va["glob"][s:e], em, qat=qat)
        yv, mv = va["value"][s:e], va["move"][s:e]
        diff = pred - yv
        sq_e += float(diff.pow(2).sum()); abs_e += float(diff.abs().sum())
        mid = (em >= 14) & (em <= 44)
        if mid.any(): mid_sq += float(diff[mid].pow(2).sum()); mid_n += int(mid.sum())
        lm = pl[:, 3].reshape(-1, 64) > 0.5
        ml = logits.masked_fill(~lm, -1e9)
        pol_ce += float(F.cross_entropy(ml, mv, reduction="sum"))
        t1 += int((ml.argmax(1) == mv).sum())
        t3 += int((ml.topk(3, dim=1).indices == mv.unsqueeze(1)).any(1).sum())
        nz = yv != 0
        wc += int(((win_l[nz] > 0) == (yv[nz] > 0)).sum()); wt_n += int(nz.sum())
    Nv = va["N"]
    return {
        "rmse": math.sqrt(sq_e / Nv), "mid_rmse": math.sqrt(mid_sq / max(1, mid_n)),
        "win_acc": 100.0 * wc / max(1, wt_n), "pol_ce": pol_ce / Nv,
        "pol_top1": 100.0 * t1 / Nv, "pol_top3": 100.0 * t3 / Nv,
    }


def train_one(arch: str, tr: dict, va18: dict, va12: dict, epochs: int, bs: int, max_min: float, out_dir: str):
    device = tr["planes"].device
    is_oracle = (arch == "oracle_big")
    # Per-arch epoch budget so EVERY model finishes 100% full cosine LR decay cleanly in ~4-6 min!
    arch_ep = {"oracle_big": 45, "pure5b": 65, "wide3b_c48": 75, "litepat4b": 70}
    epochs = arch_ep.get(arch, epochs)
    torch.manual_seed(42); np.random.seed(42)
    model = OthelloH12Net(arch).to(device)
    nbytes = model.q115_byte_size()
    nparams = sum(p.numel() for p in model.parameters())
    print(f"\n=== [H12.1:{arch}] epochs={epochs} params={nparams:,} | q115_bytes={nbytes:,} ({nbytes/1024:.3f} KB, <=63.80KB: {nbytes<=65331}) ===", flush=True)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters(): p.requires_grad_(False)
    train_fn = torch.compile(model)

    lr = 4.0e-3 if is_oracle else 8.0e-3
    min_lr = 1.0e-4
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

    def lr_lambda(step):
        warmup = min(400, max(30, total_steps // 18))
        if step < warmup: return float(step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return (min_lr / lr) + (1.0 - min_lr / lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_score, best_state, global_step = 1e9, None, 0
    t_loop = time.time()

    for epoch in range(1, epochs + 1):
        if (time.time() - t_loop) / 60.0 >= max_min:
            print(f"[{arch}] Hit max_min={max_min:.1f}m at epoch {epoch}", flush=True)
            break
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
                pred_v, win_l, pol_l = train_fn(pl, gl, em, qat=use_qat)
            pred_v, win_l, pol_l = pred_v.float(), win_l.float(), pol_l.float()

            loss_v = (F.smooth_l1_loss(pred_v, yv, beta=1.5, reduction="none") * ws).mean()
            y_win = torch.where(yv > 0, torch.ones_like(yv), torch.where(yv < 0, torch.zeros_like(yv), torch.full_like(yv, 0.5)))
            loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * ws).mean()
            legal_m = pl[:, 3].reshape(-1, 64) > 0.5
            ml = pol_l.masked_fill(~legal_m, -1e9)
            loss_p = (F.cross_entropy(ml, mv_aug, reduction="none") * ws).mean()
            loss = loss_v + 1.15 * loss_w + 0.75 * loss_p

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
            m18 = evaluate_h12(ema_model, va18, qat=(not is_oracle))
            comp = 0.65 * m18["rmse"] + 0.35 * m18["mid_rmse"] + 0.45 * m18["pol_ce"]
            mark = ""
            if epoch >= 10 and comp < best_score:
                best_score = comp
                best_state = copy.deepcopy(ema_model.state_dict())
                mark = " *BEST*"
            print(f"  ep={epoch:3d} ({(time.time()-t_loop)/60:.2f}m) | val_d18: RMSE={m18['rmse']:.3f} mid={m18['mid_rmse']:.3f} Win={m18['win_acc']:.2f}% CE={m18['pol_ce']:.3f} Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}%{mark}", flush=True)

    # Evaluate final epoch if broken early by max_min
    m_fin = evaluate_h12(ema_model, va18, qat=(not is_oracle))
    if 0.65 * m_fin["rmse"] + 0.35 * m_fin["mid_rmse"] + 0.45 * m_fin["pol_ce"] < best_score:
        best_state = copy.deepcopy(ema_model.state_dict())

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    m18 = evaluate_h12(ema_model, va18, qat=(not is_oracle))
    m12 = evaluate_h12(ema_model, va12, qat=(not is_oracle))
    out_pt = os.path.join(out_dir, f"h12_{arch}.pt")
    torch.save({"model": ema_model.state_dict(), "arch": arch, "bytes": nbytes, "val_d18": m18, "val_d12": m12}, out_pt)
    t_min = (time.time() - t_loop) / 60.0
    print(f"[SUMMARY:{arch}] train={t_min:.2f}m | bytes={nbytes:,} ({nbytes/1024:.2f}KB) | "
          f"val_d18: RMSE={m18['rmse']:.3f} mid={m18['mid_rmse']:.3f} Win={m18['win_acc']:.2f}% Top1={m18['pol_top1']:.2f}% Top3={m18['pol_top3']:.2f}% | "
          f"val_d12: RMSE={m12['rmse']:.3f} Top1={m12['pol_top1']:.2f}% | saved={out_pt}", flush=True)
    del model, ema_model, train_fn, opt
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", type=str, default="oracle_big,pure5b,wide3b_c48,litepat4b")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--max-min", type=float, default=5.0)
    ap.add_argument("--out-dir", type=str, default="artifacts/v5")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    masks = build_extra_global_masks(device)

    d12 = prep_gpu_v4(load_corpus("data/corpus_d12.bin"), device, masks)
    d18 = prep_gpu_v4(load_corpus("data/corpus_d18.bin"), device, masks)
    d20 = prep_gpu_v4(load_corpus("data/corpus_d20.bin"), device, masks)
    va12 = prep_gpu_v4(load_corpus("data/val_corpus.bin"), device, masks)
    va18 = prep_gpu_v4(load_corpus("data/val_d18.bin"), device, masks)

    emp_all = torch.cat([d12["empties"], d18["empties"], d20["empties"]], dim=0)
    base_w = torch.cat([
        torch.full((d12["N"],), 1.35, device=device),
        torch.full((d18["N"],), 2.5,  device=device),
        torch.full((d20["N"],), 4.0,  device=device),
    ], dim=0)
    late_mid_boost = torch.where((emp_all >= 16.0) & (emp_all <= 30.0), 1.35, 1.0)
    tr = {
        "planes":  torch.cat([d12["planes"],  d18["planes"],  d20["planes"]],  dim=0),
        "glob":    torch.cat([d12["glob"],    d18["glob"],    d20["glob"]],    dim=0),
        "empties": emp_all,
        "move":    torch.cat([d12["move"],    d18["move"],    d20["move"]],    dim=0),
        "value":   torch.cat([d12["value"],   d18["value"],   d20["value"]],   dim=0),
        "weight":  base_w * late_mid_boost,
        "N": d12["N"] + d18["N"] + d20["N"],
    }
    print(f"[H12.1] Prepped {tr['N']:,} train + {va18['N']:,} val_d18 + {va12['N']:,} val_d12 in {time.time()-t0:.1f}s", flush=True)

    for arch in [a.strip() for a in args.archs.split(",") if a.strip()]:
        train_one(arch, tr, va18, va12, args.epochs, args.batch_size, args.max_min, args.out_dir)


if __name__ == "__main__":
    main()
