#!/usr/bin/env python3
"""
Aoi-64 O29N Standalone Native C++ / RDNA4 HIP Trainer — 1T-CPU Golden Reference,
`.pt -> .o29pt` Converter, and `val500_softq.bin` Exporter.

Strictly OFF-GPU & 1-Thread CPU (`HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1`).

Modes:
  1. Default (`--dump-golden`):
     - Verifies exact 117-tensor / 85,642-float layout match against `o29n_train_common.hpp`.
     - Verifies D4-on-raw-bitboard (`apply_d4_bb_np` -> `extract_swar16_np`) == `aug_d4_batch` (`0.0` diff!).
     - Runs exact FP32 forward + `train_v29_int4_export.py` loss + backward on a fixed deterministic
       `B=64` batch (`B_main=48, B_sq=12, B_anc=4`) covering Soft-Q, KD, AuxEG, OpenAnchor, and AuxQW!
     - Writes `/tmp/o29n_grad_golden.bin` (`qat=1`) and `/tmp/o29n_grad_golden_fp32.bin` (`qat=0`)
       in exact `O29NGoldenHeader` (`128 B`, magic `"O29G"`) packed binary format.
  2. `--convert-pt <in.pt> --out-o29pt <out.o29pt>`:
     - Converts any PyTorch O29N/O29C `.pt` checkpoint to native `O29NCkptHeader` (`64 B`, magic `"O29P"`).
  3. `--export-val500-bin <out.bin>`:
     - Exports `VAL500_NPZ` to exact `500 x 84 B = 42,000 B` `SOFTQ_STRUCT` binary for C++.
"""

import argparse
import os
import re
import struct
import sys

# Enforce strictly OFF-GPU & 1T CPU BEFORE importing torch!
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
for p in (
    f"{REPO}/bench",
    f"{REPO}/src",
    f"{REPO}/src/v2",
    f"{REPO}/src/v3",
    f"{REPO}/src/v4",
    f"{REPO}/src/v5",
    f"{REPO}/src/v6",
    f"{REPO}/src/v9",
):
    if p not in sys.path:
        sys.path.insert(0, p)

from train_v3 import build_extra_global_masks
from train_h21_softq import SOFTQ_STRUCT, VAL500_NPZ
from screen_v7g_vs_v7b import (
    TRAIN_REC_DTYPE, V6TRAIN_MAGIC,
    REC_IS_D10, REC_IS_D9, REC_IS_DEEP, REC_EG_OK,
)
from train_v25_swar_export import prep_gpu_v25, apply_d4_bb_np, extract_swar16_np
from screen_v30_int6 import Aoi64V30Mixed, q4_lsq_nf4_per_row_ste_soft
from screen_o30_archs import Aoi64O30Model, O30_CONFIGS, q8_per_tensor_ste_soft, q8_dw_per_orbit_ste_soft
from screen_v28_int8_double import q8_per_row_ste_soft
from screen_v7g_vs_v7b import _as_qat_tensor
from train_v24_export import phase_buckets_6_v24_torch
from train_v29_int4_export import (
    INIT_BLACK_BB, INIT_WHITE_BB, _apply_othello_move_py,
)

MAGIC_O29N_GOLDEN = 0x4739324F  # "O29G"
MAGIC_O29N_CKPT   = 0x5039324F  # "O29P"
EXPECTED_N_TENSORS = 117
EXPECTED_TOTAL_FLOATS = 85642

BF_IS_D10_SQ = 1 << 0
BF_IS_D9_SQ  = 1 << 1
BF_IS_DEEP   = 1 << 2
BF_EG_OK     = 1 << 3
BF_IS_SOFTQ  = 1 << 4
BF_IS_ANCHOR = 1 << 5


K_LAYOUT_NAMES = (
    [
        "pat_c24", "pat_edge", "pat_row2", "pat_d8", "pat_d7",
        "stem_w", "stem_pat_g", "stem_pos_b", "stem_ph_w", "stem_q_g", "glob_w",
        "tick_rms_g", "tick_g", "tick_b", "mid_pos_b",
    ]
    + [
        f"blocks.{b}.{f}"
        for b in range(5)
        for f in ("dw_w", "ax_w", "dw_b", "ph_w", "film_g", "pw1_w", "pw1_b", "pw2_w", "pw2_b", "pw1_nf4_scale", "pw2_nf4_scale")
    ]
    + [
        f"blocks.5.{f}"
        for f in ("dw_w", "ax_w", "dw_b", "ph_w", "film_g", "pw1_w", "pw1_b", "pw2_w", "pw2_b")
    ]
    + [f"se_w1.{s}" for s in range(6)]
    + [f"se_w2.{s}" for s in range(6)]
    + [
        "final_rms_g",
        "pol_w1", "pol_pos_b1", "pol_ph_w1", "pol_film_g1", "pol_xm_w1", "pol_ctx_w2", "pol_w2", "pol_b2",
        "val_skip", "val_w1", "val_b1", "val_film_g", "val_ph_b", "val_w2", "val_b2", "win_w2", "win_b2",
        "f0_lo", "f0_hi", "aux_eg_lo", "aux_eg_hi",
        "aux_qw_fc1.weight", "aux_qw_fc1.bias", "aux_qw_fc2.weight", "aux_qw_fc2.bias",
    ]
)


K_LAYOUT_NAMES_O29P = (
    K_LAYOUT_NAMES[:5]
    + ["pat_c24_delta", "pat_d7_delta", "pat_c24_delta_nf4_scale", "pat_d7_delta_nf4_scale", "pat_film"]
    + K_LAYOUT_NAMES[5:]
)


class O29PPlusModel(Aoi64O30Model):
    """Exact O29P+ (#715 Option B: n_sc=1,029, 64,288 B): se_w1 Q8_ROW + val_w2 Q8_ROW + pol_w1 Q8_1D + P95 pat_delta init."""

    def __init__(self, aux_qw: bool = True):
        super().__init__(O30_CONFIGS["O29N_P2"], aux_qw=aux_qw)

    @torch.no_grad()
    def init_lsq_nf4_scales(self, n_opt_steps: int = 4):
        super().init_lsq_nf4_scales(n_opt_steps=n_opt_steps)
        # Override pat_*_delta scales with exact P95(|w|) matching GPU 24-step binary search (#714)
        for nm in ("pat_c24_delta", "pat_d7_delta"):
            w = getattr(self, nm).detach().float().abs().reshape(-1)
            k = w.numel()
            idx = max(0, min(k - 1, int(np.ceil(0.95 * k)) - 1))
            s = float(torch.sort(w).values[idx].item())
            getattr(self, f"{nm}_nf4_scale").data.fill_(max(s, 1e-7))

    def _run_block_plus(self, blk, x, ph, ph2, g_ctx, rms_g_t, tick_g_t, tick_b_t, se_w1, se_w2, qt):
        B, C = x.shape[0], self.C
        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        xn = x * inv * rms_g_t.view(1, 1, C)
        dw_w = q8_dw_per_orbit_ste_soft(blk.dw_w, qt)
        ax_w = q8_per_tensor_ste_soft(blk.ax_w, qt)
        w4 = torch.cat([dw_w, ax_w[2:3].t()], dim=1)
        W64 = torch.matmul(w4.to(xn.dtype), self.M4_flat.to(xn.dtype)).reshape(C, 64, 64)
        dw_diag_out = torch.bmm(xn.permute(2, 0, 1), W64).permute(1, 2, 0)
        xn8 = xn.view(B, 8, 8, C)
        rs = xn8.sum(dim=2, keepdim=True) * 0.125
        cs = xn8.sum(dim=1, keepdim=True) * 0.125
        gm = xn8.mean(dim=(1, 2))
        ax_out = ((rs + cs) * ax_w[0].view(1, 1, 1, C) + gm.view(B, 1, 1, C) * ax_w[1].view(1, 1, 1, C)).reshape(B, 64, C)
        pre = dw_diag_out + ax_out + q8_per_row_ste_soft(blk.dw_b, qt).view(1, 1, C)
        fg = q8_per_tensor_ste_soft(blk.film_g, qt)
        pw = q8_per_tensor_ste_soft(blk.ph_w, qt)
        gamma = (1.0 + ph.unsqueeze(1) * fg[0] + ph2.unsqueeze(1) * fg[1] + tick_g_t.unsqueeze(0)).unsqueeze(1)
        beta  = (ph.unsqueeze(1) * pw[0] + ph2.unsqueeze(1) * pw[1] + tick_b_t.unsqueeze(0)).unsqueeze(1)
        h = F.hardswish(pre * gamma + beta)
        if blk.lsq_nf4:
            pw1_q = q4_lsq_nf4_per_row_ste_soft(blk.pw1_w, blk.pw1_nf4_scale, self.nf4_lut_f16, self.nf4_mids_f16, qt)
            pw2_q = q4_lsq_nf4_per_row_ste_soft(blk.pw2_w, blk.pw2_nf4_scale, self.nf4_lut_f16, self.nf4_mids_f16, qt)
        else:
            pw1_q = q8_per_row_ste_soft(blk.pw1_w, qt)
            pw2_q = q8_per_row_ste_soft(blk.pw2_w, qt)
        h = F.hardswish(F.linear(h, pw1_q, q8_per_row_ste_soft(blk.pw1_b, qt)))
        y = F.linear(h, pw2_q, q8_per_row_ste_soft(blk.pw2_b, qt))
        ym = y.mean(dim=1)
        se_in = torch.cat([ym, ph.unsqueeze(1), ph2.unsqueeze(1), g_ctx], dim=1)
        # O29P+: se_w1 restored to Q8_ROW (4 scales/blk)!
        sh = F.hardswish(F.linear(se_in, q8_per_row_ste_soft(se_w1, qt)))
        gate = torch.sigmoid(F.linear(sh, q8_per_tensor_ste_soft(se_w2, qt))).unsqueeze(1)
        return x + y * (2.0 * gate)

    def forward(self, swar16, glob24, empties, eg7, qat=False, return_aux: bool = False):
        B, C = swar16.shape[0], self.C
        qt = _as_qat_tensor(qat, swar16.device)
        ph = glob24[:, 1]
        ph2 = ph * ph
        p_sums, q_ch14, q_ch15 = self.compute_pat_sums(swar16, empties, ph, ph2, qt)
        pat_tot = p_sums.sum(dim=1)
        c24s_max = q_ch14.amax(dim=1, keepdim=True)
        c24s_min = q_ch14.amin(dim=1, keepdim=True)
        c24m_max = q_ch15.amax(dim=1, keepdim=True)
        c24m_min = q_ch15.amin(dim=1, keepdim=True)
        aux32 = torch.cat([glob24, p_sums, c24s_max, c24s_min, ph2.unsqueeze(1)], dim=1)
        g_ctx = torch.tanh(F.linear(aux32, q8_per_tensor_ste_soft(self.glob_w, qt)))

        pl16_cl = swar16.reshape(B, 16, 64).permute(0, 2, 1)
        sqg = q8_per_row_ste_soft(self.stem_q_g, qt)
        x = F.linear(pl16_cl, q8_per_tensor_ste_soft(self.stem_w, qt))
        x = x + pat_tot.view(B, 1, 1) * q8_per_row_ste_soft(self.stem_pat_g, qt).view(1, 1, C)
        x = x + q_ch14[:, self.sq_q].unsqueeze(2) * sqg[0].view(1, 1, C) + q_ch15[:, self.sq_q].unsqueeze(2) * sqg[1].view(1, 1, C)
        x = x + q8_per_tensor_ste_soft(self.stem_pos_b, qt)[self.orbit_map64].unsqueeze(0)
        sph = q8_per_row_ste_soft(self.stem_ph_w, qt)
        x = x + (ph.unsqueeze(1) * sph[0] + ph2.unsqueeze(1) * sph[1]).view(B, 1, C)
        x = F.hardswish(x)

        mpb = q8_per_tensor_ste_soft(self.mid_pos_b, qt)
        trms_q = q8_per_tensor_ste_soft(self.tick_rms_g, qt)
        tg_q   = q8_per_tensor_ste_soft(self.tick_g, qt)
        tb_q   = q8_per_tensor_ste_soft(self.tick_b, qt)
        for t_idx in range(self.N_TICKS):
            x = self._run_block_plus(
                self.blocks[t_idx], x, ph, ph2, g_ctx,
                trms_q[t_idx], tg_q[t_idx], tb_q[t_idx],
                self.se_w1[t_idx], self.se_w2[t_idx], qt,
            )
            if t_idx == 2:
                x = x + mpb[0][self.orbit_map64].unsqueeze(0) + ph.view(B, 1, 1) * mpb[1][self.orbit_map64].unsqueeze(0)

        inv_f = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        xf = x * inv_f * q8_per_row_ste_soft(self.final_rms_g, qt).view(1, 1, C)
        xm  = xf.mean(dim=1)
        xem = (xf * self.edge_mask64).sum(dim=1) * (1.0 / 28.0)
        xmx = xf.amax(dim=1)

        pb6 = phase_buckets_6_v24_torch(empties)
        w_early = (pb6[:, 0] + pb6[:, 1] + pb6[:, 2]).view(B, 1, 1)
        w_late  = (pb6[:, 3] + pb6[:, 4] + pb6[:, 5]).view(B, 1, 1)

        # O29P+: pol_w1 uses Q8_1D (1 scale, -31 scales!)
        p1 = F.linear(xf, q8_per_tensor_ste_soft(self.pol_w1, qt))
        pfg = q8_per_row_ste_soft(self.pol_film_g1, qt)
        pph = q8_per_row_ste_soft(self.pol_ph_w1, qt)
        ppb = q8_per_tensor_ste_soft(self.pol_pos_b1, qt)
        gp = (1.0 + ph.unsqueeze(1) * pfg[0] + ph2.unsqueeze(1) * pfg[1]).unsqueeze(1)
        bp = (ph.unsqueeze(1) * pph[0] + ph2.unsqueeze(1) * pph[1]).unsqueeze(1)
        bp = bp + w_early * ppb[0][self.orbit_map64].unsqueeze(0) + w_late * ppb[1][self.orbit_map64].unsqueeze(0)
        phid = F.hardswish(p1 * gp + bp)

        s_pol = torch.tanh(F.linear(xm, q8_per_row_ste_soft(self.pol_xm_w1, qt)))
        pw2_eff = torch.matmul(pb6, q8_per_tensor_ste_soft(self.pol_w2, qt)) + F.linear(
            torch.cat([s_pol, g_ctx], dim=1), q8_per_tensor_ste_soft(self.pol_ctx_w2, qt)
        )
        pb2_eff = (pb6 * q8_per_row_ste_soft(self.pol_b2, qt).unsqueeze(0)).sum(dim=1, keepdim=True)
        pol_logits = (phid * pw2_eff.unsqueeze(1)).sum(dim=-1) + pb2_eff

        gl33 = torch.cat([glob24, p_sums, c24s_max, c24s_min, c24m_max, c24m_min], dim=1)
        vin = torch.cat([xm, xem, xmx, gl33], dim=1)
        vpre = F.linear(vin, q8_per_row_ste_soft(self.val_w1, qt), q8_per_row_ste_soft(self.val_b1, qt))
        vfg = q8_per_row_ste_soft(self.val_film_g, qt)
        vpb = q8_per_row_ste_soft(self.val_ph_b, qt)
        vpre = vpre * (1.0 + ph.unsqueeze(1) * vfg[0] + ph2.unsqueeze(1) * vfg[1]) + (
            ph.unsqueeze(1) * vpb[0] + ph2.unsqueeze(1) * vpb[1]
        )
        vh = F.hardswish(vpre)
        # O29P+: val_w2 restored to Q8_ROW (6 scales)!
        vb = F.linear(vh, q8_per_row_ste_soft(self.val_w2, qt), q8_per_row_ste_soft(self.val_b2, qt))
        vsk = F.linear(p_sums, q8_per_tensor_ste_soft(self.val_skip, qt))
        wb = F.linear(vh, q8_per_tensor_ste_soft(self.win_w2, qt), q8_per_row_ste_soft(self.win_b2, qt))
        vv_delta = ((vb + vsk) * pb6).sum(dim=1)
        win_out = (wb * pb6).sum(dim=1)

        eg12 = torch.cat([p_sums, eg7], dim=1)
        t_f0 = torch.clamp((empties - 14.0) * (1.0 / 28.0), 0.0, 1.0)
        f0 = (1.0 - t_f0) * (eg12 @ q8_per_row_ste_soft(self.f0_lo, qt)) + t_f0 * (eg12 @ q8_per_row_ste_soft(self.f0_hi, qt))
        val_out = 64.0 * torch.tanh(f0 * (1.0 / 64.0) + vv_delta)

        t_eg = torch.clamp((empties - 10.0) * (1.0 / 16.0), 0.0, 1.0)
        aux_eg = (1.0 - t_eg) * (eg12 @ self.aux_eg_lo) + t_eg * (eg12 @ self.aux_eg_hi)
        if not return_aux:
            return val_out, win_out, pol_logits, aux_eg
        aux_out = {}
        if self.use_aux_qw:
            qw = self.aux_qw_fc2(F.hardswish(self.aux_qw_fc1(xf)))
            aux_out["q_sq"] = qw[:, :, 0]
            aux_out["w_sq"] = qw[:, :, 1]
        return val_out, win_out, pol_logits, aux_eg, aux_out


def verify_layout_against_header(model, o29p: bool = False):
    """Assert K_LAYOUT_NAMES matches BOTH `o29n_train_common.hpp` AND `model.named_parameters()` 1:1!"""
    hdr_path = f"{REPO}/src/v9/train_v29_hip/o29n_train_common.hpp"
    txt = open(hdr_path, "r").read()
    param_dict = dict(model.named_parameters())
    names = K_LAYOUT_NAMES_O29P if o29p else K_LAYOUT_NAMES
    exp_n = 122 if o29p else EXPECTED_N_TENSORS
    exp_f = 89494 if o29p else EXPECTED_TOTAL_FLOATS

    assert len(names) == exp_n, f"K_LAYOUT_NAMES len {len(names)} != {exp_n}"
    assert set(names) == set(param_dict.keys()), (
        f"Param set mismatch: extra={set(param_dict.keys()) - set(names)} "
        f"missing={set(names) - set(param_dict.keys())}"
    )
    total_floats = sum(param_dict[nm].numel() for nm in names)
    assert total_floats == exp_f, f"Total floats mismatch: {total_floats} != {exp_f}"

    pos = txt.find("struct O29NParamLayout")
    assert pos != -1
    for idx, nm in enumerate(names):
        needle = f'"{nm}"'
        found = txt.find(needle, pos)
        assert found != -1, f"Param #{idx} ({nm}) not found in order in o29n_train_common.hpp!"
        pos = found + len(needle)
    tag = "O29P" if o29p else "O29N"
    print(f"[{tag} LAYOUT VERIFIED] Exact 1:1 K_LAYOUT match: {len(names)} tensors, {total_floats:,} FP32 floats!", flush=True)


def pack_params_flat(model, o29p: bool = False) -> np.ndarray:
    names = K_LAYOUT_NAMES_O29P if o29p else K_LAYOUT_NAMES
    exp_f = 89494 if o29p else EXPECTED_TOTAL_FLOATS
    pdict = dict(model.named_parameters())
    chunks = [pdict[nm].detach().float().cpu().contiguous().numpy().reshape(-1) for nm in names]
    arr = np.concatenate(chunks, axis=0).astype(np.float32)
    assert arr.size == exp_f
    return arr


def pack_grads_flat(model, o29p: bool = False) -> np.ndarray:
    names = K_LAYOUT_NAMES_O29P if o29p else K_LAYOUT_NAMES
    exp_f = 89494 if o29p else EXPECTED_TOTAL_FLOATS
    pdict = dict(model.named_parameters())
    chunks = []
    for nm in names:
        p = pdict[nm]
        if p.grad is None:
            chunks.append(np.zeros(p.numel(), dtype=np.float32))
        else:
            g = p.grad.detach().float().cpu().contiguous().numpy().reshape(-1)
            assert np.all(np.isfinite(g)), f"Non-finite gradient in {nm}!"
            chunks.append(g)
    arr = np.concatenate(chunks, axis=0).astype(np.float32)
    assert arr.size == exp_f
    return arr


def export_val500_softq_bin(out_path: str):
    npz = dict(np.load(VAL500_NPZ))
    P = npz["P"].astype(np.uint64)
    O = npz["O"].astype(np.uint64)
    mv = npz["bm_val18"].astype(np.int8)
    val = npz["val_val18"].astype(np.int8)
    emp = npz["emp"].astype(np.uint8)
    q = npz["q_d16"].astype(np.int8).reshape(len(P), 64)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        for i in range(len(P)):
            f.write(SOFTQ_STRUCT.pack(int(P[i]), int(O[i]), int(mv[i]), int(val[i]), int(emp[i]), 0, *q[i].tolist()))
    os.replace(tmp, out_path)
    sz = os.path.getsize(out_path)
    assert sz == len(P) * 84
    print(f"[VAL500 BIN] Exported {len(P)} records -> {out_path} ({sz:,} B)", flush=True)


def convert_pt_to_o29pt(in_pt: str, out_o29pt: str, seed: int = 777):
    torch.manual_seed(seed)
    model = Aoi64V30Mixed(48, 96, [4, 4, 4, 4, 4, 8], n_se=6, nf4=True, lsq_nf4=True, aux_qw=True, aux_b3=False)
    verify_layout_against_header(model)
    ck = torch.load(in_pt, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    missing, unexpected = model.load_state_dict(sd, strict=False)
    has_nf4_in_pt = not any(k.endswith("_nf4_scale") for k in missing)
    if not has_nf4_in_pt:
        model.init_lsq_nf4_scales(n_opt_steps=4)
        print(f"  [convert-pt] Initialized missing LSQ-NF4 scales via 4-step MSE s*!", flush=True)
    flat = pack_params_flat(model)
    epoch = int(ck.get("best_ep", ck.get("ep", 0))) if isinstance(ck, dict) else 0
    hdr = struct.pack(
        "<IIiiiiii8i",
        MAGIC_O29N_CKPT, 1, EXPECTED_N_TENSORS, EXPECTED_TOTAL_FLOATS,
        epoch, 0, 0, 1,
        0, 0, 0, 0, 0, 0, 0, 0,
    )
    assert len(hdr) == 64
    os.makedirs(os.path.dirname(os.path.abspath(out_o29pt)), exist_ok=True)
    tmp = out_o29pt + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(flat.tobytes())
    os.replace(tmp, out_o29pt)
    print(
        f"[CONVERT-PT] {in_pt} -> {out_o29pt} ({os.path.getsize(out_o29pt):,} B | "
        f"missing={len(missing)} unexpected={len(unexpected)} epoch={epoch})",
        flush=True,
    )


def sample_diverse_v6train_rows(v6_path: str, n_rows: int = 48) -> np.ndarray:
    """Read a small deterministic set of diverse rows from .v6train without loading whole file."""
    with open(v6_path, "rb") as f:
        hdr = f.read(64)
        magic, ver, total = struct.unpack_from("<IIQ", hdr, 0)
        assert magic == V6TRAIN_MAGIC
        total_bal = min(int(total), 1397409)
        # Scan a deterministic stride of 4,096 candidates to get a rich mix of all flag combinations!
        cand_idx = np.linspace(0, total_bal - 1, 4096, dtype=np.int64)
        cands = np.empty(len(cand_idx), dtype=TRAIN_REC_DTYPE)
        for k, idx in enumerate(cand_idx):
            f.seek(64 + int(idx) * 240)
            cands[k] = np.frombuffer(f.read(240), dtype=TRAIN_REC_DTYPE, count=1)[0]

    fl = cands["flags"]
    em = cands["empties"]
    buckets = [
        np.where(((fl & REC_IS_D10) != 0) & (em >= 10) & (em <= 26) & ((fl & REC_EG_OK) != 0))[0],
        np.where(((fl & REC_IS_D10) != 0) & (em > 26))[0],
        np.where(((fl & REC_IS_D9) != 0) & ((fl & REC_IS_D10) == 0))[0],
        np.where(((fl & REC_IS_DEEP) != 0) & ((fl & (REC_IS_D10 | REC_IS_D9)) == 0))[0],
        np.where(((fl & REC_EG_OK) != 0) & (em >= 10) & (em <= 26))[0],
        np.where(em <= 14)[0],
        np.where((em > 14) & (em <= 18))[0],
        np.arange(len(cands)),
    ]
    chosen = []
    seen = set()
    for b in buckets:
        take = 0
        for i in b:
            ii = int(i)
            if ii not in seen:
                seen.add(ii)
                chosen.append(ii)
                take += 1
                if len(chosen) >= n_rows or take >= 8:
                    break
        if len(chosen) >= n_rows:
            break
    assert len(chosen) == n_rows
    return cands[chosen].copy()


def sample_softq_rows(sq_path: str, n_rows: int = 12) -> np.ndarray:
    sz = os.path.getsize(sq_path)
    total = sz // 84
    dt = np.dtype([
        ("P", "<u8"), ("O", "<u8"), ("move", "i1"), ("value", "i1"),
        ("empties", "u1"), ("flags", "u1"), ("q", "i1", (64,)),
    ])
    idxs = np.linspace(0, total - 1, n_rows, dtype=np.int64)
    out = np.empty(n_rows, dtype=dt)
    with open(sq_path, "rb") as f:
        for k, idx in enumerate(idxs):
            f.seek(int(idx) * 84)
            out[k] = np.frombuffer(f.read(84), dtype=dt, count=1)[0]
    return out


def apply_d4_sq_py(sq: int, sym: int) -> int:
    r, c = sq >> 3, sq & 7
    if sym & 4:
        r, c = c, r
    if sym & 2:
        r = 7 - r
    if sym & 1:
        c = 7 - c
    return r * 8 + c


def apply_d4_plane64_np(mat64: np.ndarray, sym: int) -> np.ndarray:
    """Apply D4 symmetry (bit2=transpose, bit1=vflip, bit0=hflip) to [64] -> [64]."""
    g = mat64.reshape(8, 8)
    if sym & 4:
        g = g.T
    if sym & 2:
        g = g[::-1, :]
    if sym & 1:
        g = g[:, ::-1]
    return g.reshape(64).copy()


def dump_golden_parity(
    out_path: str,
    qat: int,
    init_pt: str,
    v6_path: str,
    sq_path: str,
    B_main: int = 48,
    B_sq: int = 12,
    B_anc: int = 4,
    o29p: bool = False,
):
    device = torch.device("cpu")
    masks = build_extra_global_masks(device)

    torch.manual_seed(2901)
    np.random.seed(2901)
    if o29p:
        model = O29PPlusModel(aux_qw=True).to(device)
    else:
        model = Aoi64V30Mixed(48, 96, [4, 4, 4, 4, 4, 8], n_se=6, nf4=True, lsq_nf4=True, aux_qw=True, aux_b3=False).to(device)
    verify_layout_against_header(model, o29p=o29p)

    if init_pt and os.path.isfile(init_pt):
        ck = torch.load(init_pt, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        missing, _ = model.load_state_dict(sd, strict=False)
        with torch.no_grad():
            if o29p:
                if "pat_c24_delta" in missing:
                    model.pat_c24_delta.normal_(0.0, 0.08)
                if "pat_d7_delta" in missing:
                    model.pat_d7_delta.normal_(0.0, 0.08)
                if "pat_film" in missing:
                    model.pat_film.normal_(0.0, 0.15)
            if model.aux_eg_lo.abs().max() < 1e-6:
                model.aux_eg_lo.normal_(0.0, 0.05)
                model.aux_eg_hi.normal_(0.0, 0.05)
        if any(k.endswith("_nf4_scale") for k in missing):
            model.init_lsq_nf4_scales(n_opt_steps=4)
    else:
        with torch.no_grad():
            for _, p in model.named_parameters():
                if p.abs().max() < 1e-6:
                    p.normal_(0.0, 0.05)
        model.init_lsq_nf4_scales(n_opt_steps=4)

    # Keep ALL 117 tensors requiring grad (including f0_lo, f0_hi) so backward parity tests all 117/117!
    for _, p in model.named_parameters():
        p.requires_grad_(True)
    model.train()

    # Build deterministic B_tot = B_main + B_sq + B_anc raw pre-D4 batch
    recs_m = sample_diverse_v6train_rows(v6_path, B_main)
    recs_s = sample_softq_rows(sq_path, B_sq)
    # Build exact 18 proven exact-draw emp=58..60 opening boards
    anc_seen = set()
    anc_Ps, anc_Os = [], []
    def _add_anc(p: int, o: int):
        if (p, o) not in anc_seen:
            anc_seen.add((p, o))
            anc_Ps.append(np.uint64(p)); anc_Os.append(np.uint64(o))
    p0, o0 = int(INIT_BLACK_BB), int(INIT_WHITE_BB)
    _add_anc(p0, o0); _add_anc(o0, p0)
    ply1 = []
    for sq in range(64):
        res = _apply_othello_move_py(p0, o0, sq)
        if res is not None:
            _add_anc(res[0], res[1]); ply1.append(res)
    for p1, o1 in ply1:
        for sq in range(64):
            res = _apply_othello_move_py(p1, o1, sq)
            if res is not None:
                _add_anc(res[0], res[1])
    assert len(anc_Ps) == 18 and B_anc <= len(anc_Ps)
    anc_P = np.array(anc_Ps, dtype=np.uint64)
    anc_O = np.array(anc_Os, dtype=np.uint64)

    B_tot = B_main + B_sq + B_anc
    P_raw     = np.zeros(B_tot, dtype=np.uint64)
    O_raw     = np.zeros(B_tot, dtype=np.uint64)
    sym_arr   = np.array([(i * 5 + 3) & 7 for i in range(B_tot)], dtype=np.uint8)
    flags_arr = np.zeros(B_tot, dtype=np.uint8)
    move_raw  = np.zeros(B_tot, dtype=np.int32)
    y_val     = np.zeros(B_tot, dtype=np.float32)
    w_val     = np.zeros(B_tot, dtype=np.float32)
    w_pol     = np.zeros(B_tot, dtype=np.float32)
    w_eg      = np.zeros(B_tot, dtype=np.float32)
    t_val     = np.zeros(B_tot, dtype=np.float32)
    t_val_w   = np.zeros(B_tot, dtype=np.float32)
    t_win     = np.zeros(B_tot, dtype=np.float32)
    t_pol_raw = np.zeros((B_tot, 64), dtype=np.float32)
    q_s_raw   = np.full((B_tot, 64), -127.0, dtype=np.float32)

    end_downw, mid_upw = 0.80, 1.35
    for i in range(B_main):
        r = recs_m[i]
        P_raw[i] = np.uint64(r["P"])
        O_raw[i] = np.uint64(r["O"])
        flags_arr[i] = np.uint8(int(r["flags"]) & (BF_IS_D10_SQ | BF_IS_D9_SQ | BF_IS_DEEP | BF_EG_OK))
        move_raw[i] = int(r["move"])
        y_val[i] = float(r["value"])
        em = int(r["empties"])
        wv = float(r["w_val"]); wp = float(r["w_pol"]); we = float(r["w_val"])
        if em <= 14:
            wv *= end_downw; wp *= end_downw
        elif em <= 18:
            m = 0.5 * (1.0 + end_downw)
            wv *= m; wp *= m
        elif em >= 22:
            wv *= mid_upw; wp *= (0.60 + 0.40 * mid_upw)
        w_val[i] = wv; w_pol[i] = wp; w_eg[i] = we
        t_val[i] = float(r["t_val"])
        t_val_w[i] = float(r["t_val_w"])
        t_win[i] = float(r["t_win"])
        t_pol_raw[i] = r["t_pol"].view(np.float16).astype(np.float32)
        q_s_raw[i]   = r["q_soft"].astype(np.float32)

    for j in range(B_sq):
        dst = B_main + j
        r = recs_s[j]
        P_raw[dst] = np.uint64(r["P"])
        O_raw[dst] = np.uint64(r["O"])
        flags_arr[dst] = np.uint8(BF_IS_SOFTQ)
        move_raw[dst] = int(r["move"])
        y_val[dst] = float(r["value"])
        w_val[dst] = 1.0; w_pol[dst] = 1.0; w_eg[dst] = 1.0
        q_s_raw[dst] = r["q"].astype(np.float32)

    for k in range(B_anc):
        dst = B_main + B_sq + k
        P_raw[dst] = anc_P[k]
        O_raw[dst] = anc_O[k]
        flags_arr[dst] = np.uint8(BF_IS_ANCHOR)
        move_raw[dst] = 0
        y_val[dst] = 0.0
        w_val[dst] = 1.0; w_pol[dst] = 0.0; w_eg[dst] = 0.0

    # Apply D4 symmetry to raw (P, O, move, t_pol, q_soft) — EXACTLY as GPU HIP kernel will!
    P_aug = np.array([apply_d4_bb_np(int(P_raw[i]), int(sym_arr[i])) for i in range(B_tot)], dtype=np.uint64)
    O_aug = np.array([apply_d4_bb_np(int(O_raw[i]), int(sym_arr[i])) for i in range(B_tot)], dtype=np.uint64)
    mv_aug = np.array([apply_d4_sq_py(int(move_raw[i]), int(sym_arr[i])) for i in range(B_tot)], dtype=np.int64)
    tp_aug = np.stack([apply_d4_plane64_np(t_pol_raw[i], int(sym_arr[i])) for i in range(B_tot)], axis=0)
    qs_aug = np.stack([apply_d4_plane64_np(q_s_raw[i], int(sym_arr[i])) for i in range(B_tot)], axis=0)
    emps = np.array([64 - bin(int(P_aug[i] | O_aug[i])).count("1") for i in range(B_tot)], dtype=np.float32)

    # Verify D4-on-bitboards == D4-on-SWAR16 tensor (0.0 max diff!)
    raw_d_aug = {
        "P": torch.from_numpy(P_aug.view(np.int64).copy()),
        "O": torch.from_numpy(O_aug.view(np.int64).copy()),
        "move": torch.from_numpy(mv_aug.copy()),
        "value": torch.from_numpy(y_val.copy()),
        "empties": torch.from_numpy(emps.copy()),
    }
    d_aug = prep_gpu_v25(raw_d_aug, P_aug, O_aug, device, masks)
    sw_raw_check = torch.from_numpy(extract_swar16_np(P_raw, O_raw)).float()
    sym_t = torch.from_numpy(sym_arr.astype(np.int64))
    mt, mv_f, mh = (sym_t & 4) != 0, (sym_t & 2) != 0, (sym_t & 1) != 0
    sw_ten_aug = torch.where(mt[:, None, None, None], sw_raw_check.transpose(2, 3), sw_raw_check)
    sw_ten_aug = torch.where(mv_f[:, None, None, None], sw_ten_aug.flip(2), sw_ten_aug)
    sw_ten_aug = torch.where(mh[:, None, None, None], sw_ten_aug.flip(3), sw_ten_aug)
    d4_sw_diff = float((d_aug["swar16"].float() - sw_ten_aug).abs().max())
    assert d4_sw_diff == 0.0, f"D4 bitboard vs tensor SWAR-16 mismatch: {d4_sw_diff}!"

    # Also compute exact FP32 SWAR-16 (no FP16 truncation!) vs prep_gpu_v25 FP16 SWAR-16 check
    sw_cat = d_aug["swar16"].float()
    gl_cat = d_aug["glob"].float()
    em_cat = d_aug["empties"].float()
    eg_cat = d_aug["eg7"].float()

    # Exact O29NLossConfig defaults from `o29n_train_common.hpp`!
    pol_v9_mult   = 1.08
    kd_val_mult   = 1.00
    kd_win_w      = 0.22
    w_sq          = 0.25
    open_anchor_w = 0.08
    w_aux_qw      = 0.12
    T_kl          = 1.25
    T_kl2         = T_kl * T_kl
    use_aux_qw    = 1

    qt = torch.tensor(1.0 if qat else 0.0, dtype=torch.float32)
    pv_all, wl_all, pol_all, peg_all, aux_dict = model(sw_cat, gl_cat, em_cat, eg_cat, qat=qt, return_aux=True)

    Bp, Bs, Ba = B_main, B_sq, B_anc
    pred_v = pv_all[:Bp]; win_l = wl_all[:Bp]; pol_l = pol_all[:Bp]; pred_eg = peg_all[:Bp]
    yv_t   = torch.from_numpy(y_val[:Bp])
    wv_t   = torch.from_numpy(w_val[:Bp])
    wp_t   = torch.from_numpy(w_pol[:Bp])
    weg_t  = torch.from_numpy(w_eg[:Bp])
    tv_t   = torch.from_numpy(t_val[:Bp])
    tvw_t  = torch.from_numpy(t_val_w[:Bp])
    tw_t   = torch.from_numpy(t_win[:Bp])
    em_m   = em_cat[:Bp]
    fl_m   = torch.from_numpy(flags_arr[:Bp].astype(np.int64))
    is_d10 = (fl_m & BF_IS_D10_SQ) != 0
    is_d9  = (fl_m & BF_IS_D9_SQ) != 0
    is_deep= (fl_m & BF_IS_DEEP) != 0
    eg_ok  = (fl_m & BF_EG_OK) != 0
    mv_m   = torch.from_numpy(mv_aug[:Bp])
    tp_m_f = torch.from_numpy(tp_aug[:Bp])
    qs_m_f = torch.from_numpy(qs_aug[:Bp])

    loss_v = (F.smooth_l1_loss(pred_v, yv_t, beta=1.5, reduction="none") * wv_t).mean()
    y_win = torch.where(yv_t > 0, torch.ones_like(yv_t), torch.where(yv_t < 0, torch.zeros_like(yv_t), torch.full_like(yv_t, 0.5)))
    loss_w = (F.binary_cross_entropy_with_logits(win_l, y_win, reduction="none") * wv_t).mean()
    loss_vw_cons = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(pred_v.detach() * 0.25), reduction="none") * wv_t).mean() * 0.08
    loss_kd_v = (F.smooth_l1_loss(pred_v, tv_t, beta=2.0, reduction="none") * wv_t * (tvw_t * kd_val_mult)).mean()
    loss_kd_w = (F.binary_cross_entropy_with_logits(win_l, torch.sigmoid(tw_t), reduction="none") * wv_t * kd_win_w).mean()
    eg_m = ((em_m >= 10.0) & (em_m <= 26.0) & eg_ok).float()
    loss_eg = (F.smooth_l1_loss(pred_eg, yv_t, beta=2.0, reduction="none") * weg_t * eg_m).sum() / (eg_m.sum() + 1e-6)

    legal_m = sw_cat[:Bp, 2].reshape(-1, 64) > 0.5
    ml = pol_l.masked_fill(~legal_m, -1e9)
    log_p_s1 = F.log_softmax(ml, dim=1)
    tp_m = tp_m_f.masked_fill(~legal_m, -1e9)
    log_p_st = F.log_softmax(ml / T_kl, dim=1)
    p_t = F.softmax(tp_m / T_kl, dim=1)
    kl_kd = torch.where(legal_m, p_t * (torch.log(p_t.clamp_min(1e-8)) - log_p_st), torch.zeros_like(p_t)).sum(dim=1) * T_kl2

    has_any_sq = is_d10 | is_d9
    q_valid = legal_m & (qs_m_f > -100.0) & has_any_sq.unsqueeze(1)
    q_max = qs_m_f.masked_fill(~q_valid, -1e9).amax(dim=1, keepdim=True)
    adv = (qs_m_f - q_max).masked_fill(~q_valid, 0.0)
    p_sq18 = F.softmax((adv / 1.8).masked_fill(~q_valid, -1e9), dim=1)
    kl_sq18 = torch.where(q_valid, p_sq18 * (torch.log(p_sq18.clamp_min(1e-8)) - log_p_s1), torch.zeros_like(p_sq18)).sum(dim=1)
    p_sq20 = F.softmax((adv / 2.0).masked_fill(~q_valid, -1e9), dim=1)
    kl_sq20 = torch.where(q_valid, p_sq20 * (torch.log(p_sq20.clamp_min(1e-8)) - log_p_s1), torch.zeros_like(p_sq20)).sum(dim=1)
    opt_m = q_valid & (adv >= -1e-4)
    pol_opt = (pol_l * opt_m.float()).sum(dim=1, keepdim=True) / opt_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    reg_loss = (F.smooth_l1_loss(pol_l - pol_opt, adv.clamp(-16.0, 0.0) * 0.5, beta=1.0, reduction="none") * q_valid.float()).sum(dim=1) / q_valid.float().sum(dim=1).clamp_min(1.0)

    ce_raw = F.cross_entropy(ml, mv_m, reduction="none")
    f_d10 = is_d10.float(); f_d9 = is_d9.float(); f_non = (1.0 - f_d10 - f_d9).clamp_min(0.0)
    pol_per_b = (
        f_d10 * (0.65 * kl_sq18 + 0.25 * reg_loss + 0.95 * kl_kd)
        + f_d9 * (0.15 * kl_sq20 + 1.05 * kl_kd)
        + f_non * (1.05 * kl_kd)
        + is_deep.float() * (0.30 * ce_raw)
    )
    loss_pol = pol_v9_mult * (pol_per_b * wp_t).mean()
    loss_main = loss_v + loss_kd_v + 1.20 * loss_w + loss_vw_cons + loss_kd_w + loss_pol + 0.18 * loss_eg

    # SoftQ branch [Bp .. Bp+Bs-1]
    spv = pv_all[Bp:Bp+Bs]; swl = wl_all[Bp:Bp+Bs]; spol = pol_all[Bp:Bp+Bs]; speg = peg_all[Bp:Bp+Bs]
    syv = torch.from_numpy(y_val[Bp:Bp+Bs])
    sem = em_cat[Bp:Bp+Bs]
    sq_q_flat = torch.from_numpy(qs_aug[Bp:Bp+Bs])
    sleg = sw_cat[Bp:Bp+Bs, 2].reshape(-1, 64) > 0.5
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
    loss_sq = w_sq * (sloss_v + 1.20 * sloss_w + sloss_cons + 1.10 * skl_sq20.mean() + 0.35 * sreg.mean() + 0.18 * sloss_eg)

    # Opening anchor branch [Bp+Bs .. B_tot-1]
    apv = pv_all[Bp+Bs:]; awl = wl_all[Bp+Bs:]
    aloss_v = F.smooth_l1_loss(apv, torch.zeros_like(apv), beta=0.5)
    aloss_w = F.binary_cross_entropy_with_logits(awl, torch.full_like(awl, 0.5))
    loss_anc = open_anchor_w * (aloss_v + 1.20 * aloss_w)

    # AuxQW branch
    q_sq_m = aux_dict["q_sq"][:Bp].float(); w_sq_m = aux_dict["w_sq"][:Bp].float()
    yw_sq = torch.where(qs_m_f > 0, torch.ones_like(qs_m_f), torch.where(qs_m_f < 0, torch.zeros_like(qs_m_f), torch.full_like(qs_m_f, 0.5)))
    qf_cnt = q_valid.float().sum().clamp_min(1.0)
    l_aq = (F.smooth_l1_loss(q_sq_m, qs_m_f, beta=2.0, reduction="none") * q_valid.float()).sum() / qf_cnt
    l_aw = (F.binary_cross_entropy_with_logits(w_sq_m, yw_sq, reduction="none") * q_valid.float()).sum() / qf_cnt

    q_sq_s = aux_dict["q_sq"][Bp:Bp+Bs].float(); w_sq_s = aux_dict["w_sq"][Bp:Bp+Bs].float()
    syw_sq = torch.where(sq_q_flat > 0, torch.ones_like(sq_q_flat), torch.where(sq_q_flat < 0, torch.zeros_like(sq_q_flat), torch.full_like(sq_q_flat, 0.5)))
    sq_cnt = sq_v.float().sum().clamp_min(1.0)
    sl_aq = (F.smooth_l1_loss(q_sq_s, sq_q_flat, beta=2.0, reduction="none") * sq_v.float()).sum() / sq_cnt
    sl_aw = (F.binary_cross_entropy_with_logits(w_sq_s, syw_sq, reduction="none") * sq_v.float()).sum() / sq_cnt
    loss_aux_qw = w_aux_qw * (0.20 * l_aq + 0.50 * l_aw + w_sq * (0.20 * sl_aq + 0.50 * sl_aw))

    loss_total = loss_main + loss_sq + loss_anc + loss_aux_qw

    model.zero_grad(set_to_none=True)
    loss_total.backward()

    params_flat = pack_params_flat(model, o29p=o29p)
    grads_flat  = pack_grads_flat(model, o29p=o29p)

    exp_n = 122 if o29p else EXPECTED_N_TENSORS
    exp_f = 89494 if o29p else EXPECTED_TOTAL_FLOATS
    n_lsq = 12 if o29p else 10
    n_nonzero_tensors = 0
    for nm, p in model.named_parameters():
        gn = float(p.grad.detach().norm()) if p.grad is not None else 0.0
        if gn > 0.0:
            n_nonzero_tensors += 1
    expected_nz = exp_n if qat else (exp_n - n_lsq)
    assert n_nonzero_tensors == expected_nz, f"Active grad tensors {n_nonzero_tensors} != {expected_nz}"

    hdr = struct.pack(
        "<IIiiiiii8fi15i",
        MAGIC_O29N_GOLDEN, 1,
        B_main, B_sq, B_anc, int(qat),
        exp_n, exp_f,
        float(loss_total.item()),
        float(pol_v9_mult), float(kd_val_mult), float(kd_win_w),
        float(w_sq), float(open_anchor_w), float(w_aux_qw), float(T_kl),
        int(use_aux_qw),
        *([0] * 15),
    )
    assert len(hdr) == 128

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(P_raw.astype("<u8").tobytes())
        f.write(O_raw.astype("<u8").tobytes())
        f.write(sym_arr.astype("u1").tobytes())
        f.write(flags_arr.astype("u1").tobytes())
        f.write(move_raw.astype("<i4").tobytes())
        f.write(y_val.astype("<f4").tobytes())
        f.write(w_val.astype("<f4").tobytes())
        f.write(w_pol.astype("<f4").tobytes())
        f.write(w_eg.astype("<f4").tobytes())
        f.write(t_val.astype("<f4").tobytes())
        f.write(t_val_w.astype("<f4").tobytes())
        f.write(t_win.astype("<f4").tobytes())
        f.write(t_pol_raw.astype("<f4").tobytes())
        f.write(q_s_raw.astype("<f4").tobytes())
        f.write(params_flat.astype("<f4").tobytes())
        f.write(pv_all.detach().float().cpu().numpy().astype("<f4").tobytes())
        f.write(wl_all.detach().float().cpu().numpy().astype("<f4").tobytes())
        f.write(pol_all.detach().float().cpu().numpy().astype("<f4").tobytes())
        f.write(peg_all.detach().float().cpu().numpy().astype("<f4").tobytes())
        f.write(aux_dict["q_sq"].detach().float().cpu().numpy().astype("<f4").tobytes())
        f.write(aux_dict["w_sq"].detach().float().cpu().numpy().astype("<f4").tobytes())
        f.write(grads_flat.astype("<f4").tobytes())
    os.replace(tmp, out_path)

    print(
        f"[GOLDEN qat={qat}] {out_path} ({os.path.getsize(out_path):,} B) | "
        f"B={B_main}+{B_sq}+{B_anc}={B_tot} | D4_sw_diff={d4_sw_diff:.1e} | "
        f"loss_tot={loss_total.item():.6f} (main={loss_main.item():.4f} sq={loss_sq.item():.4f} "
        f"anc={loss_anc.item():.4f} aux_qw={loss_aux_qw.item():.4f}) | "
        f"grad_L2={float(np.linalg.norm(grads_flat)):.4f} | active_tensors={n_nonzero_tensors}/{exp_n}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--o29p", action="store_true", help="O29N_P2 (arch=21, 122 tensors, 89,494 floats) mode")
    ap.add_argument("--dump-golden", action="store_true", help="Dump QAT=1 and QAT=0 golden parity files")
    ap.add_argument("--out-golden", default="/tmp/o29n_grad_golden.bin")
    ap.add_argument("--out-golden-fp32", default="/tmp/o29n_grad_golden_fp32.bin")
    ap.add_argument("--init-pt", default=f"{REPO}/results/v9_p2/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.pt")
    ap.add_argument("--v6train", default=f"{REPO}/results/v9_p2/v19_train_v41.v6train")
    ap.add_argument("--softq", default=f"{REPO}/results/v9_p2/corpus_v38_mcts32k_emp25_44_softq.bin")
    ap.add_argument("--convert-pt", default="", help="Convert input .pt checkpoint -> --out-o29pt")
    ap.add_argument("--out-o29pt", default="")
    ap.add_argument("--export-val500-bin", default="", help="Export VAL500_NPZ -> 84 B SOFTQ_STRUCT binary")
    args = ap.parse_args()

    did_any = False
    if args.export_val500_bin:
        export_val500_softq_bin(args.export_val500_bin)
        did_any = True
    if args.convert_pt:
        assert args.out_o29pt, "--convert-pt requires --out-o29pt"
        convert_pt_to_o29pt(args.convert_pt, args.out_o29pt)
        did_any = True
    if args.dump_golden or not did_any:
        out_g  = "/tmp/o29p_plus_grad_golden.bin"      if (args.o29p and args.out_golden == "/tmp/o29n_grad_golden.bin")           else args.out_golden
        out_gf = "/tmp/o29p_plus_grad_golden_fp32.bin" if (args.o29p and args.out_golden_fp32 == "/tmp/o29n_grad_golden_fp32.bin") else args.out_golden_fp32
        dump_golden_parity(out_g, qat=1, init_pt=args.init_pt, v6_path=args.v6train, sq_path=args.softq, o29p=args.o29p)
        if out_gf:
            dump_golden_parity(out_gf, qat=0, init_pt=args.init_pt, v6_path=args.v6train, sq_path=args.softq, o29p=args.o29p)


if __name__ == "__main__":
    main()
