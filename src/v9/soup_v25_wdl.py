#!/usr/bin/env python3
"""
Aoi-64 OX25 ("V25") Weighted FP32 Parameter Soup + Q1.15 Export + Val/SoftQ500 Eval + 2-Bucket 5-Fam OLS Refit.

Designed for 2-way / 3-way (or N-way) WDL-corridor model soups of OX25 FP32/QAT `.pt`
checkpoints produced by `src/v9/train_v25_swar_export.py`:
  - Loads 2+ `.pt` checkpoints (`{"model": state_dict, ...}` or raw `state_dict`).
  - Computes weighted FP32 parameter soup (floating-point params averaged; integer LUT buffers preserved).
  - Supports either fixed `--weights` (default: uniform) or simplex `--grid-search` over `va18` + `SoftQ500`.
  - Evaluates each parent checkpoint & the souped model under Q1.15 (`qat=True`) and FP32 (`qat=False`).
  - Verifies exact 8-way D4 equivariance (`dv, dw, dp < 1e-3`).
  - Exports exact `65,104 B` (`63.578 KiB <= 63.800 KiB`, 73/80 scales) Q1.15 `OX25` binary via `export_v25_q115_bin`.
  - Runs exact 2-bucket `5-Fam OLS` & `3-Fam OLS` endgame refit (`emp=10..26`) via `fit_ols_v25`.
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

for _p in (
    "bench",
    "src",
    "src/v2",
    "src/v3",
    "src/v4",
    "src/v5",
    "src/v6",
    "src/v9",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from train_v2 import load_corpus
from train_v3 import build_extra_global_masks
from train_h13 import apply_d4, invert_d4_pol
from train_h21_softq import VAL500_NPZ
from screen_v7g_vs_v7b import load_v6train, REC_EG_OK
from train_v25_swar_export import (
    Aoi64V25SwarP32,
    evaluate_v25,
    export_v25_q115_bin,
    fit_ols_v25,
    prep_gpu_v25,
)


def parse_ckpt_list(raw_list: List[str]) -> List[str]:
    out: List[str] = []
    for item in raw_list:
        for p in item.split(","):
            p = p.strip()
            if p:
                out.append(p)
    return out


def parse_weights(raw_w: str, n: int) -> List[float]:
    if not raw_w:
        return [1.0 / n] * n
    vals = [float(x.strip()) for x in raw_w.split(",") if x.strip()]
    if len(vals) != n:
        raise ValueError(f"--weights has {len(vals)} entries, expected {n} to match --ckpts")
    if any(v < 0.0 for v in vals):
        raise ValueError(f"--weights must be non-negative, got {vals}")
    s = sum(vals)
    if s <= 0.0:
        raise ValueError(f"--weights sum must be > 0, got {vals}")
    return [v / s for v in vals]


def load_ox25_state_dict(path: str) -> Dict[str, torch.Tensor]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        sd = obj["model"]
    elif isinstance(obj, dict):
        sd = obj
    else:
        raise ValueError(f"Unsupported checkpoint format in {path}: {type(obj)}")
    return sd


def soup_state_dicts(
    sds: List[Dict[str, torch.Tensor]],
    weights: List[float],
) -> Dict[str, torch.Tensor]:
    assert len(sds) == len(weights) and len(sds) >= 1
    ref_keys = list(sds[0].keys())
    for i, sd in enumerate(sds[1:], start=1):
        if list(sd.keys()) != ref_keys:
            missing = set(ref_keys) - set(sd.keys())
            extra = set(sd.keys()) - set(ref_keys)
            raise KeyError(f"State-dict key mismatch in ckpt[{i}]: missing={missing}, extra={extra}")

    out: Dict[str, torch.Tensor] = {}
    for k in ref_keys:
        t0 = sds[0][k]
        if t0.is_floating_point():
            acc = t0.detach().float() * float(weights[0])
            for sd, w in zip(sds[1:], weights[1:]):
                if w != 0.0:
                    acc = acc + sd[k].detach().float() * float(w)
            out[k] = acc.to(t0.dtype)
        else:
            out[k] = t0.detach().clone()
    return out


def generate_simplex_grid(n: int, step: float) -> List[List[float]]:
    """Generates simplex weight vectors summing to 1.0 in increments of `step`."""
    units = int(round(1.0 / step))
    if units <= 0 or abs(units * step - 1.0) > 1e-6:
        raise ValueError(f"--grid-step must evenly divide 1.0 (e.g. 0.05, 0.10, 0.20, 0.25); got {step}")

    res: List[List[float]] = []

    def rec(rem: int, k: int, cur: List[int]):
        if k == 1:
            res.append([(c / units) for c in (cur + [rem])])
            return
        for v in range(rem + 1):
            rec(rem - v, k - 1, cur + [v])

    rec(units, n, [])
    return res


def metric_score(ev: dict, metric: str) -> float:
    """Lower is always better."""
    if metric == "comp":
        return float(ev["comp"])
    if metric == "win23":
        return -float(ev["win23"])
    if metric == "bce23":
        return float(ev["bce23"])
    if metric == "mid_r":
        return float(ev["mid_r"])
    if metric == "mae23":
        return float(ev["mae23"])
    if metric == "exp":
        return float(ev["exp"])
    if metric == "wdl_comp":
        # WDL-focused composite: lower is better
        return 0.35 * ev["mid_r"] + 0.25 * ev["la_r"] + 0.25 * ev["cl27_mae"] + 0.18 * ev["exp"] + 1.80 * ev["bce23"]
    raise ValueError(f"Unknown --select-metric: {metric}")


def format_ev_line(tag: str, ev: dict) -> str:
    return (
        f"  [{tag}] MAE23={ev['mae23']:.3f} Close27={ev['cl27_mae']:.3f}({ev['cl27_sgn']:.1f}%) | "
        f"MID={ev['mid_r']:.3f} LA={ev['la_r']:.3f} | "
        f"Win23={ev['win23']:.2f}% BCE23={ev['bce23']:.4f} T1_23={ev['t1_23']:.2f}% T1={ev['t1']:.2f}% | "
        f"SQ: T1R={ev['t1r']:.3f} Exp={ev['exp']:.3f} Opt={ev['opt']:.1f}% KL1.3={ev['kl13']:.3f} | "
        f"c={ev['comp']:.4f}"
    )


def verify_d4_equiv(model: Aoi64V25SwarP32, va18: dict) -> Tuple[float, float, float]:
    model.eval()
    with torch.no_grad():
        sw0 = va18["swar16"][:16].float()
        gl0 = va18["glob"][:16]
        em0 = va18["empties"][:16]
        eg0 = va18["eg7"][:16]
        v0, w0, p0, _ = model(sw0, gl0, em0, eg0, qat=True)
        dv = dw = dp = 0.0
        for sy in range(1, 8):
            vs, ws, ps, _ = model(apply_d4(sw0, sy), gl0, em0, eg0, qat=True)
            ps_inv = invert_d4_pol(ps.reshape(-1, 8, 8), sy).reshape(-1, 64)
            dv = max(dv, float((v0 - vs).abs().max()))
            dw = max(dw, float((w0 - ws).abs().max()))
            dp = max(dp, float((p0 - ps_inv).abs().max()))
    assert dv < 1e-3 and dw < 1e-3 and dp < 1e-3, f"D4 FAIL dv={dv} dw={dw} dp={dp}"
    return dv, dw, dp


def load_val_sets(val_d18_path: str, device: torch.device, masks):
    raw_v18 = load_corpus(val_d18_path)
    va18 = prep_gpu_v25(
        raw_v18,
        raw_v18["P"].numpy().view(np.uint64),
        raw_v18["O"].numpy().view(np.uint64),
        device,
        masks,
    )
    val500_npz = dict(np.load(VAL500_NPZ))
    v5_P = val500_npz["P"].astype(np.uint64)
    v5_O = val500_npz["O"].astype(np.uint64)
    va500 = prep_gpu_v25(
        {
            "P": torch.from_numpy(v5_P.view(np.int64).copy()),
            "O": torch.from_numpy(v5_O.view(np.int64).copy()),
            "move": torch.from_numpy(val500_npz["bm_val18"].astype(np.int64)),
            "value": torch.from_numpy(val500_npz["val_val18"].astype(np.float32)),
            "empties": torch.from_numpy(val500_npz["emp"].astype(np.float32)),
        },
        v5_P,
        v5_O,
        device,
        masks,
    )
    va500["q_all"] = torch.from_numpy(val500_npz["q_d16"].astype(np.float32)).reshape(len(v5_P), 64).to(device)
    return va18, va500


def load_ols_corpus_subset(corpus_path: str, device: torch.device, masks) -> dict:
    """Loads ONLY emp=10..26 & REC_EG_OK records from a .v6train corpus for fast, exact fit_ols_v25."""
    recs = load_v6train(corpus_path)
    emp = recs["empties"]
    eg_ok = (recs["flags"] & REC_EG_OK) != 0
    keep = (emp >= 10) & (emp <= 26) & eg_ok
    sub = recs[keep]
    raw_sub = {
        "P": torch.from_numpy(sub["P"].view(np.int64).copy()),
        "O": torch.from_numpy(sub["O"].view(np.int64).copy()),
        "move": torch.from_numpy(sub["move"].astype(np.int64)),
        "value": torch.from_numpy(sub["value"].astype(np.float32)),
        "empties": torch.from_numpy(sub["empties"].astype(np.float32)),
    }
    tr = prep_gpu_v25(raw_sub, sub["P"].copy(), sub["O"].copy(), device, masks)
    tr["eg_ok"] = torch.ones(len(sub), dtype=torch.bool, device=device)
    return tr


def main():
    ap = argparse.ArgumentParser(
        description="Weighted FP32 parameter soup + Q1.15 export + val_d18/SoftQ500 eval + 2-bucket 5-Fam OLS refit for OX25."
    )
    ap.add_argument(
        "--ckpts",
        nargs="+",
        required=True,
        help="2 or 3 (or more) OX25 FP32/QAT .pt checkpoint paths (space- or comma-separated).",
    )
    ap.add_argument(
        "--weights",
        type=str,
        default="",
        help="Comma-separated soup weights matching --ckpts (auto-normalized; default: uniform).",
    )
    ap.add_argument(
        "--grid-search",
        action="store_true",
        help="Sweep simplex soup weights on val_d18 + SoftQ500 and pick the best by --select-metric.",
    )
    ap.add_argument(
        "--grid-step",
        type=float,
        default=0.10,
        help="Simplex grid increment for --grid-search (default: 0.10; must divide 1.0).",
    )
    ap.add_argument(
        "--select-metric",
        type=str,
        default="comp",
        choices=["comp", "wdl_comp", "win23", "bce23", "mid_r", "mae23", "exp"],
        help="Selection metric for --grid-search (default: comp).",
    )
    ap.add_argument(
        "--corpus",
        type=str,
        default="results/v9_p2/v15_train_v36.v6train",
        help=".v6train corpus for exact 2-bucket 5-Fam/3-Fam OLS refit (emp=10..26 & REC_EG_OK).",
    )
    ap.add_argument(
        "--skip-ols",
        action="store_true",
        help="Skip 2-bucket 5-Fam/3-Fam OLS refit (useful for quick soup/eval/export checks).",
    )
    ap.add_argument(
        "--val-d18",
        type=str,
        default="data/val_d18.bin",
        help="Path to val_d18.bin validation corpus.",
    )
    ap.add_argument(
        "--out-bin",
        type=str,
        required=True,
        help="Output 65,104 B Q1.15 OX25 binary path.",
    )
    ap.add_argument(
        "--out-pt",
        type=str,
        default="",
        help="Optional output FP32 soup .pt checkpoint path (train_v25_swar_export.py schema).",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Execution device (default: auto -> cuda if available else cpu).",
    )
    args = ap.parse_args()

    ckpts = parse_ckpt_list(args.ckpts)
    if len(ckpts) < 2:
        raise ValueError(f"Expected >= 2 checkpoints in --ckpts, got {len(ckpts)}: {ckpts}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    t0 = time.time()
    print(f"=== [OX25 WDL Corridor Soup] N={len(ckpts)} ckpts | device={device} ===", flush=True)
    for i, p in enumerate(ckpts):
        print(f"  ckpt[{i}]: {p}", flush=True)

    sds = [load_ox25_state_dict(p) for p in ckpts]
    masks = build_extra_global_masks(device)
    va18, va500 = load_val_sets(args.val_d18, device, masks)
    print(f"[OX25 Soup] Loaded val_d18 ({len(va18['empties']):,}) + SoftQ500 ({len(va500['empties']):,}) in {time.time()-t0:.1f}s", flush=True)

    model = Aoi64V25SwarP32().to(device).eval()

    # Evaluate each individual parent checkpoint under Q1.15
    print("\n--- Parent Checkpoints (Q1.15) ---", flush=True)
    for i, sd in enumerate(sds):
        model.load_state_dict(sd, strict=True)
        ev_p = evaluate_v25(model, va18, va500, qat=True)
        print(format_ev_line(f"Parent {i}", ev_p), flush=True)

    if args.grid_search:
        grid = generate_simplex_grid(len(ckpts), args.grid_step)
        print(
            f"\n--- Simplex Grid Search ({len(grid)} points, step={args.grid_step:.2f}, metric={args.select_metric}) ---",
            flush=True,
        )
        best_score = float("inf")
        best_w: List[float] = grid[0]
        best_ev: dict = {}
        for w in grid:
            sd_s = soup_state_dicts(sds, w)
            model.load_state_dict(sd_s, strict=True)
            ev_s = evaluate_v25(model, va18, va500, qat=True)
            sc = metric_score(ev_s, args.select_metric)
            w_str = ",".join(f"{x:.2f}" for x in w)
            mark = ""
            if sc < best_score:
                best_score = sc
                best_w = w
                best_ev = ev_s
                mark = " *BEST*"
            print(format_ev_line(f"w=({w_str})", ev_s) + mark, flush=True)
        chosen_w = best_w
        print(
            f"\n[Grid Winner] weights=({','.join(f'{x:.3f}' for x in chosen_w)}) | "
            f"{args.select_metric}={best_score:.4f} | comp={best_ev['comp']:.4f}",
            flush=True,
        )
    else:
        chosen_w = parse_weights(args.weights, len(ckpts))

    # Build final souped state dict & verify D4 equivariance
    soup_sd = soup_state_dicts(sds, chosen_w)
    model.load_state_dict(soup_sd, strict=True)
    dv, dw, dp = verify_d4_equiv(model, va18)

    ev_q = evaluate_v25(model, va18, va500, qat=True)
    ev_f = evaluate_v25(model, va18, va500, qat=False)
    sz = export_v25_q115_bin(model, args.out_bin)
    nb, nsc, _ = model.q115_byte_size()
    assert sz == 65104 and nb == 65104 and nsc == 73, f"Unexpected export size {sz} / scales {nsc}"

    w24_5 = None
    w20_3 = None
    ols_summary = None
    if not args.skip_ols:
        if not os.path.isfile(args.corpus):
            raise FileNotFoundError(
                f"OLS refit corpus not found: {args.corpus} (pass --corpus <path> or --skip-ols)"
            )
        t_ols = time.time()
        tr_eg = load_ols_corpus_subset(args.corpus, device, masks)
        (w24_5, r5_all, r5_18, r5_22), (w20_3, r3_all, r3_18, r3_22), n_ols = fit_ols_v25(
            model, tr_eg, va18, device
        )
        ols_summary = (r5_all, r5_18, r5_22, r3_all, r3_18, r3_22, n_ols, time.time() - t_ols)

    if args.out_pt:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_pt)), exist_ok=True)
        payload = {
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "ev_q": ev_q,
            "ols5": w24_5,
            "ols3": w20_3,
            "best_ep": -1,
            "soup_ckpts": ckpts,
            "soup_weights": chosen_w,
        }
        torch.save(payload, args.out_pt)

    w_fmt = ",".join(f"{x:.4f}" for x in chosen_w)
    print(
        f"\n=== [OX25 SOUP COMPLETE ({sz:,} B = {sz/1024:.3f} KB, {nsc}/80 sc) | w=({w_fmt}) | D4 dv={dv:.1e} dw={dw:.1e} dp={dp:.1e}] ===",
        flush=True,
    )
    print(f"  Exported: {args.out_bin}", flush=True)
    if args.out_pt:
        print(f"  Saved PT: {args.out_pt}", flush=True)
    print(
        f"  val_d18 (Q1.15, emp>=23): MAE23={ev_q['mae23']:.3f} "
        f"[47+:{ev_q['mae_op']:.3f}({ev_q['sv_op']:.1f}%) 39-46:{ev_q['mae_em']:.3f}({ev_q['sv_em']:.1f}%) "
        f"33-38:{ev_q['mae_cm']:.3f}({ev_q['sv_cm']:.1f}%) 28-32:{ev_q['mae_lm']:.3f}({ev_q['sv_lm']:.1f}%) "
        f"23-27:{ev_q['mae_pe']:.3f}({ev_q['sv_pe']:.1f}%)]",
        flush=True,
    )
    print(
        f"  Close-Game (|v|<=6, emp>=27, n={ev_q['cl27_n']}): MAE={ev_q['cl27_mae']:.3f} RMSE={ev_q['cl27_r']:.3f} "
        f"Sign={ev_q['cl27_sgn']:.2f}% T1={ev_q['cl27_t1']:.2f}% | "
        f"31..38 (n={ev_q['cl31_n']}): MAE={ev_q['cl31_mae']:.3f} Sign={ev_q['cl31_sgn']:.2f}% T1={ev_q['cl31_t1']:.2f}%",
        flush=True,
    )
    print(
        f"  Deep-PV (emp=1..22): 19-22={ev_q['mae_s22']:.3f}({ev_q['sv_s22']:.1f}%) 1-18={ev_q['mae_en']:.3f}({ev_q['sv_en']:.1f}%)",
        flush=True,
    )
    print(
        f"  RMSE/Pol: ALL={ev_q['all_r']:.3f} MID={ev_q['mid_r']:.3f} LA={ev_q['la_r']:.3f} | "
        f"Win23={ev_q['win23']:.2f}% BCE23={ev_q['bce23']:.4f} CE23={ev_q['ce23']:.3f} T1_23={ev_q['t1_23']:.2f}% | "
        f"AllWin={ev_q['win']:.2f}% T1={ev_q['t1']:.2f}%",
        flush=True,
    )
    print(
        f"  SoftQ500: T1R={ev_q['t1r']:.3f}d Exp={ev_q['exp']:.3f}d Opt={ev_q['opt']:.1f}% KL1.3={ev_q['kl13']:.3f} | "
        f"FP32->Q1.15 dMAE23={ev_q['mae23']-ev_f['mae23']:+.4f}d dExp={ev_q['exp']-ev_f['exp']:+.4f}d",
        flush=True,
    )
    if ols_summary is not None:
        r5_all, r5_18, r5_22, r3_all, r3_18, r3_22, n_ols, dt_ols = ols_summary
        print(
            f"  2-Bucket 5-Fam OLS (n={n_ols:,}, {dt_ols:.1f}s): ALL={r5_all:.4f} (18..21:{r5_18:.3f}, 22..26:{r5_22:.3f})",
            flush=True,
        )
        print(
            f"  2-Bucket 3-Fam OLS (n={n_ols:,}): ALL={r3_all:.4f} (18..21:{r3_18:.3f}, 22..26:{r3_22:.3f})",
            flush=True,
        )
        print("[OLS5_LO] " + ",".join(f"{x:.5f}" for x in w24_5[:12]), flush=True)
        print("[OLS5_HI] " + ",".join(f"{x:.5f}" for x in w24_5[12:]), flush=True)
        print("[OLS3_LO] " + ",".join(f"{x:.5f}" for x in w20_3[:10]), flush=True)
        print("[OLS3_HI] " + ",".join(f"{x:.5f}" for x in w20_3[10:]), flush=True)


if __name__ == "__main__":
    main()
