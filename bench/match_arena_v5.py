#!/usr/bin/env python3
"""
Official Othello v5 Equal-Clock Arena & H2H Harness.
Extends bench/match_arena_v2.py cleanly with:
  - --gpu-env KEY=VAL (repeatable) and --extra-args "..." for v5 engine_ax5_v5
  - Per-level stderr capture of [AX5_PROF] (PV_d, Leaf_d, CacheHit, knps)
  - Exact #144 1-line Level 20 summary (Clock %, W/D/L, Score %, Implied Elo, Diff, Depth, Overall & Midgame M n/s, illegal)
"""

import argparse
import json
import math
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match_arena import (
    MAX_MODEL_BYTES,
    OPENINGS_PATH,
    GpuEnginePlayer,
    audit_model,
    calibrate_egaroucid_clocks,
    load_openings,
)
from match_arena_v2 import run_level_match_v2, run_v2_vs_v1_match


def parse_env_list(items: list[str] | None) -> dict:
    out = {}
    for it in items or []:
        if "=" in it:
            k, v = it.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def close_and_read_stderr(gpu: GpuEnginePlayer) -> str:
    try:
        gpu.proc.stdin.write("quit\n")
        gpu.proc.stdin.flush()
        _, err = gpu.proc.communicate(timeout=10)
        return err or ""
    except Exception:
        gpu.proc.kill()
        return ""


def parse_ax5_prof(stderr_text: str) -> dict:
    m = re.search(r"\[AX5_PROF\][^\n]*", stderr_text)
    if not m:
        return {}
    line = m.group(0)
    out = {"raw": line}
    for key, pat in [
        ("pv_d", r"PV_d=([0-9.]+)"),
        ("leaf_d", r"Leaf_d=([0-9.]+)"),
        ("knps", r"knps=([0-9.]+)"),
        ("cache_hit_pct", r"CacheHit=([0-9.]+)%"),
        ("dups_pct", r"dups=([0-9.]+)%"),
    ]:
        mm = re.search(pat, line)
        if mm:
            out[key] = float(mm.group(1))
    return out


def format_h144_line(tag: str, r: dict, prof: dict) -> str:
    s = r["score"]
    if 0.0 < s < 1.0:
        elo = 400.0 * math.log10(s / (1.0 - s))
        elo_s = f"{elo:+.1f}"
    elif s >= 1.0:
        elo_s = "+inf"
    else:
        elo_s = "-inf"
    clk_pct = 100.0 * r["gpu_to_eg_clock_ratio"]
    ps = r.get("phase_summary", {})
    tot_nodes = sum(ps[k]["mean_nodes"] * ps[k]["moves"] for k in ps) if ps else 0.0
    tot_ms = sum(ps[k]["mean_ms"] * ps[k]["moves"] for k in ps) if ps else max(1e-3, r["mean_gpu_game_ms"] * r["n_games"])
    overall_mnps = (tot_nodes / max(tot_ms, 1e-3)) / 1000.0
    mid_mnps = (ps["mid_23_46"]["knps"] / 1000.0) if ("mid_23_46" in ps) else (prof.get("knps", 0.0) / 1000.0)
    pv_d = prof.get("pv_d", 0.0)
    leaf_d = prof.get("leaf_d", 0.0)
    return (
        f"Level {r['level']} [{tag}]: Clock={clk_pct:.1f}% ({r['mean_gpu_game_ms']:.1f} vs {r['mean_eg_game_ms']:.1f}ms) | "
        f"W/D/L={r['wins']}/{r['draws']}/{r['losses']} | Score={r['score_pct']:.2f}% [{r['wilson_95_lo_pct']:.2f}%, {r['wilson_95_hi_pct']:.2f}%] | "
        f"ImpliedElo={elo_s} | Diff={r['mean_disc_diff']:+.2f}±{r['se_disc_diff']:.2f} d | "
        f"Depth=PV_d:{pv_d:.2f}/Leaf_d:{leaf_d:.2f} plies | "
        f"Overall={overall_mnps:.2f} M n/s / Midgame={mid_mnps:.2f} M n/s | illegal={r['illegal_moves']}"
    )


def main():
    ap = argparse.ArgumentParser(description="Official Othello v5 Equal-Clock Arena")
    ap.add_argument("--mode", choices=["ladder", "h2h"], required=True)
    ap.add_argument("--gpu-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--opp-bin", default="bin/othello_gpu_v4")
    ap.add_argument("--opp-model", default="artifacts/othello_v4_64kb_q115.bin")
    ap.add_argument("--levels", default="4,8,10,12,14,16,18,20")
    ap.add_argument("--budgets-ms", default="150,300,680")
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--eg-threads", type=int, default=16)
    ap.add_argument("--scheme", choices=["A", "B"], default="B")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--opp-batch", type=int, default=256)
    ap.add_argument("--no-solver", action="store_true")
    ap.add_argument("--solver-depth", type=int, default=24)
    ap.add_argument("--opp-solver-depth", type=int, default=24)
    ap.add_argument("--safety-factor", type=float, default=0.98)
    ap.add_argument("--gpu-env", action="append", default=[])
    ap.add_argument("--opp-env", action="append", default=[])
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--opp-extra-args", default="")
    ap.add_argument("--cal-file", default="results/egaroucid_16t_clocks.json")
    ap.add_argument("--openings", default=OPENINGS_PATH)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="v5")
    args = ap.parse_args()

    openings = load_openings(args.openings)
    audit_info = audit_model(args.model)
    print(
        f"[AUDIT] {args.model}: {audit_info['size_bytes']:,} B ({audit_info['size_kb']:.3f} KB <= 63.80 KB: "
        f"{audit_info['within_sram_budget']}) | sha256={audit_info['sha256'][:16]}...",
        flush=True,
    )
    if not audit_info["within_sram_budget"]:
        raise RuntimeError(f"MODEL EXCEEDS 63.80 KB SRAM LIMIT: {audit_info['size_bytes']} > {MAX_MODEL_BYTES}")

    gpu_env = parse_env_list(args.gpu_env)
    opp_env = parse_env_list(args.opp_env)
    extra_args = args.extra_args.split() if args.extra_args.strip() else []
    opp_extra_args = args.opp_extra_args.split() if args.opp_extra_args.strip() else []

    if args.mode == "h2h":
        budgets = [float(x.strip()) for x in args.budgets_ms.split(",") if x.strip()]
        p_v5 = GpuEnginePlayer(
            args.gpu_bin, args.model, scheme=args.scheme, batch=args.batch,
            no_solver=False, split_trees=1, solver_depth=args.solver_depth,
            extra_args=extra_args, gpu_env=gpu_env,
        )
        p_opp = GpuEnginePlayer(
            args.opp_bin, args.opp_model, scheme=args.scheme, batch=args.opp_batch,
            no_solver=False, split_trees=1, solver_depth=args.opp_solver_depth,
            extra_args=opp_extra_args, gpu_env=opp_env,
        )
        rows = []
        try:
            for bms in budgets:
                rows.append(run_v2_vs_v1_match(
                    args.games, openings, p_v5, p_opp, bms, args.scheme,
                    args.solver_depth, args.opp_solver_depth, "auto",
                ))
        finally:
            close_and_read_stderr(p_v5)
            close_and_read_stderr(p_opp)
        payload = {
            "tag": args.tag,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "v5_audit": audit_info,
            "opp_audit": audit_model(args.opp_model),
            "gpu_env": gpu_env,
            "extra_args": extra_args,
            "matches": rows,
        }
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"SAVED H2H -> {args.out}", flush=True)
        return

    # mode == "ladder": spawn fresh engine per level so [AX5_PROF] captures exact per-level PV_d / Leaf_d!
    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    cal = json.load(open(args.cal_file)) if os.path.isfile(args.cal_file) else calibrate_egaroucid_clocks(levels, openings, 8, args.eg_threads)
    results = []
    h144_lines = []

    for lv in levels:
        gpu = GpuEnginePlayer(
            args.gpu_bin, args.model, scheme=args.scheme, batch=args.batch,
            no_solver=args.no_solver, split_trees=1, solver_depth=args.solver_depth,
            extra_args=extra_args, gpu_env=gpu_env,
        )
        try:
            base_ms = cal[str(lv)]["mean_game_ms"] if str(lv) in cal else 500.0
            r, _ = run_level_match_v2(
                level=lv,
                n_games=args.games,
                openings=openings,
                gpu_player=gpu,
                eg_threads=args.eg_threads,
                base_game_budget_ms=base_ms,
                scheme=args.scheme,
                no_solver=args.no_solver,
                solver_depth=args.solver_depth,
                clock_mode="auto",
                safety_factor=args.safety_factor,
                collect_diag=False,
            )
        finally:
            stderr_txt = close_and_read_stderr(gpu)
        prof = parse_ax5_prof(stderr_txt)
        if prof:
            r["ax5_prof"] = prof
        h_line = format_h144_line(args.tag, r, prof)
        r["h144_line"] = h_line
        if lv in (14, 16, 20):
            print(f"  [H144] {h_line}", flush=True)
            h144_lines.append(h_line)
        results.append(r)

    payload = {
        "tag": args.tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "gpu_bin": args.gpu_bin,
            "model": args.model,
            "scheme": args.scheme,
            "batch": args.batch,
            "no_solver": args.no_solver,
            "solver_depth": args.solver_depth,
            "eg_threads": args.eg_threads,
            "games_per_level": args.games,
            "safety_factor": args.safety_factor,
            "gpu_env": gpu_env,
            "extra_args": extra_args,
        },
        "audit": audit_info,
        "levels": results,
        "h144_lines": h144_lines,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"SAVED MATCH LADDER -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
