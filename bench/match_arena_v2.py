#!/usr/bin/env python3
"""
Othello v2 Independent Audit, Move-by-Move Diagnostic Probe, Equal-Clock Match Ladder,
and Head-to-Head v2-vs-v1 Arena.

Keeps bench/match_arena.py completely intact and reuses its verified bitboard referee,
Wilson 95% CI, model auditor, and persistent engine clients.
"""

import argparse
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match_arena import (
    EG_BIN,
    EG_CWD,
    INIT_BLACK,
    INIT_WHITE,
    MAX_MODEL_BYTES,
    OPENINGS_PATH,
    EgaroucidPlayer,
    GpuEnginePlayer,
    allocate_move_budget,
    apply_move_bb,
    apply_opening,
    audit_model,
    calibrate_egaroucid_clocks,
    final_black_disc_diff,
    legal_moves_bb,
    load_openings,
    sq_to_coord,
    wilson_ci_95,
)


def run_level_match_v2(
    level: int,
    n_games: int,
    openings: list[str],
    gpu_player: GpuEnginePlayer,
    eg_threads: int,
    base_game_budget_ms: float,
    scheme: str,
    no_solver: bool,
    solver_depth: int,
    clock_mode: str,
    safety_factor: float = 0.94,
    collect_diag: bool = False,
) -> tuple[dict, dict | None]:
    """Run n_games paired Black/White at strict equal wall-clock with rich per-phase diagnostics."""
    assert n_games % 2 == 0, "n_games must be even"
    n_pairs = n_games // 2
    assert n_pairs <= len(openings)

    eg = EgaroucidPlayer(level, threads=eg_threads)

    wins = draws = losses = 0
    disc_diffs = []
    gpu_game_times = []
    eg_game_times = []
    gpu_nodes_list = []
    illegal_moves = 0

    # Per-phase diagnostic accumulators
    phase_ms = {"open_47+": [], "mid_23_46": [], "end_1_22": []}
    phase_nodes = {"open_47+": [], "mid_23_46": [], "end_1_22": []}
    overtime_moves = 0
    total_gpu_moves = 0
    sample_game_traces = []

    target_game_budget_ms = base_game_budget_ms * safety_factor
    t_level_start = time.perf_counter()

    for pair_idx in range(n_pairs):
        op = openings[pair_idx]
        for gpu_color in (0, 1):
            b_bb, w_bb, turn = apply_opening(op)
            eg.reset_game()
            gpu_player.reset_game()

            gpu_elapsed_ms = 0.0
            eg_elapsed_ms = 0.0
            game_budget_ms = target_game_budget_ms
            trace_moves = []

            while True:
                p_bb, o_bb = (b_bb, w_bb) if turn == 0 else (w_bb, b_bb)
                lm = legal_moves_bb(p_bb, o_bb)
                if lm == 0:
                    turn ^= 1
                    p_bb, o_bb = (b_bb, w_bb) if turn == 0 else (w_bb, b_bb)
                    lm = legal_moves_bb(p_bb, o_bb)
                    if lm == 0:
                        break

                empties = 64 - (b_bb | w_bb).bit_count()
                n_legal = lm.bit_count()

                if turn == gpu_color:
                    rem_ms = max(0.05, game_budget_ms - gpu_elapsed_ms)
                    mv_budget = allocate_move_budget(
                        rem_ms, empties, n_legal, scheme, no_solver, solver_depth, clock_mode
                    )
                    sq, wall_ms, meta = gpu_player.choose_move(p_bb, o_bb, mv_budget)
                    gpu_elapsed_ms += wall_ms
                    total_gpu_moves += 1
                    gpu_nodes_list.append(meta["nodes"])

                    if empties >= 47:
                        phase_ms["open_47+"].append(wall_ms)
                        phase_nodes["open_47+"].append(meta["nodes"])
                    elif empties >= 23:
                        phase_ms["mid_23_46"].append(wall_ms)
                        phase_nodes["mid_23_46"].append(meta["nodes"])
                    else:
                        phase_ms["end_1_22"].append(wall_ms)
                        phase_nodes["end_1_22"].append(meta["nodes"])

                    if wall_ms > max(mv_budget * 1.5, 5.0) and clock_mode == "per-move":
                        overtime_moves += 1

                    if not ((lm >> sq) & 1):
                        illegal_moves += 1
                        raise RuntimeError(
                            f"ILLEGAL GPU MOVE at d{level} pair={pair_idx} color={gpu_color} "
                            f"emp={empties} p={p_bb:016x} o={o_bb:016x} move={sq} ({sq_to_coord(sq)})"
                        )
                    if collect_diag and pair_idx < 4:
                        trace_moves.append({
                            "emp": empties,
                            "n_legal": n_legal,
                            "move": sq_to_coord(sq),
                            "score": meta["score"],
                            "nodes": meta["nodes"],
                            "wall_ms": round(wall_ms, 2),
                            "budget_passed_ms": round(mv_budget, 2),
                        })
                else:
                    sq, wall_ms = eg.choose_move(b_bb, w_bb, turn)
                    eg_elapsed_ms += wall_ms
                    if not ((lm >> sq) & 1):
                        raise RuntimeError(f"Illegal Egaroucid move at d{level}: {sq}")

                new_p, new_o = apply_move_bb(p_bb, o_bb, sq)
                if turn == 0:
                    b_bb, w_bb = new_p, new_o
                else:
                    w_bb, b_bb = new_p, new_o
                turn ^= 1

            diff_black = final_black_disc_diff(b_bb, w_bb)
            gpu_diff = diff_black if gpu_color == 0 else -diff_black
            disc_diffs.append(gpu_diff)
            if gpu_diff > 0:
                wins += 1
            elif gpu_diff < 0:
                losses += 1
            else:
                draws += 1

            gpu_game_times.append(gpu_elapsed_ms)
            eg_game_times.append(eg_elapsed_ms)

            if collect_diag and pair_idx < 4:
                sample_game_traces.append({
                    "pair_idx": pair_idx,
                    "opening": op,
                    "gpu_color": "B" if gpu_color == 0 else "W",
                    "gpu_diff": gpu_diff,
                    "gpu_ms": round(gpu_elapsed_ms, 2),
                    "eg_ms": round(eg_elapsed_ms, 2),
                    "moves": trace_moves,
                })

            # Online strict equal-clock controller
            cum_eg = sum(eg_game_times)
            cum_gpu = sum(gpu_game_times)
            mean_eg = cum_eg / len(eg_game_times)
            ratio_now = cum_gpu / max(cum_eg, 1e-3)
            if ratio_now > 0.96:
                target_game_budget_ms = max(0.5, mean_eg * safety_factor * (0.93 / ratio_now))
            else:
                target_game_budget_ms = max(0.5, mean_eg * safety_factor)

    eg.close()
    wall_total_s = time.perf_counter() - t_level_start

    score_sum = wins + 0.5 * draws
    score, ci_lo, ci_hi = wilson_ci_95(score_sum, n_games)
    mean_diff = statistics.mean(disc_diffs)
    se_diff = statistics.stdev(disc_diffs) / math.sqrt(n_games) if n_games > 1 else 0.0
    total_gpu_ms = sum(gpu_game_times)
    total_eg_ms = sum(eg_game_times)
    clock_ratio = total_gpu_ms / max(total_eg_ms, 1e-6)

    phase_summary = {}
    for k in ("open_47+", "mid_23_46", "end_1_22"):
        ms_l = phase_ms[k]
        nd_l = phase_nodes[k]
        tot_ms = sum(ms_l)
        tot_nd = sum(nd_l)
        phase_summary[k] = {
            "moves": len(ms_l),
            "mean_ms": round(statistics.mean(ms_l), 3) if ms_l else 0.0,
            "mean_nodes": round(statistics.mean(nd_l), 1) if nd_l else 0.0,
            "knps": round(tot_nd / max(tot_ms, 1e-3), 1),
        }

    res = {
        "level": level,
        "eg_threads": eg_threads,
        "n_games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": round(score, 5),
        "score_pct": round(100.0 * score, 2),
        "wilson_95_lo_pct": round(100.0 * ci_lo, 2),
        "wilson_95_hi_pct": round(100.0 * ci_hi, 2),
        "mean_disc_diff": round(mean_diff, 3),
        "se_disc_diff": round(se_diff, 3),
        "illegal_moves": illegal_moves,
        "mean_gpu_game_ms": round(total_gpu_ms / n_games, 2),
        "mean_eg_game_ms": round(total_eg_ms / n_games, 2),
        "max_gpu_game_ms": round(max(gpu_game_times), 2),
        "total_gpu_s": round(total_gpu_ms / 1000.0, 2),
        "total_eg_s": round(total_eg_ms / 1000.0, 2),
        "gpu_to_eg_clock_ratio": round(clock_ratio, 4),
        "strict_equal_clock_pass": clock_ratio <= 1.0,
        "mean_gpu_nodes_per_move": round(statistics.mean(gpu_nodes_list), 1) if gpu_nodes_list else 0.0,
        "phase_summary": phase_summary,
        "level_wall_s": round(wall_total_s, 1),
    }

    print(
        f"[d{level:2d} | n={n_games:3d}] W-D-L={wins:3d}-{draws:2d}-{losses:3d} | "
        f"Score={res['score_pct']:6.2f}% [{res['wilson_95_lo_pct']:5.2f}%, {res['wilson_95_hi_pct']:5.2f}%] | "
        f"Diff={mean_diff:+6.2f}±{se_diff:.2f} | "
        f"Clock GPU={res['mean_gpu_game_ms']:7.1f}ms vs EG16T={res['mean_eg_game_ms']:7.1f}ms (ratio={clock_ratio:.3f}) | "
        f"Mid={phase_summary['mid_23_46']['mean_nodes']:.0f}n/{phase_summary['mid_23_46']['mean_ms']:.1f}ms | "
        f"End={phase_summary['end_1_22']['mean_ms']:.1f}ms | illegal={illegal_moves}",
        flush=True,
    )

    diag = None
    if collect_diag:
        diag = {
            "level": level,
            "summary": res,
            "overtime_moves": overtime_moves,
            "total_gpu_moves": total_gpu_moves,
            "disc_diffs": disc_diffs,
            "sample_traces": sample_game_traces,
        }
    return res, diag


def run_v2_vs_v1_match(
    n_games: int,
    openings: list[str],
    v2_player: GpuEnginePlayer,
    v1_player: GpuEnginePlayer,
    game_budget_ms: float,
    scheme: str,
    solver_depth_v2: int,
    solver_depth_v1: int,
    clock_mode: str,
) -> dict:
    """Head-to-head paired Black/White match between v2 and v1 at identical wall-clock budget."""
    assert n_games % 2 == 0
    n_pairs = n_games // 2
    wins = draws = losses = 0
    disc_diffs = []
    v2_times = []
    v1_times = []
    illegal = 0

    t0 = time.perf_counter()
    for pair_idx in range(n_pairs):
        op = openings[pair_idx]
        for v2_color in (0, 1):
            b_bb, w_bb, turn = apply_opening(op)
            v2_player.reset_game()
            v1_player.reset_game()
            t_v2 = 0.0
            t_v1 = 0.0

            while True:
                p_bb, o_bb = (b_bb, w_bb) if turn == 0 else (w_bb, b_bb)
                lm = legal_moves_bb(p_bb, o_bb)
                if lm == 0:
                    turn ^= 1
                    p_bb, o_bb = (b_bb, w_bb) if turn == 0 else (w_bb, b_bb)
                    lm = legal_moves_bb(p_bb, o_bb)
                    if lm == 0:
                        break
                empties = 64 - (b_bb | w_bb).bit_count()
                n_legal = lm.bit_count()

                if turn == v2_color:
                    rem = max(0.05, game_budget_ms - t_v2)
                    bgt = allocate_move_budget(rem, empties, n_legal, scheme, False, solver_depth_v2, clock_mode)
                    sq, dt, _ = v2_player.choose_move(p_bb, o_bb, bgt)
                    t_v2 += dt
                else:
                    rem = max(0.05, game_budget_ms - t_v1)
                    bgt = allocate_move_budget(rem, empties, n_legal, scheme, False, solver_depth_v1, clock_mode)
                    sq, dt, _ = v1_player.choose_move(p_bb, o_bb, bgt)
                    t_v1 += dt

                if not ((lm >> sq) & 1):
                    illegal += 1
                    raise RuntimeError(f"ILLEGAL MOVE in v2-vs-v1 pair={pair_idx} turn={turn} sq={sq}")

                new_p, new_o = apply_move_bb(p_bb, o_bb, sq)
                if turn == 0:
                    b_bb, w_bb = new_p, new_o
                else:
                    w_bb, b_bb = new_p, new_o
                turn ^= 1

            diff_b = final_black_disc_diff(b_bb, w_bb)
            v2_diff = diff_b if v2_color == 0 else -diff_b
            disc_diffs.append(v2_diff)
            if v2_diff > 0:
                wins += 1
            elif v2_diff < 0:
                losses += 1
            else:
                draws += 1
            v2_times.append(t_v2)
            v1_times.append(t_v1)

    score_sum = wins + 0.5 * draws
    score, ci_lo, ci_hi = wilson_ci_95(score_sum, n_games)
    mean_diff = statistics.mean(disc_diffs)
    se_diff = statistics.stdev(disc_diffs) / math.sqrt(n_games) if n_games > 1 else 0.0
    res = {
        "game_budget_ms": game_budget_ms,
        "n_games": n_games,
        "v2_wins": wins,
        "draws": draws,
        "v2_losses": losses,
        "v2_score_pct": round(100.0 * score, 2),
        "wilson_95_lo_pct": round(100.0 * ci_lo, 2),
        "wilson_95_hi_pct": round(100.0 * ci_hi, 2),
        "mean_disc_diff": round(mean_diff, 3),
        "se_disc_diff": round(se_diff, 3),
        "mean_v2_ms": round(statistics.mean(v2_times), 2),
        "mean_v1_ms": round(statistics.mean(v1_times), 2),
        "illegal_moves": illegal,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[v2 vs v1 @ {game_budget_ms:.0f}ms | n={n_games}] W-D-L={wins}-{draws}-{losses} | "
        f"v2 Score={res['v2_score_pct']:.2f}% [{res['wilson_95_lo_pct']:.2f}%, {res['wilson_95_hi_pct']:.2f}%] | "
        f"Diff={mean_diff:+.2f}±{se_diff:.2f} | v2={res['mean_v2_ms']:.1f}ms vs v1={res['mean_v1_ms']:.1f}ms | illegal={illegal}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser(description="Othello v2 Equal-Clock Arena & Diagnostics")
    ap.add_argument("--mode", choices=["ladder", "v2_vs_v1", "audit"], required=True)
    ap.add_argument("--gpu-bin", type=str)
    ap.add_argument("--model", type=str)
    ap.add_argument("--v1-bin", type=str, default="bin/othello_gpu")
    ap.add_argument("--v1-model", type=str, default="artifacts/othello_64kb_q115.bin")
    ap.add_argument("--levels", type=str, default="4,8,10,12,14,16,18,20")
    ap.add_argument("--budgets-ms", type=str, default="150,300,680", help="Budgets for v2_vs_v1 mode")
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--eg-threads", type=int, default=16)
    ap.add_argument("--scheme", choices=["A", "B"], default="B")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--v1-batch", type=int, default=256)
    ap.add_argument("--no-solver", action="store_true")
    ap.add_argument("--split-trees", type=int, default=1)
    ap.add_argument("--solver-depth", type=int, default=22)
    ap.add_argument("--v1-solver-depth", type=int, default=22)
    ap.add_argument("--clock-mode", choices=["auto", "per-move", "remaining"], default="auto")
    ap.add_argument("--safety-factor", type=float, default=0.93)
    ap.add_argument("--cal-file", type=str, default="results/egaroucid_16t_clocks.json")
    ap.add_argument("--openings", type=str, default=OPENINGS_PATH)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--diag-out", type=str, default="")
    ap.add_argument("--tag", type=str, default="v2")
    args = ap.parse_args()

    openings = load_openings(args.openings)

    if args.mode == "audit":
        info = audit_model(args.model)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(info, f, indent=2)
        print(json.dumps(info, indent=2))
        sys.exit(0 if info["audit_passed"] else 1)

    audit_info = audit_model(args.model)
    print(
        f"[AUDIT] {args.model}: {audit_info['size_bytes']:,} B ({audit_info['size_kb']:.3f} KB <= 63.80 KB: "
        f"{audit_info['within_sram_budget']}) | sha256={audit_info['sha256'][:16]}...",
        flush=True,
    )
    if not audit_info["within_sram_budget"]:
        raise RuntimeError(f"MODEL EXCEEDS 63.80 KB SRAM LIMIT: {audit_info['size_bytes']} > {MAX_MODEL_BYTES}")

    if args.mode == "v2_vs_v1":
        budgets = [float(x.strip()) for x in args.budgets_ms.split(",") if x.strip()]
        v2 = GpuEnginePlayer(
            args.gpu_bin, args.model, scheme=args.scheme, batch=args.batch,
            no_solver=False, split_trees=1, solver_depth=args.solver_depth,
        )
        v1 = GpuEnginePlayer(
            args.v1_bin, args.v1_model, scheme=args.scheme, batch=args.v1_batch,
            no_solver=False, split_trees=1, solver_depth=args.v1_solver_depth,
        )
        rows = []
        try:
            for bms in budgets:
                rows.append(run_v2_vs_v1_match(
                    args.games, openings, v2, v1, bms, args.scheme,
                    args.solver_depth, args.v1_solver_depth, args.clock_mode,
                ))
        finally:
            v2.close()
            v1.close()
        payload = {
            "tag": args.tag,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "v2_audit": audit_info,
            "v1_audit": audit_model(args.v1_model),
            "matches": rows,
        }
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"SAVED v2-vs-v1 -> {args.out}", flush=True)
        return

    # mode == "ladder"
    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    cal = json.load(open(args.cal_file)) if os.path.isfile(args.cal_file) else calibrate_egaroucid_clocks(levels, openings, 8, args.eg_threads)
    gpu = GpuEnginePlayer(
        args.gpu_bin, args.model, scheme=args.scheme, batch=args.batch,
        no_solver=args.no_solver, split_trees=args.split_trees, solver_depth=args.solver_depth,
    )
    results = []
    diags = []
    try:
        for lv in levels:
            base_ms = cal[str(lv)]["mean_game_ms"] if str(lv) in cal else 500.0
            r, d = run_level_match_v2(
                level=lv,
                n_games=args.games,
                openings=openings,
                gpu_player=gpu,
                eg_threads=args.eg_threads,
                base_game_budget_ms=base_ms,
                scheme=args.scheme,
                no_solver=args.no_solver,
                solver_depth=args.solver_depth,
                clock_mode=args.clock_mode,
                safety_factor=args.safety_factor,
                collect_diag=bool(args.diag_out),
            )
            results.append(r)
            if d is not None:
                diags.append(d)
    finally:
        gpu.close()

    payload = {
        "tag": args.tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "gpu_bin": args.gpu_bin,
            "model": args.model,
            "scheme": args.scheme,
            "batch": args.batch,
            "no_solver": args.no_solver,
            "split_trees": args.split_trees,
            "solver_depth": args.solver_depth,
            "clock_mode": args.clock_mode,
            "eg_threads": args.eg_threads,
            "games_per_level": args.games,
            "safety_factor": args.safety_factor,
        },
        "audit": audit_info,
        "levels": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"SAVED MATCH LADDER -> {args.out}", flush=True)

    if args.diag_out and diags:
        os.makedirs(os.path.dirname(args.diag_out), exist_ok=True)
        with open(args.diag_out, "w") as f:
            json.dump(diags, f, indent=2)
        print(f"SAVED DIAGNOSTICS -> {args.diag_out}", flush=True)


if __name__ == "__main__":
    main()
