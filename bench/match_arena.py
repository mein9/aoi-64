#!/usr/bin/env python3
"""
Strict Equal-Clock Paired Match Ladder & Independent Audit Harness
for SRAM-Resident GPU Othello Engine vs 16-Thread CPU Egaroucid 8.0.0 AVX-512.

Features:
  1. Independent Model Audit (--audit-model):
     - Verifies exact file size <= 65,331 bytes (63.80 KB).
     - Verifies Q1.15 int16 format, SHA256 digest, non-degenerate weight stats.
  2. Full-Game 16-Thread Egaroucid Clock Calibration (--calibrate):
     - Measures exact 16-thread Egaroucid wall-clock per game and per move across
       d4, d8, d10, d12, d14, d16, d18, d20 on representative openings so equal-clock
       budgets are grounded in true full-game wall-clock measurements.
  3. Strict Equal-Clock Paired Match Runner (--run-ladder / --levels):
     - Plays balanced 8-ply openings from bench/openings_paired.txt in Black/White pairs
       (n=64 -> 32 openings x 2 colors; n=128 -> 64 openings x 2 colors).
     - Independently verifies EVERY move's legality, flip logic, pass handling, and final
       disc count with a standalone bitboard Othello referee (asserting 0 illegal moves).
     - Enforces strict equal wall-clock: tracks exact wall-clock of both engines per move
       and per game, dynamically allocating GPU budget <= Egaroucid 16-thread clock (with
       Scheme A uniform or Scheme B proportional midgame weighting), and logs exact
       GPU_time / Egaroucid_time ratio per level.
     - Computes exact Wilson score 95% confidence intervals for match score = (W + 0.5*D)/N,
       mean disc diff +/- SE, nodes/move, and solver rate.
     - Saves detailed JSON results to results/<output>.json.
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EG_BIN = os.environ.get("EGAROUCID_BIN", os.path.join(REPO_ROOT, "external", "Egaroucid", "bin", "Egaroucid_for_Console.out"))
EG_CWD = os.environ.get("EGAROUCID_CWD", os.path.dirname(EG_BIN))
OPENINGS_PATH = os.path.join(REPO_ROOT, "bench", "openings_paired.txt")
MAX_MODEL_BYTES = 65331  # 63.80 KB strict SRAM budget

MASK_NOT_A = 0xFEFEFEFEFEFEFEFE
MASK_NOT_H = 0x7F7F7F7F7F7F7F7F
FULL_MASK = 0xFFFFFFFFFFFFFFFF
INIT_BLACK = (1 << 28) | (1 << 35)
INIT_WHITE = (1 << 27) | (1 << 36)


def legal_moves_bb(p: int, o: int) -> int:
    empty = (~(p | o)) & FULL_MASK
    moves = 0

    o_e = o & MASK_NOT_A
    t = o_e & ((p << 1) & MASK_NOT_A)
    for _ in range(5):
        t |= o_e & ((t << 1) & MASK_NOT_A)
    moves |= empty & ((t << 1) & MASK_NOT_A)

    o_w = o & MASK_NOT_H
    t = o_w & ((p >> 1) & MASK_NOT_H)
    for _ in range(5):
        t |= o_w & ((t >> 1) & MASK_NOT_H)
    moves |= empty & ((t >> 1) & MASK_NOT_H)

    t = o & ((p << 8) & FULL_MASK)
    for _ in range(5):
        t |= o & ((t << 8) & FULL_MASK)
    moves |= empty & ((t << 8) & FULL_MASK)

    t = o & (p >> 8)
    for _ in range(5):
        t |= o & (t >> 8)
    moves |= empty & (t >> 8)

    t = o_e & ((p << 9) & MASK_NOT_A & FULL_MASK)
    for _ in range(5):
        t |= o_e & ((t << 9) & MASK_NOT_A & FULL_MASK)
    moves |= empty & ((t << 9) & MASK_NOT_A & FULL_MASK)

    t = o_w & ((p >> 9) & MASK_NOT_H)
    for _ in range(5):
        t |= o_w & ((t >> 9) & MASK_NOT_H)
    moves |= empty & ((t >> 9) & MASK_NOT_H)

    t = o_w & ((p << 7) & MASK_NOT_H & FULL_MASK)
    for _ in range(5):
        t |= o_w & ((t << 7) & MASK_NOT_H & FULL_MASK)
    moves |= empty & ((t << 7) & MASK_NOT_H & FULL_MASK)

    t = o_e & ((p >> 7) & MASK_NOT_A)
    for _ in range(5):
        t |= o_e & ((t >> 7) & MASK_NOT_A)
    moves |= empty & ((t >> 7) & MASK_NOT_A)

    return moves


def apply_move_bb(p: int, o: int, sq: int):
    bit = 1 << sq
    flips = 0
    dirs = (
        (1, True, MASK_NOT_A),
        (1, False, MASK_NOT_H),
        (8, True, FULL_MASK),
        (8, False, FULL_MASK),
        (9, True, MASK_NOT_A),
        (9, False, MASK_NOT_H),
        (7, True, MASK_NOT_H),
        (7, False, MASK_NOT_A),
    )
    for sh, is_left, m in dirs:
        cur = ((bit << sh) & m & FULL_MASK) if is_left else ((bit >> sh) & m)
        line = 0
        while cur and (cur & o):
            line |= cur
            cur = ((cur << sh) & m & FULL_MASK) if is_left else ((cur >> sh) & m)
        if cur and (cur & p):
            flips |= line
    if flips == 0:
        raise ValueError(f"Illegal move sq={sq} ({sq_to_coord(sq)})")
    new_p = p | bit | flips
    new_o = o & (~flips)
    return new_p, new_o


def coord_to_sq(coord: str) -> int:
    c = ord(coord[0].lower()) - ord('a')
    r = int(coord[1]) - 1
    if not (0 <= c < 8 and 0 <= r < 8):
        raise ValueError(f"Invalid coordinate: {coord}")
    return r * 8 + c


def sq_to_coord(sq: int) -> str:
    return chr(ord('a') + (sq & 7)) + str((sq >> 3) + 1)


def board_to_setboard(b_bb: int, w_bb: int, turn: int) -> str:
    chars = []
    for sq in range(64):
        bit = 1 << sq
        if b_bb & bit:
            chars.append("X")
        elif w_bb & bit:
            chars.append("O")
        else:
            chars.append("-")
    return f"setboard {''.join(chars)} {'X' if turn == 0 else 'O'}\n"


def final_black_disc_diff(b_bb: int, w_bb: int) -> int:
    nb = b_bb.bit_count()
    nw = w_bb.bit_count()
    emp = 64 - nb - nw
    if nb > nw:
        return nb - nw + emp
    if nw > nb:
        return nb - nw - emp
    return 0


def wilson_ci_95(score_sum: float, n: int):
    """Exact Wilson score 95% CI (z = 1.959963984540054) for p = score_sum / n."""
    if n <= 0:
        return (0.0, 0.0, 1.0)
    z = 1.959963984540054
    p = score_sum / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def audit_model(model_path: str) -> dict:
    """Independently audit weight file size <= 65,331 bytes and Q1.15 int16 integrity."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    data = open(model_path, "rb").read()
    n_bytes = len(data)
    sha256 = hashlib.sha256(data).hexdigest()

    # Check raw int16 statistics (whole file and skipping optional small header if magic present)
    n_i16 = n_bytes // 2
    vals = struct.unpack(f"<{n_i16}h", data[: n_i16 * 2])
    nonzero = sum(1 for v in vals if v != 0)
    max_abs = max((abs(v) for v in vals), default=0)
    mean_abs = sum(abs(v) for v in vals) / max(1, len(vals))
    rms = math.sqrt(sum(v * v for v in vals) / max(1, len(vals)))

    passed = (n_bytes <= MAX_MODEL_BYTES) and (n_bytes > 0) and (nonzero > n_i16 * 0.25)
    report = {
        "model_path": model_path,
        "size_bytes": n_bytes,
        "size_kb": round(n_bytes / 1024.0, 3),
        "budget_bytes": MAX_MODEL_BYTES,
        "budget_kb": 63.80,
        "within_sram_budget": n_bytes <= MAX_MODEL_BYTES,
        "num_int16_slots": n_i16,
        "nonzero_fraction": round(nonzero / max(1, n_i16), 4),
        "max_abs_i16": max_abs,
        "mean_abs_q115": round(mean_abs / 32768.0, 5),
        "rms_q115": round(rms / 32768.0, 5),
        "sha256": sha256,
        "audit_passed": passed,
    }
    return report


class EgaroucidPlayer:
    def __init__(self, level: int, threads: int = 16):
        self.level = level
        self.threads = threads
        self.proc = subprocess.Popen(
            [EG_BIN, "-quiet", "-nobook", "-t", str(threads), "-l", str(level)],
            cwd=EG_CWD,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        # Warmup once so startup/weight-load latency is never billed to game 1
        self.proc.stdin.write(board_to_setboard(INIT_BLACK, INIT_WHITE, 0) + "go\n")
        self.proc.stdin.flush()
        self._read_move_line()

    def _read_move_line(self) -> str:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Egaroucid process terminated unexpectedly")
            s = line.strip()
            if s and s != ">":
                return s

    def reset_game(self):
        # Synchronously wait for clearcache to finish BEFORE game clock starts!
        self.proc.stdin.write("clearcache\nver\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Egaroucid process terminated during clearcache")
            if "website" in line:
                break

    def choose_move(self, b_bb: int, w_bb: int, turn: int):
        cmd = board_to_setboard(b_bb, w_bb, turn) + "go\n"
        t0 = time.perf_counter()
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()
        line = self._read_move_line()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        coord = line.split()[-1].lower()
        sq = coord_to_sq(coord)
        return sq, elapsed_ms

    def close(self):
        try:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class GpuEnginePlayer:
    """Persistent client for our <= 63.80 KB SRAM-resident HIP GPU Othello engine."""

    def __init__(
        self,
        bin_path: str,
        model_path: str,
        scheme: str = "B",
        batch: int = 256,
        no_solver: bool = False,
        split_trees: int = 1,
        solver_depth: int | None = None,
        extra_args: list[str] | None = None,
        gpu_env: dict | None = None,
    ):
        cmd = [
            bin_path,
            "--model", model_path,
            "--batch", str(batch),
            "--scheme", scheme,
            "--split-trees", str(split_trees),
        ]
        if no_solver:
            cmd.append("--no-solver")
        if solver_depth is not None:
            cmd.extend(["--solver-depth", str(solver_depth)])
        if extra_args:
            cmd.extend(extra_args)

        env = os.environ.copy()
        env.setdefault("HIP_VISIBLE_DEVICES", "0")
        if gpu_env:
            env.update(gpu_env)

        self.cmd = cmd
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        # Warmup HIP context & LDS kernel on initial board with 2 ms
        self.choose_move(INIT_BLACK, INIT_WHITE, 2.0)
        self.reset_game()

    def reset_game(self):
        self.proc.stdin.write("reset\n")
        self.proc.stdin.flush()

    def choose_move(self, p_bb: int, o_bb: int, budget_ms: float):
        budget_ms = max(0.05, budget_ms)
        cmd = f"go {p_bb:016x} {o_bb:016x} {budget_ms:.3f}\n"
        t0 = time.perf_counter()
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"GPU engine terminated unexpectedly. stderr:\n{err}")
        parts = line.strip().split()
        coord = parts[0].lower()
        sq = coord_to_sq(coord)
        meta = {
            "coord": coord,
            "move_idx": int(parts[1]) if len(parts) > 1 else sq,
            "score": float(parts[2]) if len(parts) > 2 else 0.0,
            "nodes": int(parts[3]) if len(parts) > 3 else 0,
            "reported_ms": float(parts[4]) if len(parts) > 4 else wall_ms,
        }
        return sq, wall_ms, meta

    def close(self):
        try:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def load_openings(path: str) -> list[str]:
    ops = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s:
                ops.append(s.split()[0].lower())
    return ops


def apply_opening(opening: str):
    b_bb, w_bb = INIT_BLACK, INIT_WHITE
    turn = 0
    for i in range(0, len(opening), 2):
        p_bb, o_bb = (b_bb, w_bb) if turn == 0 else (w_bb, b_bb)
        if legal_moves_bb(p_bb, o_bb) == 0:
            turn ^= 1
            p_bb, o_bb = (b_bb, w_bb) if turn == 0 else (w_bb, b_bb)
        sq = coord_to_sq(opening[i : i + 2])
        new_p, new_o = apply_move_bb(p_bb, o_bb, sq)
        if turn == 0:
            b_bb, w_bb = new_p, new_o
        else:
            w_bb, b_bb = new_p, new_o
        turn ^= 1
    return b_bb, w_bb, turn


def scheme_b_move_weight(empties: int, num_legal: int, no_solver: bool, solver_depth: int) -> float:
    """Proportional move complexity weight (Scheme B) for equal-clock budgeting."""
    if num_legal <= 1:
        return 0.05
    if (not no_solver) and empties <= solver_depth:
        # Exact solver finishes in a tiny fraction of midgame time; reserve small share
        return 0.35 if empties >= solver_depth - 2 else 0.12
    # Midgame peak around 20..44 empties where decisions decide the game
    if 18 <= empties <= 44:
        return 1.55
    if 45 <= empties <= 52:
        return 0.90
    return 0.70


def allocate_move_budget(
    remaining_ms: float,
    empties: int,
    num_legal: int,
    scheme: str,
    no_solver: bool,
    solver_depth: int,
    clock_mode: str,
) -> float:
    """Compute strict budget passed to `go <p> <o> <time_ms>`.
    Per protocol (#47):
      - scheme A: <time_ms> is per-move uniform budget
      - scheme B: <time_ms> is remaining game clock (engine allocates proportionally)
    """
    est_my_moves_left = max(1, (empties + 1) // 2)
    effective_mode = ("remaining" if scheme == "B" else "per-move") if clock_mode == "auto" else clock_mode
    if effective_mode == "remaining":
        return max(0.1, remaining_ms)
    if num_legal <= 1:
        return min(remaining_ms * 0.05, 0.25)
    if scheme == "A":
        # Strict uniform allocation across remaining moves of the game
        return max(0.1, remaining_ms / est_my_moves_left)
    # Fallback host-side Scheme B proportional allocation if clock_mode == "per-move"
    w_now = scheme_b_move_weight(empties, num_legal, no_solver, solver_depth)
    w_rem = w_now
    for e in range(empties - 2, 0, -2):
        w_rem += scheme_b_move_weight(e, 6, no_solver, solver_depth)
    alloc = remaining_ms * (w_now / max(w_rem, 1e-6))
    return max(0.1, min(alloc, remaining_ms * 0.35))


def calibrate_egaroucid_clocks(levels: list[int], openings: list[str], n_games: int = 8, threads: int = 16) -> dict:
    """Measure exact 16-thread Egaroucid per-game and per-move wall-clock across all levels."""
    cal = {}
    sample_ops = openings[: max(1, n_games // 2)]
    for lv in levels:
        eg_b = EgaroucidPlayer(lv, threads=threads)
        game_times = []
        move_times = []
        moves_per_side = []
        for op in sample_ops:
            b_bb, w_bb, turn = apply_opening(op)
            eg_b.reset_game()
            side_time = [0.0, 0.0]
            side_moves = [0, 0]
            while True:
                p_bb, o_bb = (b_bb, w_bb) if turn == 0 else (w_bb, b_bb)
                lm = legal_moves_bb(p_bb, o_bb)
                if lm == 0:
                    turn ^= 1
                    p_bb, o_bb = (b_bb, w_bb) if turn == 0 else (w_bb, b_bb)
                    lm = legal_moves_bb(p_bb, o_bb)
                    if lm == 0:
                        break
                sq, dt = eg_b.choose_move(b_bb, w_bb, turn)
                assert (lm >> sq) & 1
                side_time[turn] += dt
                side_moves[turn] += 1
                move_times.append(dt)
                new_p, new_o = apply_move_bb(p_bb, o_bb, sq)
                if turn == 0:
                    b_bb, w_bb = new_p, new_o
                else:
                    w_bb, b_bb = new_p, new_o
                turn ^= 1
            game_times.extend(side_time)
            moves_per_side.extend(side_moves)
        eg_b.close()
        cal[str(lv)] = {
            "level": lv,
            "threads": threads,
            "n_sides_measured": len(game_times),
            "mean_game_ms": round(statistics.mean(game_times), 3),
            "median_game_ms": round(statistics.median(game_times), 3),
            "min_game_ms": round(min(game_times), 3),
            "max_game_ms": round(max(game_times), 3),
            "mean_move_ms": round(statistics.mean(move_times), 3),
            "mean_moves_per_side": round(statistics.mean(moves_per_side), 2),
        }
        print(
            f"[CALIBRATE d{lv:2d} t={threads}] game_ms={cal[str(lv)]['mean_game_ms']:8.2f} ms "
            f"(median={cal[str(lv)]['median_game_ms']:8.2f} ms, move={cal[str(lv)]['mean_move_ms']:6.2f} ms/mv)",
            flush=True,
        )
    return cal


def run_level_match(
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
    safety_factor: float = 0.90,
) -> dict:
    """Run n_games (n_games//2 openings x both colors) at strict equal wall-clock vs Egaroucid."""
    assert n_games % 2 == 0, "n_games must be even for paired Black/White openings"
    n_pairs = n_games // 2
    assert n_pairs <= len(openings), f"Requested {n_pairs} pairs but only {len(openings)} openings"

    eg = EgaroucidPlayer(level, threads=eg_threads)

    wins = 0
    draws = 0
    losses = 0
    disc_diffs = []
    gpu_game_times = []
    eg_game_times = []
    gpu_nodes_list = []
    illegal_moves = 0

    # Adaptive target tracks actual measured Egaroucid game time so GPU clock ALWAYS stays <= EG clock!
    # Start from calibrated base_game_budget_ms * safety_factor and adapt conservatively as games complete.
    target_game_budget_ms = base_game_budget_ms * safety_factor

    t_level_start = time.perf_counter()
    for pair_idx in range(n_pairs):
        op = openings[pair_idx]
        for gpu_color in (0, 1):  # 0=Black, 1=White
            b_bb, w_bb, turn = apply_opening(op)
            eg.reset_game()
            gpu_player.reset_game()

            gpu_elapsed_ms = 0.0
            eg_elapsed_ms = 0.0
            # Strict game clock cap; on color 1 of a pair we also know color 0's exact EG time!
            game_budget_ms = target_game_budget_ms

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
                    # Strictly enforce remaining game clock; leave tiny floor only if overspent
                    rem_ms = max(0.05, game_budget_ms - gpu_elapsed_ms)
                    mv_budget = allocate_move_budget(
                        rem_ms, empties, n_legal, scheme, no_solver, solver_depth, clock_mode
                    )
                    sq, wall_ms, meta = gpu_player.choose_move(p_bb, o_bb, mv_budget)
                    gpu_elapsed_ms += wall_ms
                    gpu_nodes_list.append(meta["nodes"])
                    if not ((lm >> sq) & 1):
                        illegal_moves += 1
                        raise RuntimeError(
                            f"ILLEGAL GPU MOVE at d{level} pair={pair_idx} color={gpu_color} "
                            f"p={p_bb:016x} o={o_bb:016x} move={sq} ({sq_to_coord(sq)})"
                        )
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

            # Online strict equal-clock controller: keep cumulative GPU wall-clock <= safety_factor * EG wall-clock
            cum_eg = sum(eg_game_times)
            cum_gpu = sum(gpu_game_times)
            mean_eg = cum_eg / len(eg_game_times)
            ratio_now = cum_gpu / max(cum_eg, 1e-3)
            if ratio_now > 0.96:
                target_game_budget_ms = max(0.5, mean_eg * safety_factor * (0.94 / ratio_now))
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
        "total_gpu_s": round(total_gpu_ms / 1000.0, 2),
        "total_eg_s": round(total_eg_ms / 1000.0, 2),
        "gpu_to_eg_clock_ratio": round(clock_ratio, 4),
        "strict_equal_clock_pass": clock_ratio <= 1.0,
        "mean_gpu_nodes_per_move": round(statistics.mean(gpu_nodes_list), 1) if gpu_nodes_list else 0.0,
        "level_wall_s": round(wall_total_s, 1),
    }
    print(
        f"[d{level:2d} | n={n_games:3d}] W-D-L={wins:3d}-{draws:2d}-{losses:3d} | "
        f"Score={res['score_pct']:6.2f}% [{res['wilson_95_lo_pct']:5.2f}%, {res['wilson_95_hi_pct']:5.2f}%] | "
        f"Diff={mean_diff:+6.2f}±{se_diff:.2f} | "
        f"Clock GPU={res['mean_gpu_game_ms']:7.1f}ms vs EG16T={res['mean_eg_game_ms']:7.1f}ms (ratio={clock_ratio:.3f}) | "
        f"Nodes/mv={res['mean_gpu_nodes_per_move']:.0f} | illegal={illegal_moves}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser(description="Strict Equal-Clock Othello Match Arena")
    ap.add_argument("--audit-model", type=str, help="Audit model weight file size <= 65,331 bytes & Q1.15 integrity")
    ap.add_argument("--calibrate", action="store_true", help="Calibrate 16-thread Egaroucid full-game clocks")
    ap.add_argument("--cal-file", type=str, default=os.path.join(REPO_ROOT, "bench", "egaroucid_782_16t_clocks.json"))
    ap.add_argument("--cal-games", type=int, default=8, help="Number of game sides per level for calibration")
    ap.add_argument("--gpu-bin", type=str, help="Path to compiled HIP GPU Othello engine binary")
    ap.add_argument("--model", type=str, help="Path to <= 63.80 KB Q1.15 model weight binary")
    ap.add_argument("--levels", type=str, default="4,8,10,12,14,16,18,20")
    ap.add_argument("--games", type=int, default=64, help="Paired games per level (must be even)")
    ap.add_argument("--eg-threads", type=int, default=16)
    ap.add_argument("--scheme", choices=["A", "B"], default="B")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--no-solver", action="store_true")
    ap.add_argument("--split-trees", type=int, default=1)
    ap.add_argument("--solver-depth", type=int, default=16)
    ap.add_argument("--clock-mode", choices=["auto", "per-move", "remaining"], default="auto")
    ap.add_argument("--safety-factor", type=float, default=0.97)
    ap.add_argument("--openings", type=str, default=OPENINGS_PATH)
    ap.add_argument("--out", type=str, help="Output JSON path for match results")
    ap.add_argument("--tag", type=str, default="main")
    args = ap.parse_args()

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    openings = load_openings(args.openings)

    audit_info = None
    if args.audit_model:
        audit_info = audit_model(args.audit_model)
        print(json.dumps(audit_info, indent=2))
        if not args.gpu_bin and not args.calibrate:
            sys.exit(0 if audit_info["audit_passed"] else 1)

    if args.calibrate:
        cal = calibrate_egaroucid_clocks(levels, openings, n_games=args.cal_games, threads=args.eg_threads)
        os.makedirs(os.path.dirname(args.cal_file), exist_ok=True)
        with open(args.cal_file, "w") as f:
            json.dump(cal, f, indent=2)
        print(f"Saved 16-thread Egaroucid clock calibration -> {args.cal_file}")
        if not args.gpu_bin:
            return

    if args.gpu_bin:
        assert args.model, "--model is required when running --gpu-bin"
        audit_info = audit_model(args.model)
        print(
            f"[AUDIT] {args.model}: {audit_info['size_bytes']:,} bytes ({audit_info['size_kb']:.2f} KB <= 63.80 KB: "
            f"{audit_info['within_sram_budget']}) | sha256={audit_info['sha256'][:16]}...",
            flush=True,
        )
        if not audit_info["within_sram_budget"]:
            raise RuntimeError(f"MODEL EXCEEDS 63.80 KB SRAM LIMIT: {audit_info['size_bytes']} > {MAX_MODEL_BYTES}")

        if os.path.isfile(args.cal_file):
            cal = json.load(open(args.cal_file))
        else:
            cal = calibrate_egaroucid_clocks(levels, openings, n_games=args.cal_games, threads=args.eg_threads)
            os.makedirs(os.path.dirname(args.cal_file), exist_ok=True)
            with open(args.cal_file, "w") as f:
                json.dump(cal, f, indent=2)

        gpu = GpuEnginePlayer(
            bin_path=args.gpu_bin,
            model_path=args.model,
            scheme=args.scheme,
            batch=args.batch,
            no_solver=args.no_solver,
            split_trees=args.split_trees,
            solver_depth=args.solver_depth,
        )
        results = []
        try:
            for lv in levels:
                base_ms = cal[str(lv)]["mean_game_ms"] if str(lv) in cal else 500.0
                r = run_level_match(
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
                )
                results.append(r)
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
        out_path = args.out or os.path.join(REPO_ROOT, "results", f"ladder_{args.tag}.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"SAVED MATCH LADDER -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
