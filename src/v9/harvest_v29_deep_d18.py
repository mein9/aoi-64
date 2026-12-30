#!/usr/bin/env python3
"""
Aoi-64 V29 Deep-Horizon L17/L18 Competitive Harvester (`emp = 23..52`, `|v| <= 18`).

Closes the L10-L12 -> L17/L18 teacher horizon gap across the entire competitive midgame:
  - 47..52: 15%
  - 39..46: 25%
  - 31..38: 35%
  - 23..30: 25%
  - Margin mix: ~60% razor-close |v|<=6 + ~40% competitive medium 7<=|v|<=18 (balanced global value+WDL!)

Hard invariants:
  - Strict 0 D4-canonical overlap against ALL 4 holdouts (val_d18, val_corpus,
    openings_paired, heldout_openings) checking BOTH (P, O) AND color-swapped (O, P)!
  - Strict 0 D4-canonical self-duplicates.
  - Strictly <= 16 CPU workers, clean teardown (0 stray Egaroucid processes).
  - Exact 20-byte struct V28_CLOSE_DT: (P:u8, O:u8, move:u1, val:i1, empties:u1, flags:u1).
"""

import argparse
import multiprocessing as mp
import os
import random
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v9")
sys.path.insert(0, "/home/matt/Work/othello-sram-gpu/src/v6")

from harvest_v24_hint64 import (
    EG_BIN, EG_CWD, V5_DT, V19_BIN, V21_BIN, V9_TRAIN_PATH,
    d4_canonical, legal_moves_bb, bb_to_setboard, coord_to_sq,
    build_strict_eval_forbid,
)
from screen_v7g_vs_v7b import load_v6train

ROW_RE = re.compile(r"^\|\s*\d+\s*\|\s*[^|]+\|\s*([a-hA-H][1-8])\s*\|\s*([+-]?\d+)\s*\|")

V28_CLOSE_DT = np.dtype([
    ("P", "<u8"),
    ("O", "<u8"),
    ("move", "u1"),
    ("val", "i1"),
    ("empties", "u1"),
    ("flags", "u1"),
], align=False)  # exact 20 B / rec


def build_strict_eval_forbid_both_colors() -> set:
    base = build_strict_eval_forbid()
    both = set(base)
    for p, o in base:
        both.add(d4_canonical(o, p))
    return both


def sample_deep_candidates(target_n: int, excl_eval_both: set, seed: int):
    rng = random.Random(seed)
    strata = [
        ("47..52", 47, 52, 0.15),
        ("39..46", 39, 46, 0.25),
        ("31..38", 31, 38, 0.35),
        ("23..30", 23, 30, 0.25),
    ]
    close_pools = {name: [] for name, _, _, _ in strata}
    med_pools   = {name: [] for name, _, _, _ in strata}
    caps_c = {name: max(600, int(target_n * sh * 0.65 * 1.4)) for name, _, _, sh in strata}
    caps_m = {name: max(500, int(target_n * sh * 0.45 * 1.4)) for name, _, _, sh in strata}
    seen = set(excl_eval_both)

    def add_pool(P_arr, O_arr, emp_arr, val_arr):
        n = len(P_arr)
        order = np.arange(n)
        np.random.default_rng(seed + n).shuffle(order)
        for idx in order:
            em = int(emp_arr[idx])
            if em < 23 or em > 52:
                continue
            v = abs(int(val_arr[idx]))
            if v > 18:
                continue
            if em >= 47:   sname = "47..52"
            elif em >= 39: sname = "39..46"
            elif em >= 31: sname = "31..38"
            else:          sname = "23..30"
            is_close = (v <= 6)
            if is_close and len(close_pools[sname]) >= caps_c[sname]:
                continue
            if (not is_close) and len(med_pools[sname]) >= caps_m[sname]:
                continue
            P = int(P_arr[idx]); O = int(O_arr[idx])
            if (P & O) != 0:
                continue
            lm = legal_moves_bb(P, O)
            if lm.bit_count() < 2:
                continue
            ck = d4_canonical(P, O)
            ck_sw = d4_canonical(O, P)
            if ck in seen or ck_sw in seen:
                continue
            seen.add(ck)
            if is_close:
                close_pools[sname].append((P, O, em))
            else:
                med_pools[sname].append((P, O, em))
            if all(len(close_pools[nm]) >= caps_c[nm] and len(med_pools[nm]) >= caps_m[nm] for nm, _, _, _ in strata):
                break

    # Prioritize fresh novel midgame boards (v19/v21), then fill all 4 strata from v9_train
    for pth in (V19_BIN, V21_BIN):
        if os.path.isfile(pth):
            arr = np.fromfile(pth, dtype=V5_DT)
            add_pool(arr["P"], arr["O"], arr["empties"], arr["val"])

    if os.path.isfile(V9_TRAIN_PATH):
        recs = load_v6train(V9_TRAIN_PATH)
        add_pool(recs["P"], recs["O"], recs["empties"], recs["value"])

    selected = []
    for name, lo, hi, sh in strata:
        want = max(1, int(round(target_n * sh)))
        want_c = int(round(want * 0.60))
        want_m = want - want_c
        rng.shuffle(close_pools[name])
        rng.shuffle(med_pools[name])
        tc = close_pools[name][:want_c]
        tm = med_pools[name][:want_m]
        rem = want - len(tc) - len(tm)
        if rem > 0:
            tc.extend(close_pools[name][len(tc):len(tc) + rem])
        selected.extend(tc)
        selected.extend(tm)
    rng.shuffle(selected)
    return selected[:target_n]


def worker_deep(args_tuple):
    wid, chunk, level, hash_bits, n_procs = args_tuple
    proc = subprocess.Popen(
        [EG_BIN, "-nobook", "-t", "1", "-l", str(level), "-hash", str(hash_bits)],
        cwd=EG_CWD,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    out = []
    t0 = time.time()
    try:
        for idx, (P, O, emp) in enumerate(chunk):
            lm = legal_moves_bb(P, O)
            proc.stdin.write(bb_to_setboard(P, O) + "\nhint 1\nver\n")
            proc.stdin.flush()
            best_sq = -1
            best_sc = -128
            while True:
                ln = proc.stdout.readline()
                if not ln:
                    break
                m = ROW_RE.match(ln.strip())
                if m and best_sq < 0:
                    best_sq = coord_to_sq(m.group(1))
                    best_sc = int(np.clip(int(m.group(2)), -64, 64))
                if "website" in ln:
                    break
            if best_sq >= 0 and ((lm >> best_sq) & 1):
                flags = ((level & 0x7F) << 1) | (1 if abs(best_sc) <= 6 else 0)
                out.append((P, O, best_sq, best_sc, emp, flags))
            if wid == 0 and ((idx + 1) % 200 == 0 or (idx + 1) == len(chunk)):
                el = max(1e-3, time.time() - t0)
                rate = n_procs * (idx + 1) / el
                print(
                    f"  [V29-Deep-d{level} w0] {idx+1}/{len(chunk)} "
                    f"({100.0*(idx+1)/max(1,len(chunk)):.0f}%) in {el:.1f}s (~{rate:.1f} pos/s)",
                    flush=True,
                )
    finally:
        try:
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=2)
        except Exception:
            proc.kill()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-only", action="store_true", help="1T 20-board speed probe at l=18 vs l=17")
    ap.add_argument("--target", type=int, default=28000)
    ap.add_argument("--level", type=int, default=18)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--hash-bits", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2029)
    ap.add_argument("--out", type=str, default="/home/matt/Work/othello-sram-gpu/results/v9_p2/corpus_v29_deep_d18.bin")
    args = ap.parse_args()

    t0 = time.time()
    excl_both = build_strict_eval_forbid_both_colors()
    print(f"[V29-Deep] Eval forbid set (both colors): {len(excl_both):,} canonical D4 keys", flush=True)

    if args.probe_only:
        cands = sample_deep_candidates(20, excl_both, args.seed)
        for lvl in (18, 17):
            tp = time.time()
            got = worker_deep((99, cands, lvl, args.hash_bits, 1))
            dt = time.time() - tp
            r1 = len(got) / max(1e-3, dt)
            # Conservative 13.5x SMT/turbo scaling on 16T Zen4
            r16_est = r1 * 13.5
            print(f"[PROBE l={lvl}] {len(got)}/20 bds in {dt:.2f}s => {r1:.2f} pos/s/1T (~{r16_est:.1f} pos/s/16T => ~{int(r16_est*600):,} in 10m)", flush=True)
        return

    cands = sample_deep_candidates(args.target, excl_both, args.seed)
    b_cnt = {"47..52": 0, "39..46": 0, "31..38": 0, "23..30": 0}
    for _, _, em in cands:
        if em >= 47:   b_cnt["47..52"] += 1
        elif em >= 39: b_cnt["39..46"] += 1
        elif em >= 31: b_cnt["31..38"] += 1
        else:          b_cnt["23..30"] += 1
    print(f"[V29-Deep-d{args.level}] Sampled {len(cands):,} unique competitive candidates in {time.time()-t0:.1f}s: {b_cnt}", flush=True)

    n_procs = min(16, max(1, args.procs), max(1, len(cands)))
    chunks = [cands[i::n_procs] for i in range(n_procs)]
    work = [(wid, ch, args.level, args.hash_bits, n_procs) for wid, ch in enumerate(chunks) if ch]
    t_h = time.time()
    all_recs = []
    with mp.Pool(processes=len(work)) as pool:
        for part in pool.map(worker_deep, work):
            all_recs.extend(part)
    dt = time.time() - t_h

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    arr = np.empty(len(all_recs), dtype=V28_CLOSE_DT)
    for i, (P, O, mv, sc, emp, fl) in enumerate(all_recs):
        arr[i] = (P, O, mv, sc, emp, fl)
    tmp = args.out + ".tmp"
    arr.tofile(tmp)
    os.replace(tmp, args.out)

    chk = np.fromfile(args.out, dtype=V28_CLOSE_DT)
    seen = set()
    leaks = dups = bad_mv = 0
    for i in range(len(chk)):
        P = int(chk["P"][i]); O = int(chk["O"][i]); mv = int(chk["move"][i])
        if (P & O) != 0 or ((legal_moves_bb(P, O) >> mv) & 1) == 0:
            bad_mv += 1
        ck = d4_canonical(P, O)
        if ck in excl_both or d4_canonical(O, P) in excl_both:
            leaks += 1
        if ck in seen:
            dups += 1
        seen.add(ck)
    n_c6 = int((np.abs(chk["val"]) <= 6).sum())
    n_c16 = int((np.abs(chk["val"]) <= 16).sum())
    print(
        f"=== [V29-Deep-d{args.level} COMPLETE] N={len(chk):,} ({os.path.getsize(args.out):,} B) in {dt/60:.2f}m "
        f"({len(chk)/max(1e-3,dt):.1f} pos/s) | leaks(both-color)={leaks} dups={dups} bad_mv={bad_mv} | "
        f"|v|<=6: {100.0*n_c6/max(1,len(chk)):.1f}% | |v|<=16: {100.0*n_c16/max(1,len(chk)):.1f}% ===",
        flush=True,
    )
    assert leaks == 0 and dups == 0 and bad_mv == 0


if __name__ == "__main__":
    main()
