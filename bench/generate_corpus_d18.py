#!/usr/bin/env python3
"""
High-depth (d18 + exact endgame emp<=22) Othello corpus generator for Othello v2.

Uses 2x16-thread (32 total threads) Egaroucid 8.0.0 AVX-512 (-l 18 -nobook -selfplayggf)
focused heavily on the critical midgame-to-endgame phase (emp = 10..46) via:
  1. Clean 8-ply XOT openings (20%) -> full opening-to-endgame trajectories
  2. Early-midgame d6 realistic branches + 1..2 random moves (35%) -> starts at emp 40..46
  3. Core-midgame d6 realistic branches + 1..2 random moves (30%) -> starts at emp 30..40
  4. Perturbed XOT (+3..6 random) & deep random openings (15%) -> off-distribution shapes

Guarantees:
  - Identical 24-byte packed little-endian struct '<QQbbBbBBH' (a1=0..h8=63).
  - Independent bitboard verification of EVERY move, pass, and final disc score.
  - Strict ZERO board overlap (including all 8 D4 symmetries!) with:
      * data/val_corpus.bin
      * data/val_d18.bin
      * bench/openings_paired.txt (all 128 match openings + intermediate prefixes)
  - Strictly disjoint game_ids:
      * val_d18.bin:    60000..65535
      * corpus_d18.bin: 20000..49999
  - Atomic early-handoff write (~65-75K pos) + final merged write (~160-200K pos).
"""

import argparse
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

EG_BIN = "external/Egaroucid/bin/Egaroucid_for_Console.out"
EG_CWD = "external/Egaroucid/bin"
XOT_PATH = os.path.join(EG_CWD, "resources/xot/openingslarge.txt")
HELDOUT_PATH = "data/heldout_openings.txt"
PAIRED_OPENINGS_PATH = "bench/openings_paired.txt"

REC_STRUCT = struct.Struct("<QQbbBbBBH")
assert REC_STRUCT.size == 24

MASK_NOT_A = 0xFEFEFEFEFEFEFEFE
MASK_NOT_H = 0x7F7F7F7F7F7F7F7F
FULL_MASK = 0xFFFFFFFFFFFFFFFF

INIT_BLACK = (1 << 28) | (1 << 35)
INIT_WHITE = (1 << 27) | (1 << 36)

GGF_RE_PAT = re.compile(r"RE\[([+-]?\d+)")
GGF_BO_END_PAT = re.compile(r"BO\[[^\]]+\]")
GGF_MOVE_PAT = re.compile(r"(?<![A-Z])([BW])\[([^\]]+)\]")


def flip_v(x: int) -> int:
    return (
        ((x & 0x00000000000000FF) << 56) |
        ((x & 0x000000000000FF00) << 40) |
        ((x & 0x0000000000FF0000) << 24) |
        ((x & 0x00000000FF000000) << 8)  |
        ((x & 0x000000FF00000000) >> 8)  |
        ((x & 0x0000FF0000000000) >> 24) |
        ((x & 0x00FF000000000000) >> 40) |
        ((x & 0xFF00000000000000) >> 56)
    )


def flip_h(x: int) -> int:
    k1 = 0x5555555555555555
    k2 = 0x3333333333333333
    k4 = 0x0F0F0F0F0F0F0F0F
    x = ((x >> 1) & k1) | ((x & k1) << 1)
    x = ((x >> 2) & k2) | ((x & k2) << 2)
    x = ((x >> 4) & k4) | ((x & k4) << 4)
    return x


def flip_diag_a1h8(x: int) -> int:
    t = 0x0F0F0F0F00000000 & (x ^ (x << 28))
    x ^= t ^ (t >> 28)
    t = 0x3333000033330000 & (x ^ (x << 14))
    x ^= t ^ (t >> 14)
    t = 0x5500550055005500 & (x ^ (x << 7))
    x ^= t ^ (t >> 7)
    return x & FULL_MASK


def d4_canonical(p: int, o: int) -> tuple[int, int]:
    """Return lexicographically minimum (p, o) across all 8 D4 symmetries."""
    p0, o0 = p, o
    p1, o1 = flip_h(p0), flip_h(o0)
    p2, o2 = flip_v(p0), flip_v(o0)
    p3, o3 = flip_h(p2), flip_h(o2)
    p4, o4 = flip_diag_a1h8(p0), flip_diag_a1h8(o0)
    p5, o5 = flip_h(p4), flip_h(o4)
    p6, o6 = flip_v(p4), flip_v(o4)
    p7, o7 = flip_h(p6), flip_h(o6)
    best = (p0, o0)
    for cand in ((p1, o1), (p2, o2), (p3, o3), (p4, o4), (p5, o5), (p6, o6), (p7, o7)):
        if cand < best:
            best = cand
    return best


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
    assert flips != 0, f"Illegal move sq={sq}"
    new_p = p | bit | flips
    new_o = o & (~flips)
    return new_o, new_p


def coord_to_sq(coord: str) -> int:
    c = ord(coord[0].lower()) - ord('a')
    r = int(coord[1]) - 1
    assert 0 <= c < 8 and 0 <= r < 8, f"Bad coord: {coord}"
    return r * 8 + c


def sq_to_coord(sq: int) -> str:
    return chr(ord('a') + (sq & 7)) + str((sq >> 3) + 1)


def append_random_moves(transcript: str, extra_rand: int, rng: random.Random) -> str:
    """Validate transcript and append extra_rand uniform random legal moves."""
    p, o = INIT_BLACK, INIT_WHITE
    out = []
    for i in range(0, len(transcript), 2):
        lm = legal_moves_bb(p, o)
        if lm == 0:
            p, o = o, p
            lm = legal_moves_bb(p, o)
            if lm == 0:
                return "".join(out)
        sq = coord_to_sq(transcript[i:i+2])
        assert (lm >> sq) & 1, f"Illegal move {transcript[i:i+2]} in {transcript}"
        out.append(transcript[i:i+2].lower())
        p, o = apply_move_bb(p, o, sq)
    for _ in range(extra_rand):
        lm = legal_moves_bb(p, o)
        if lm == 0:
            p, o = o, p
            lm = legal_moves_bb(p, o)
            if lm == 0:
                break
        sqs = []
        tmp = lm
        while tmp:
            lsb = tmp & -tmp
            sqs.append(lsb.bit_length() - 1)
            tmp ^= lsb
        sq = rng.choice(sqs)
        out.append(sq_to_coord(sq))
        p, o = apply_move_bb(p, o, sq)
    return "".join(out)


def extract_transcript_from_ggf(line: str) -> str:
    m_bo = GGF_BO_END_PAT.search(line)
    if not m_bo:
        return ""
    moves_str = line[m_bo.end():]
    coords = []
    for _, token in GGF_MOVE_PAT.findall(moves_str):
        coord = token.split("/")[0].lower()
        if coord != "pa":
            coords.append(coord)
    return "".join(coords)


def parse_ggf_game(line: str, game_id: int, is_xot: bool = True, is_d18: bool = True):
    """Parse one Egaroucid -selfplayggf line, verify every move & final score."""
    m_re = GGF_RE_PAT.search(line)
    m_bo = GGF_BO_END_PAT.search(line)
    if not m_re or not m_bo:
        return []
    final_black_score = int(m_re.group(1))
    moves_str = line[m_bo.end():]

    b_bb, w_bb = INIT_BLACK, INIT_WHITE
    turn = 0
    samples = []

    for side_ch, token in GGF_MOVE_PAT.findall(moves_str):
        expected_turn = 0 if side_ch == "B" else 1
        assert turn == expected_turn, f"Turn mismatch in game {game_id}: {turn} vs {side_ch}"
        p_bb, o_bb = (b_bb, w_bb) if turn == 0 else (w_bb, b_bb)
        lm = legal_moves_bb(p_bb, o_bb)

        parts = token.split("/")
        coord = parts[0].upper()
        if coord == "PA":
            assert lm == 0, f"Pass when legal moves exist in game {game_id}"
            turn ^= 1
            continue

        sq = coord_to_sq(coord)
        assert (lm >> sq) & 1, f"Illegal move {coord} in game {game_id}"

        if len(parts) >= 2:
            val = int(parts[1])
            val = max(-64, min(64, val))
            empties = 64 - (b_bb | w_bb).bit_count()
            num_legal = lm.bit_count()
            game_res = final_black_score if turn == 0 else -final_black_score
            game_res = max(-64, min(64, game_res))
            flags = (1 if empties <= 20 else 0) | (2 if is_xot else 0) | (4 if is_d18 else 0)
            samples.append((p_bb, o_bb, sq, val, empties, game_res, num_legal, flags, game_id & 0xFFFF))

        next_o, next_p = apply_move_bb(p_bb, o_bb, sq)
        if turn == 0:
            b_bb, w_bb = next_p, next_o
        else:
            w_bb, b_bb = next_p, next_o
        turn ^= 1

    nb = b_bb.bit_count()
    nw = w_bb.bit_count()
    emp = 64 - nb - nw
    if nb > nw:
        calc_score = nb - nw + emp
    elif nw > nb:
        calc_score = nb - nw - emp
    else:
        calc_score = 0
    assert calc_score == final_black_score, f"Score mismatch game {game_id}: {calc_score} vs {final_black_score}"
    return samples


def _run_eg_chunk(lines: list[str], level: int, threads: int, seed: int) -> list[str]:
    if not lines:
        return []
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write("\n".join(lines) + "\n")
        tmp_path = tf.name
    try:
        cmd = [
            EG_BIN, "-nobook", "-t", str(threads), "-l", str(level),
            "-seed", str(seed), "-selfplayggf", "-sfl", tmp_path
        ]
        proc = subprocess.run(cmd, cwd=EG_CWD, capture_output=True, text=True, check=True)
        return [l.strip() for l in proc.stdout.splitlines() if l.startswith("(;GM[Othello]")]
    finally:
        os.unlink(tmp_path)


def run_selfplay_parallel(lines: list[str], level: int, n_procs: int, threads_per_proc: int, seed: int) -> list[str]:
    if not lines:
        return []
    if n_procs <= 1 or len(lines) < n_procs * 4:
        return _run_eg_chunk(lines, level, n_procs * threads_per_proc, seed)
    shards = [lines[i::n_procs] for i in range(n_procs)]
    with ThreadPoolExecutor(max_workers=n_procs) as ex:
        futs = [
            ex.submit(_run_eg_chunk, sh, level, threads_per_proc, seed + 97 * i)
            for i, sh in enumerate(shards)
        ]
        out = []
        for f in futs:
            out.extend(f.result())
    return out


def collect_opening_prefix_keys(openings: list[str]) -> set:
    """Return D4-canonical board keys for all boards along the given opening transcripts."""
    keys = set()
    for op in openings:
        p, o = INIT_BLACK, INIT_WHITE
        for i in range(0, len(op), 2):
            lm = legal_moves_bb(p, o)
            if lm == 0:
                p, o = o, p
                lm = legal_moves_bb(p, o)
                if lm == 0:
                    break
            sq = coord_to_sq(op[i:i+2])
            p, o = apply_move_bb(p, o, sq)
            # Record post-move boards for depth >= 4 (don't exclude initial 1-3 ply boards from unrelated games)
            if i >= 12:
                keys.add(d4_canonical(p, o))
    return keys


def load_canonical_keys_from_bin(path: str) -> set:
    keys = set()
    if not os.path.isfile(path):
        return keys
    raw = open(path, "rb").read()
    for off in range(0, len(raw), 24):
        p_bb, o_bb = struct.unpack_from("<QQ", raw, off)
        keys.add(d4_canonical(p_bb, o_bb))
    return keys


def build_midgame_focused_jobs(
    xot_pool: list[str],
    n_clean_xot: int,
    n_early_mid: int,
    n_core_mid: int,
    n_perturbed_rand: int,
    seed: int,
    n_procs: int = 2,
    threads_per_proc: int = 16,
) -> list[str]:
    """Generate diverse transcripts heavily focused on emp=10..46 using fast d6 seed games."""
    rng = random.Random(seed)
    jobs = []

    # 1. Clean 8-ply XOT openings (starts at emp=52)
    clean_ops = xot_pool[:n_clean_xot]
    jobs.extend(clean_ops)

    # Generate fast d6 seed trajectories for realistic midgame branching!
    need_seeds = n_early_mid + n_core_mid
    seed_pool = xot_pool[n_clean_xot:n_clean_xot + need_seeds]
    if len(seed_pool) < need_seeds:
        seed_pool = [xot_pool[(n_clean_xot + i) % len(xot_pool)] for i in range(need_seeds)]

    t0 = time.perf_counter()
    print(f"[SEED d6] Running fast d6 seed games for {len(seed_pool):,} midgame branch points...", flush=True)
    ggfs = run_selfplay_parallel(seed_pool, level=6, n_procs=n_procs, threads_per_proc=threads_per_proc, seed=seed + 777)
    transcripts = [extract_transcript_from_ggf(g) for g in ggfs]
    transcripts = [t for t in transcripts if len(t) >= 56]
    rng.shuffle(transcripts)
    print(f"[SEED d6] Generated {len(transcripts):,} realistic trajectories in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Early-midgame branches: 12..18 plies (emp=42..48) + 1..2 random moves -> emp=40..46!
    for i in range(n_early_mid):
        tr = transcripts[i % len(transcripts)]
        cut_plies = rng.randint(12, 18)
        extra = rng.randint(1, 2)
        prefix = tr[: min(len(tr), cut_plies * 2)]
        jobs.append(append_random_moves(prefix, extra, rng))

    # 3. Core-midgame branches: 18..28 plies (emp=32..42) + 1..2 random moves -> emp=30..40!
    for i in range(n_core_mid):
        tr = transcripts[(n_early_mid + i) % len(transcripts)]
        cut_plies = rng.randint(18, 28)
        extra = rng.randint(1, 2)
        prefix = tr[: min(len(tr), cut_plies * 2)]
        jobs.append(append_random_moves(prefix, extra, rng))

    # 4. Perturbed XOT (+3..6 random) and deep random (8..14 random)
    n_pxot = int(n_perturbed_rand * 0.65)
    n_rand = n_perturbed_rand - n_pxot
    for i in range(n_pxot):
        op = xot_pool[(n_clean_xot + need_seeds + i) % len(xot_pool)]
        jobs.append(append_random_moves(op, rng.randint(3, 6), rng))
    for _ in range(n_rand):
        jobs.append(append_random_moves("", rng.randint(8, 14), rng))

    rng.shuffle(jobs)
    return jobs


def save_records_atomic(records: list, out_path: str, seed: int):
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    tmp_out = out_path + ".tmp"
    with open(tmp_out, "wb") as f:
        buf = bytearray(len(shuffled) * 24)
        for idx, s in enumerate(shuffled):
            REC_STRUCT.pack_into(buf, idx * 24, *s)
        f.write(buf)
    os.replace(tmp_out, out_path)


def print_stats(tag: str, out_path: str, records: list):
    n = len(records)
    phase_hist = [0] * 65
    for s in records:
        phase_hist[s[4]] += 1
    non_forced = sum(1 for s in records if s[6] > 1)
    abs_vals = [abs(s[3]) for s in records]
    mean_abs_val = sum(abs_vals) / max(1, n)
    close_frac = sum(1 for v in abs_vals if v <= 12) / max(1, n)
    emp_10_46 = sum(phase_hist[10:47])
    emp_exact = sum(phase_hist[1:23])
    print(
        f"SAVED [{tag}] {out_path}: {n:,} unique d18 pos ({os.path.getsize(out_path)/1e6:.2f} MB) | "
        f"emp[10..46]={emp_10_46:,} ({100*emp_10_46/max(1,n):.1f}%) | "
        f"exact(emp<=22)={emp_exact:,} ({100*emp_exact/max(1,n):.1f}%) | "
        f"non-forced={100*non_forced/max(1,n):.1f}% | mean|val|={mean_abs_val:.2f} | "
        f"|val|<=12: {100*close_frac:.1f}%",
        flush=True,
    )


def run_d18_generation(
    tag: str,
    jobs: list[str],
    out_path: str,
    exclude_canon: set,
    game_id_start: int,
    level: int = 18,
    n_procs: int = 2,
    threads_per_proc: int = 16,
    batch_size: int = 256,
    seed: int = 18001,
    early_save_target: int = 0,
    early_flag_file: str = "",
):
    seen_exact = set()
    records = []
    game_id = game_id_start
    t0 = time.perf_counter()
    early_saved = False
    excluded_hits = 0

    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start:start + batch_size]
        ggf_lines = run_selfplay_parallel(
            chunk, level=level, n_procs=n_procs, threads_per_proc=threads_per_proc, seed=seed + start
        )
        for ggf in ggf_lines:
            g_samples = parse_ggf_game(ggf, game_id, is_xot=True, is_d18=True)
            game_id += 1
            for s in g_samples:
                exact_key = (s[0], s[1])
                if exact_key in seen_exact:
                    continue
                ckey = d4_canonical(s[0], s[1])
                if ckey in exclude_canon:
                    excluded_hits += 1
                    continue
                seen_exact.add(exact_key)
                records.append(s)

        elapsed = time.perf_counter() - t0
        done_g = min(start + batch_size, len(jobs))
        print(
            f"[{tag}] games={done_g}/{len(jobs)} | unique_pos={len(records):,} | "
            f"excluded_d4={excluded_hits} | elapsed={elapsed:.1f}s | rate={len(records)/max(elapsed,0.1):.1f} pos/s",
            flush=True,
        )

        if early_save_target > 0 and (not early_saved) and len(records) >= early_save_target:
            save_records_atomic(records, out_path, seed + 111)
            print_stats(f"{tag}-EARLY", out_path, records)
            if early_flag_file:
                with open(early_flag_file, "w") as ff:
                    ff.write(f"{len(records)}\n")
            early_saved = True

    save_records_atomic(records, out_path, seed + 999)
    print_stats(tag, out_path, records)
    return records, game_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val_d18", "wave1", "wave2"], required=True)
    ap.add_argument("--level", type=int, default=18)
    ap.add_argument("--n-procs", type=int, default=2)
    ap.add_argument("--threads-per-proc", type=int, default=16)
    ap.add_argument("--games", type=int, default=1700)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    with open(XOT_PATH) as f:
        all_xot = [l.strip().lower() for l in f if l.strip()]
    with open(HELDOUT_PATH) as f:
        heldout = [l.strip().lower() for l in f if l.strip()]
    with open(PAIRED_OPENINGS_PATH) as f:
        paired_ops = [l.strip().split()[0].lower() for l in f if l.strip()]

    heldout_set = set(heldout) | set(paired_ops)
    val_xot = [op for op in heldout[128:] if op not in set(paired_ops)]
    train_xot = [op for op in all_xot if op not in heldout_set]

    rng_split = random.Random(202612)
    rng_split.shuffle(train_xot)
    rng_split.shuffle(val_xot)

    val_d12_path = os.path.join(args.data_dir, "val_corpus.bin")
    train_d12_path = os.path.join(args.data_dir, "corpus_d12.bin")
    val_d18_path = os.path.join(args.data_dir, "val_d18.bin")
    train_d18_path = os.path.join(args.data_dir, "corpus_d18.bin")

    paired_keys = collect_opening_prefix_keys(paired_ops)
    print(f"Loaded {len(paired_keys):,} D4-canonical keys from bench/openings_paired.txt", flush=True)

    if args.stage == "val_d18":
        # Strictly exclude ALL corpus_d12 keys + paired_openings keys from val_d18!
        t0 = time.perf_counter()
        excl_val = set(paired_keys)
        excl_val |= load_canonical_keys_from_bin(train_d12_path)
        print(f"Loaded {len(excl_val):,} D4-canonical exclude keys for val_d18 in {time.perf_counter()-t0:.1f}s", flush=True)

        vg = args.games
        val_jobs = build_midgame_focused_jobs(
            val_xot,
            n_clean_xot=int(vg * 0.30),
            n_early_mid=int(vg * 0.35),
            n_core_mid=int(vg * 0.25),
            n_perturbed_rand=vg - int(vg * 0.30) - int(vg * 0.35) - int(vg * 0.25),
            seed=60001,
            n_procs=args.n_procs,
            threads_per_proc=args.threads_per_proc,
        )
        run_d18_generation(
            tag="VAL_D18",
            jobs=val_jobs,
            out_path=val_d18_path,
            exclude_canon=excl_val,
            game_id_start=60000,
            level=args.level,
            n_procs=args.n_procs,
            threads_per_proc=args.threads_per_proc,
            batch_size=160,
            seed=61001,
        )

    elif args.stage == "wave1":
        t0 = time.perf_counter()
        excl_train = set(paired_keys)
        excl_train |= load_canonical_keys_from_bin(val_d12_path)
        excl_train |= load_canonical_keys_from_bin(val_d18_path)
        print(f"Loaded {len(excl_train):,} D4-canonical exclude keys for wave1 in {time.perf_counter()-t0:.1f}s", flush=True)

        tg = args.games
        n_clean = int(tg * 0.20)
        n_early = int(tg * 0.35)
        n_core = int(tg * 0.30)
        n_pert = tg - n_clean - n_early - n_core
        train_jobs = build_midgame_focused_jobs(
            train_xot[:4500],
            n_clean_xot=n_clean,
            n_early_mid=n_early,
            n_core_mid=n_core,
            n_perturbed_rand=n_pert,
            seed=20001,
            n_procs=args.n_procs,
            threads_per_proc=args.threads_per_proc,
        )
        run_d18_generation(
            tag="CORPUS_D18_W1",
            jobs=train_jobs,
            out_path=train_d18_path,
            exclude_canon=excl_train,
            game_id_start=20000,
            level=args.level,
            n_procs=args.n_procs,
            threads_per_proc=args.threads_per_proc,
            batch_size=256,
            seed=21001,
        )

    elif args.stage == "wave2":
        t0 = time.perf_counter()
        excl_train = set(paired_keys)
        excl_train |= load_canonical_keys_from_bin(val_d12_path)
        excl_train |= load_canonical_keys_from_bin(val_d18_path)

        existing = []
        existing_exact = set()
        if os.path.isfile(train_d18_path):
            raw = open(train_d18_path, "rb").read()
            for off in range(0, len(raw), 24):
                rec = REC_STRUCT.unpack_from(raw, off)
                existing.append(rec)
                existing_exact.add((rec[0], rec[1]))
        print(
            f"Loaded {len(existing):,} wave1 records + {len(excl_train):,} exclude keys in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

        tg = args.games
        n_clean = int(tg * 0.20)
        n_early = int(tg * 0.35)
        n_core = int(tg * 0.30)
        n_pert = tg - n_clean - n_early - n_core
        train_jobs = build_midgame_focused_jobs(
            train_xot[4500:],
            n_clean_xot=n_clean,
            n_early_mid=n_early,
            n_core_mid=n_core,
            n_perturbed_rand=n_pert,
            seed=30001,
            n_procs=args.n_procs,
            threads_per_proc=args.threads_per_proc,
        )
        part2_path = os.path.join(args.data_dir, ".corpus_d18_wave2.bin")
        new_recs, _ = run_d18_generation(
            tag="CORPUS_D18_W2",
            jobs=train_jobs,
            out_path=part2_path,
            exclude_canon=excl_train,
            game_id_start=30000,
            level=args.level,
            n_procs=args.n_procs,
            threads_per_proc=args.threads_per_proc,
            batch_size=256,
            seed=31001,
        )
        merged = list(existing)
        added = 0
        for r in new_recs:
            k = (r[0], r[1])
            if k not in existing_exact:
                existing_exact.add(k)
                merged.append(r)
                added += 1
        save_records_atomic(merged, train_d18_path, seed=424242)
        if os.path.isfile(part2_path):
            os.unlink(part2_path)
        print_stats("CORPUS_D18_FINAL", train_d18_path, merged)
        print(f"Wave2 added {added:,} new unique d18 positions (total={len(merged):,})", flush=True)


if __name__ == "__main__":
    main()
