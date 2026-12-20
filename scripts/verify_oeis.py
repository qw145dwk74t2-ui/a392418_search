#!/usr/bin/env python3
"""
OEIS の既知数列 (A392418, A392417, A389183, A392419, A392420) と
frontier_dp（リリースビルド）の出力を自動照合する検証スクリプト。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF_PATH = ROOT / "scripts" / "oeis_reference.json"
BIN_PATH = ROOT / "target" / "release" / ("frontier_dp.exe" if os.name == "nt" else "frontier_dp")
MOD_P = 2_147_483_647

OUT_RE = re.compile(r"^\d+\s+x\s+\d+\s+\([^)]*\):\s+(\d+)\s+\(elapsed:\s+([0-9.]+)s")


@dataclass
class CheckResult:
    group: str
    label: str
    rows: int
    cols: int
    mode: str
    expected: int
    actual: int
    ok: bool
    elapsed_s: float


def run_frontier(rows: int, cols: int, extra_args: list[str] | None = None) -> tuple[int, float]:
    cmd = [str(BIN_PATH), str(rows), str(cols)]
    if extra_args:
        cmd.extend(extra_args)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        m = OUT_RE.match(line.strip())
        if m:
            return int(m.group(1)), wall
    raise RuntimeError(
        f"Failed to parse output for {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def a392417_pairs(count: int) -> list[tuple[int, int, int]]:
    """
    A392417: Array read by antidiagonals: T(m, n) for P_m X P_n.
    Antidiagonal d = 1, 2, ...: (m, n) = (1, d), (2, d-1), ..., (d, 1).
    Returns list of (index_1based, m, n).
    """
    res: list[tuple[int, int, int]] = []
    idx = 1
    d = 1
    while len(res) < count:
        for m in range(1, d + 1):
            n = d + 1 - m
            res.append((idx, m, n))
            idx += 1
            if len(res) >= count:
                break
        d += 1
    return res


def main() -> int:
    if not REF_PATH.exists():
        print(f"Error: reference file not found: {REF_PATH}", file=sys.stderr)
        return 1
    if not BIN_PATH.exists():
        print(f"Error: release binary not found: {BIN_PATH}", file=sys.stderr)
        print("Run `cargo build --release --bin frontier_dp` first.", file=sys.stderr)
        return 1

    with REF_PATH.open("r", encoding="utf-8") as f:
        ref = json.load(f)
    seqs = ref["sequences"]

    results: list[CheckResult] = []
    t_all_start = time.perf_counter()

    def check(group: str, label: str, rows: int, cols: int, expected: int, mode: str = "CRT-1pass", extra_args: list[str] | None = None) -> None:
        actual, elapsed = run_frontier(rows, cols, extra_args)
        ok = actual == expected
        results.append(CheckResult(group, label, rows, cols, mode, expected, actual, ok, elapsed))
        if not ok:
            print(
                f"  [MISMATCH] {group} {label} ({rows}x{cols}, {mode}): expected={expected}, actual={actual}",
                file=sys.stderr,
            )

    # 1. A392418: n x n (n = 1..7)
    s418 = seqs["A392418"]["terms"]
    for n in range(1, 8):
        check("A392418", f"a({n})", n, n, int(s418[str(n)]))

    # 2. A392417: rectangular antidiagonals (all saved 91 terms, m,n <= 13 <= 16)
    s417 = seqs["A392417"]["terms"]
    for idx, m, n in a392417_pairs(len(s417)):
        if n <= 16:
            check("A392417", f"T({m},{n})[#{idx}]", m, n, int(s417[str(idx)]))

    # 3. A389183: 2 x n (tall: n x 2 for n=1..39, wide: 2 x n for n=1..16)
    s183 = seqs["A389183"]["terms"]
    max_183 = len(s183)
    for n in range(1, max_183 + 1):
        check("A389183 (tall n x 2)", f"a({n})", n, 2, int(s183[str(n)]))
    for n in range(1, min(16, max_183) + 1):
        check("A389183 (wide 2 x n)", f"a({n})", 2, n, int(s183[str(n)]))

    # 4. A392419: 3 x n (tall: n x 3 for n=1..50, wide: 3 x n for n=1..16)
    s419 = seqs["A392419"]["terms"]
    max_419 = len(s419)
    for n in range(1, max_419 + 1):
        check("A392419 (tall n x 3)", f"a({n})", n, 3, int(s419[str(n)]))
    for n in range(1, min(16, max_419) + 1):
        check("A392419 (wide 3 x n)", f"a({n})", 3, n, int(s419[str(n)]))

    # 5. A392420: 4 x n (tall: n x 4 for n=1..50, wide: 4 x n for n=1..16)
    s420 = seqs["A392420"]["terms"]
    max_420 = len(s420)
    for n in range(1, max_420 + 1):
        check("A392420 (tall n x 4)", f"a({n})", n, 4, int(s420[str(n)]))
    for n in range(1, min(16, max_420) + 1):
        check("A392420 (wide 4 x n)", f"a({n})", 4, n, int(s420[str(n)]))

    # 6. Representative --compressed --mod 2147483647 checks (including width 16 & 7x7)
    a417_map = {(m, n): int(s417[str(idx)]) for idx, m, n in a392417_pairs(len(s417))}
    comp_cases: list[tuple[str, int, int, int]] = [
        ("A389183 2x16", 2, 16, int(s183["16"])),
        ("A389183 16x2", 16, 2, int(s183["16"])),
        ("A392419 3x16", 3, 16, int(s419["16"])),
        ("A392419 16x3", 16, 3, int(s419["16"])),
        ("A392420 4x16", 4, 16, int(s420["16"])),
        ("A392420 16x4", 16, 4, int(s420["16"])),
        ("A392417 6x7", 6, 7, a417_map[(6, 7)]),
        ("A392417 7x6", 7, 6, a417_map[(7, 6)]),
        ("A392417 6x8", 6, 8, a417_map[(6, 8)]),
        ("A392417 8x6", 8, 6, a417_map[(8, 6)]),
        ("A392418 7x7", 7, 7, int(s418["7"])),
    ]
    comp_args = ["--compressed", "--mod", str(MOD_P)]
    for label, r, c, exp in comp_cases:
        check("Compressed (mod 2147483647)", label, r, c, exp % MOD_P, mode="compressed", extra_args=comp_args)

    total_wall = time.perf_counter() - t_all_start

    # Group summary
    groups_order: list[str] = []
    for r in results:
        if r.group not in groups_order:
            groups_order.append(r.group)

    print("=== OEIS Verification Summary ===")
    print(f"Reference: {REF_PATH.relative_to(ROOT)} (fetched_at={ref['fetched_at']})")
    print(f"Binary   : {BIN_PATH.relative_to(ROOT)}")
    print("-" * 88)
    print(f"{'Group':<28} | {'Matched':>9} | {'Mismatch':>8} | {'TotalTime':>9} | {'MaxCase':>22}")
    print("-" * 88)
    total_ok = 0
    total_ng = 0
    for g in groups_order:
        gr = [r for r in results if r.group == g]
        ok_cnt = sum(1 for r in gr if r.ok)
        ng_cnt = len(gr) - ok_cnt
        total_ok += ok_cnt
        total_ng += ng_cnt
        g_time = sum(r.elapsed_s for r in gr)
        slowest = max(gr, key=lambda x: x.elapsed_s)
        max_desc = f"{slowest.rows}x{slowest.cols} ({slowest.elapsed_s:.3f}s)"
        print(f"{g:<28} | {ok_cnt:>4}/{len(gr):<4} | {ng_cnt:>8} | {g_time:>8.3f}s | {max_desc:>22}")
    print("-" * 88)
    print(
        f"{'TOTAL':<28} | {total_ok:>4}/{len(results):<4} | {total_ng:>8} | {total_wall:>8.3f}s |"
    )

    print("\n=== Representative & Compressed Case Details ===")
    for r in results:
        if r.group == "Compressed (mod 2147483647)" or (r.group == "A392418" and r.rows >= 5):
            status = "OK" if r.ok else "NG"
            print(
                f"  [{status}] {r.group:<28} {r.label:<14} ({r.rows:>2}x{r.cols:<2}) "
                f"= {r.actual:<14} (expected {r.expected:<14}) | {r.elapsed_s:.3f}s"
            )

    if total_ng > 0:
        print(f"\nFAILED: {total_ng} mismatch(es) found!", file=sys.stderr)
        return 1
    print(f"\nALL {total_ok}/{len(results)} CHECKS PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
