#!/usr/bin/env python3
"""
幅 16 の転置対称性テスト T(16, m) = T(m, 16) (m = 3, 4, 5, 6) および
圧縮モード（標準設定・強制フラッシュ設定）の厳密一致検証スクリプト。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = ROOT / "target" / "release" / ("frontier_dp.exe" if os.name == "nt" else "frontier_dp")
MOD_P = 2_147_483_647

OUT_RE = re.compile(r"^\d+\s+x\s+\d+\s+\([^)]*\):\s+(\d+)\s+\(elapsed:\s+([0-9.]+)s")
FLUSH_RE = re.compile(r"flushes:\s+(\d+)")
PEAK_STATES_RE = re.compile(r"peak_states:\s+(\d+)")


@dataclass
class RunInfo:
    value: int
    elapsed_s: float
    peak_states: int
    max_flushes: int


def run_frontier(rows: int, cols: int, extra_args: list[str] | None = None) -> RunInfo:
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

    flushes = [int(m.group(1)) for m in FLUSH_RE.finditer(proc.stderr)]
    max_flushes = max(flushes) if flushes else 0

    for line in reversed(proc.stdout.splitlines()):
        s = line.strip()
        m = OUT_RE.match(s)
        if m:
            ps_m = PEAK_STATES_RE.search(s)
            peak_states = int(ps_m.group(1)) if ps_m else 0
            return RunInfo(
                value=int(m.group(1)),
                elapsed_s=wall,
                peak_states=peak_states,
                max_flushes=max_flushes,
            )

    raise RuntimeError(
        f"Failed to parse output for {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def main() -> int:
    if not BIN_PATH.exists():
        print(f"Error: release binary not found: {BIN_PATH}", file=sys.stderr)
        print("Run `cargo build --release --bin frontier_dp` first.", file=sys.stderr)
        return 1

    ms = [3, 4, 5, 6]
    all_ok = True
    t_total_start = time.perf_counter()

    print("=== Width-16 Transpose Symmetry & Compressed Mode Verification ===")
    print(f"Binary: {BIN_PATH.relative_to(ROOT)} | mod = {MOD_P}")
    print("-" * 124)
    print(
        f"{'m':>2} | {'T(16,m) exact':>18} | {'16xm':>7} | {'mx16':>7} | {'Sym':^4} | "
        f"{'exact mod p':>11} | {'comp(std)':>11} ({'time':>6}) | "
        f"{'comp(1MB,pb=2)':>14} ({'time':>6}, {'fl':>3}) | {'All':^4}"
    )
    print("-" * 124)

    for m in ms:
        r_tall = run_frontier(16, m)
        r_wide = run_frontier(m, 16)
        sym_ok = r_tall.value == r_wide.value

        exp_mod = r_tall.value % MOD_P
        r_comp_std = run_frontier(m, 16, ["--compressed", "--mod", str(MOD_P)])
        std_ok = r_comp_std.value == exp_mod

        r_comp_force = run_frontier(
            m,
            16,
            ["--compressed", "--mod", str(MOD_P), "--staging-mb", "1", "--prev-batch", "2"],
        )
        force_ok = r_comp_force.value == exp_mod

        case_ok = sym_ok and std_ok and force_ok
        if not case_ok:
            all_ok = False

        print(
            f"{m:>2} | {r_tall.value:>18} | {r_tall.elapsed_s:>6.2f}s | {r_wide.elapsed_s:>6.2f}s | "
            f"{('OK' if sym_ok else 'NG'):^4} | {exp_mod:>11} | "
            f"{r_comp_std.value:>11} ({r_comp_std.elapsed_s:>5.2f}s) | "
            f"{r_comp_force.value:>14} ({r_comp_force.elapsed_s:>5.2f}s, {r_comp_force.max_flushes:>3}) | "
            f"{('OK' if case_ok else 'NG'):^4}",
            flush=True,
        )
        if not sym_ok:
            print(f"   [MISMATCH] T(16,{m})={r_tall.value} != T({m},16)={r_wide.value}", file=sys.stderr)
        if not std_ok:
            print(f"   [MISMATCH] comp(std)={r_comp_std.value} != {exp_mod}", file=sys.stderr)
        if not force_ok:
            print(f"   [MISMATCH] comp(force)={r_comp_force.value} != {exp_mod}", file=sys.stderr)

    print("-" * 124)
    print(f"Total elapsed: {time.perf_counter() - t_total_start:.2f}s")
    if not all_ok:
        print("FAILED: mismatch detected!", file=sys.stderr)
        return 1
    print("ALL 4 PAIRS (12 CHECKS) PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
