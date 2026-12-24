#!/usr/bin/env python3
"""
OEIS A392418 大規模本番計算（n = 16 等）向けの 4 素数 CRT 実行・復元・検算管理スクリプト。
- 上位 3 素数は src/bin/frontier_dp.rs の CRT_MODS と完全整合
- 4 番目の 31-bit 素数で余剰検算 + 全 C(4, 3) = 4 通りの復元一致検証を行う
- 1 パスずつの個別実行・途中再開（完了済みパス自動スキップ）・--verify-only に対応
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = ROOT / "target" / "release" / ("frontier_dp.exe" if os.name == "nt" else "frontier_dp")

# 上位 3 素数は src/bin/frontier_dp.rs の CRT_MODS と完全一致、4 番目は直下の最大 31-bit 素数
PRIMES_4: list[int] = [
    2_147_483_647,  # pass 1 (2^31 - 1)
    2_147_483_629,  # pass 2
    2_147_483_587,  # pass 3
    2_147_483_579,  # pass 4 (extra check prime)
]

SUMMARY_LINE_RE = re.compile(
    r"^\d+\s+x\s+\d+\s+\([^)]*\):\s+(\d+)\s+\("
    r"elapsed:\s+([0-9.]+)s,\s+"
    r"stop_row:\s+(\d+),\s+"
    r"rem:\s+(\d+),\s+"
    r"peak_states:\s+(\d+),\s+"
    r"comp_mem:\s+([0-9.]+)\s+GB,\s+"
    r"peak_mem:\s+([0-9.]+)\s+GB\)"
)

TRIPLE_SUMMARY_LINE_RE = re.compile(
    r"^\d+\s+x\s+\d+\s+\([^)]*\):\s+(\d+),(\d+),(\d+)\s+\("
    r"elapsed:\s+([0-9.]+)s,\s+"
    r"stop_row:\s+(\d+),\s+"
    r"rem:\s+(\d+),\s+"
    r"peak_states:\s+(\d+),\s+"
    r"comp_mem:\s+([0-9.]+)\s+GB,\s+"
    r"peak_mem:\s+([0-9.]+)\s+GB\)"
)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def validate_primes() -> None:
    assert len(PRIMES_4) == 4, "Exactly 4 primes are required"
    assert len(set(PRIMES_4)) == 4, "Primes must be pairwise distinct"
    for p in PRIMES_4:
        assert 2 <= p <= 2_147_483_647, f"Prime out of 31-bit range: {p}"
        assert is_prime(p), f"Not a prime: {p}"
    top3_prod = PRIMES_4[0] * PRIMES_4[1] * PRIMES_4[2]
    assert top3_prod > 9_900_000_000_000_000_000_000_000_000, (
        f"Product of top 3 primes ({top3_prod}) must exceed 9.9e27"
    )


def crt_reconstruct(mods: list[int], rems: list[int]) -> int:
    """互いに素な法 mods と余り rems から [0, prod(mods)) の一意な非負整数を復元する。"""
    x = 0
    m_acc = 1
    for m, r in zip(mods, rems):
        r_mod = r % m
        inv = pow(m_acc % m, -1, m)
        k = ((r_mod - x) % m) * inv % m
        x += m_acc * k
        m_acc *= m
    return x


def load_summary(summary_path: Path, n: int) -> dict[str, Any]:
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("n") != n:
            raise RuntimeError(f"summary.json n mismatch: file has {data.get('n')}, expected {n}")
        return data
    return {
        "n": n,
        "primes": PRIMES_4,
        "passes": {},
        "crt_verification": None,
    }


def save_summary(summary_path: Path, data: dict[str, Any]) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = summary_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, summary_path)


def run_single_pass(
    n: int,
    pass_no: int,
    modulus: int,
    staging_mb: int,
    prev_batch: int,
    zstd_level: int,
    spill_dir: str | None,
    out_dir: Path,
    summary_path: Path,
    summary: dict[str, Any],
    force: bool,
) -> None:
    key = str(pass_no)
    existing = summary["passes"].get(key)
    if existing and not force:
        if existing.get("modulus") == modulus and "remainder" in existing:
            print(
                f"[Pass {pass_no}/4] mod={modulus} already completed "
                f"(remainder={existing['remainder']}, elapsed={existing.get('elapsed_s')}s) -> skip "
                f"(use --force to rerun)",
                flush=True,
            )
            return

    if not BIN_PATH.exists():
        raise RuntimeError(
            f"Release binary not found: {BIN_PATH}\n"
            f"Run `cargo build --release --bin frontier_dp` first."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"pass{pass_no}_mod{modulus}.log"

    cmd = [
        str(BIN_PATH),
        str(n),
        str(n),
        "--compressed",
        "--mod",
        str(modulus),
        "--staging-mb",
        str(staging_mb),
        "--prev-batch",
        str(prev_batch),
        "--zstd-level",
        str(zstd_level),
    ]
    if spill_dir:
        cmd.extend(["--spill-dir", spill_dir])
    display_cmd = " ".join([BIN_PATH.relative_to(ROOT).as_posix(), *cmd[1:]])
    print(f"=== [Pass {pass_no}/4] Starting: {display_cmd} ===", flush=True)
    print(f"    Log file: {log_path.relative_to(ROOT)}", flush=True)

    t0 = time.perf_counter()
    parsed: dict[str, Any] | None = None

    with log_path.open("w", encoding="utf-8", buffering=1) as log_f:
        log_f.write(f"# cmd: {display_cmd}\n")
        log_f.write(f"# started_at: {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n")
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_f.write(line)
            log_f.flush()
            m = SUMMARY_LINE_RE.match(line.strip())
            if m:
                parsed = {
                    "remainder": int(m.group(1)),
                    "elapsed_s": float(m.group(2)),
                    "stop_row": int(m.group(3)),
                    "rem_rows": int(m.group(4)),
                    "peak_states": int(m.group(5)),
                    "comp_mem_gb": float(m.group(6)),
                    "peak_mem_gb": float(m.group(7)),
                }
        ret = proc.wait()
        wall_s = time.perf_counter() - t0
        log_f.write(f"# exit_code: {ret}, wall_s: {wall_s:.4f}\n")

    if ret != 0:
        raise RuntimeError(f"Pass {pass_no} (mod={modulus}) failed with exit code {ret}")
    if parsed is None:
        raise RuntimeError(f"Pass {pass_no} (mod={modulus}) finished but summary line was not parsed")

    summary["passes"][key] = {
        "pass": pass_no,
        "modulus": modulus,
        "remainder": parsed["remainder"],
        "elapsed_s": parsed["elapsed_s"],
        "wall_s": round(wall_s, 4),
        "stop_row": parsed["stop_row"],
        "rem_rows": parsed["rem_rows"],
        "peak_states": parsed["peak_states"],
        "comp_mem_gb": parsed["comp_mem_gb"],
        "peak_mem_gb": parsed["peak_mem_gb"],
        "staging_mb": staging_mb,
        "prev_batch": prev_batch,
        "zstd_level": zstd_level,
        "log_file": str(log_path.relative_to(ROOT)),
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    save_summary(summary_path, summary)
    print(
        f"=== [Pass {pass_no}/4] Saved to {summary_path.relative_to(ROOT)}: "
        f"rem={parsed['remainder']}, elapsed={parsed['elapsed_s']:.4f}s, "
        f"peak_mem={parsed['peak_mem_gb']:.2f} GB ===",
        flush=True,
    )


def run_triple_pass_234(
    n: int,
    staging_mb: int,
    prev_batch: int,
    zstd_level: int,
    spill_dir: str | None,
    out_dir: Path,
    summary_path: Path,
    summary: dict[str, Any],
    force: bool,
) -> None:
    moduli_234 = PRIMES_4[1:4]
    if not force:
        all_done = all(
            summary["passes"].get(str(p_no), {}).get("modulus") == mod
            and "remainder" in summary["passes"].get(str(p_no), {})
            for p_no, mod in zip((2, 3, 4), moduli_234)
        )
        if all_done:
            rems_done = [summary["passes"][str(k)]["remainder"] for k in (2, 3, 4)]
            print(
                f"[Pass 2-4 Triple-Mod] mods={moduli_234} already completed "
                f"(remainders={rems_done}) -> skip (use --force to rerun)",
                flush=True,
            )
            return

    if not BIN_PATH.exists():
        raise RuntimeError(
            f"Release binary not found: {BIN_PATH}\n"
            f"Run `cargo build --release --bin frontier_dp` first."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "pass234_triple.log"
    mods_arg = ",".join(str(m) for m in moduli_234)

    cmd = [
        str(BIN_PATH),
        str(n),
        str(n),
        "--triple-mod",
        mods_arg,
        "--staging-mb",
        str(staging_mb),
        "--prev-batch",
        str(prev_batch),
        "--zstd-level",
        str(zstd_level),
    ]
    if spill_dir:
        cmd.extend(["--spill-dir", spill_dir])

    display_cmd = " ".join([BIN_PATH.relative_to(ROOT).as_posix(), *cmd[1:]])
    print(f"=== [Pass 2-4 Triple-Mod] Starting: {display_cmd} ===", flush=True)
    print(f"    Log file: {log_path.relative_to(ROOT)}", flush=True)

    t0 = time.perf_counter()
    parsed: dict[str, Any] | None = None

    with log_path.open("w", encoding="utf-8", buffering=1) as log_f:
        log_f.write(f"# cmd: {display_cmd}\n")
        log_f.write(f"# started_at: {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n")
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_f.write(line)
            log_f.flush()
            m = TRIPLE_SUMMARY_LINE_RE.match(line.strip())
            if m:
                parsed = {
                    "remainders": [int(m.group(1)), int(m.group(2)), int(m.group(3))],
                    "elapsed_s": float(m.group(4)),
                    "stop_row": int(m.group(5)),
                    "rem_rows": int(m.group(6)),
                    "peak_states": int(m.group(7)),
                    "comp_mem_gb": float(m.group(8)),
                    "peak_mem_gb": float(m.group(9)),
                }
        ret = proc.wait()
        wall_s = time.perf_counter() - t0
        log_f.write(f"# exit_code: {ret}, wall_s: {wall_s:.4f}\n")

    if ret != 0:
        raise RuntimeError(f"Pass 234 (triple_mod={mods_arg}) failed with exit code {ret}")
    if parsed is None:
        raise RuntimeError(
            f"Pass 234 (triple_mod={mods_arg}) finished but summary line was not parsed"
        )

    finished_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    log_rel = str(log_path.relative_to(ROOT))
    for idx, pass_no in enumerate((2, 3, 4)):
        summary["passes"][str(pass_no)] = {
            "pass": pass_no,
            "modulus": moduli_234[idx],
            "remainder": parsed["remainders"][idx],
            "mode": "triple_mod_234",
            "spill_dir": spill_dir,
            "elapsed_s": parsed["elapsed_s"],
            "wall_s": round(wall_s, 4),
            "stop_row": parsed["stop_row"],
            "rem_rows": parsed["rem_rows"],
            "peak_states": parsed["peak_states"],
            "comp_mem_gb": parsed["comp_mem_gb"],
            "peak_mem_gb": parsed["peak_mem_gb"],
            "staging_mb": staging_mb,
            "prev_batch": prev_batch,
            "zstd_level": zstd_level,
            "log_file": log_rel,
            "finished_at": finished_iso,
        }
    save_summary(summary_path, summary)
    print(
        f"=== [Pass 2-4 Triple-Mod] Saved to {summary_path.relative_to(ROOT)}: "
        f"rems={parsed['remainders']}, elapsed={parsed['elapsed_s']:.4f}s, "
        f"peak_mem={parsed['peak_mem_gb']:.2f} GB ===",
        flush=True,
    )


def verify_and_reconstruct(summary_path: Path, summary: dict[str, Any]) -> bool:
    passes = summary.get("passes", {})
    missing = [k for k in (1, 2, 3, 4) if str(k) not in passes]
    if missing:
        print(
            f"[CRT] Waiting for remaining pass(es) {missing} before 4-prime reconstruction.",
            flush=True,
        )
        return True

    mods = [int(passes[str(k)]["modulus"]) for k in (1, 2, 3, 4)]
    rems = [int(passes[str(k)]["remainder"]) for k in (1, 2, 3, 4)]
    assert mods == PRIMES_4, f"Saved moduli {mods} differ from PRIMES_4 {PRIMES_4}"

    # 1. Primary reconstruction from passes 1..3 and check against pass 4
    val_123 = crt_reconstruct(mods[:3], rems[:3])
    primary_check_ok = (val_123 % mods[3]) == rems[3]

    # 2. All C(4, 3) = 4 combinations: reconstruct from 3 primes, verify against the remaining 1
    combos_report: list[dict[str, Any]] = []
    values_set: set[int] = set()
    all_checks_ok = primary_check_ok

    for comb in itertools.combinations(range(4), 3):
        rem_idx = (set(range(4)) - set(comb)).pop()
        sub_mods = [mods[i] for i in comb]
        sub_rems = [rems[i] for i in comb]
        val = crt_reconstruct(sub_mods, sub_rems)
        expected_r = rems[rem_idx]
        actual_r = val % mods[rem_idx]
        ok = actual_r == expected_r
        if not ok:
            all_checks_ok = False
        values_set.add(val)
        combos_report.append(
            {
                "used_passes": [i + 1 for i in comb],
                "check_pass": rem_idx + 1,
                "check_modulus": mods[rem_idx],
                "expected_remainder": expected_r,
                "reconstructed_mod_check": actual_r,
                "reconstructed_value": str(val),
                "ok": ok,
            }
        )

    all_identical = len(values_set) == 1
    verified_ok = all_checks_ok and all_identical

    top3_prod = mods[0] * mods[1] * mods[2]
    report = {
        "verified_ok": verified_ok,
        "all_4_combinations_identical": all_identical,
        "reconstructed_value": str(val_123) if verified_ok else None,
        "digits": len(str(val_123)),
        "top3_modulus_product": str(top3_prod),
        "combinations": combos_report,
        "verified_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    summary["crt_verification"] = report
    save_summary(summary_path, summary)

    print("\n=== 4-Prime CRT Reconstruction & Cross-Check ===", flush=True)
    for k in (1, 2, 3, 4):
        p_info = passes[str(k)]
        print(
            f"  Pass {k}: mod={p_info['modulus']} -> rem={p_info['remainder']} "
            f"(elapsed={p_info['elapsed_s']:.4f}s, peak_states={p_info['peak_states']}, "
            f"comp_mem={p_info['comp_mem_gb']:.2f} GB, peak_mem={p_info['peak_mem_gb']:.2f} GB)",
            flush=True,
        )
    print("-" * 88, flush=True)
    for c in combos_report:
        status = "OK" if c["ok"] else "NG"
        print(
            f"  [{status}] Passes {c['used_passes']} -> check Pass {c['check_pass']} (mod {c['check_modulus']}): "
            f"val = {c['reconstructed_value']} "
            f"(val % p = {c['reconstructed_mod_check']} vs {c['expected_remainder']})",
            flush=True,
        )
    print("-" * 88, flush=True)
    if verified_ok:
        print(
            f"VERIFIED EXACT VALUE a({summary['n']}) = {val_123} "
            f"({len(str(val_123))} digits, all 4/4 C(4,3) combinations identical!)",
            flush=True,
        )
    else:
        print("ERROR: 4-Prime CRT cross-check FAILED!", file=sys.stderr, flush=True)
    return verified_ok


def main() -> int:
    validate_primes()

    parser = argparse.ArgumentParser(
        description="4-Prime CRT runner and verifier for frontier_dp (--compressed mode)."
    )
    parser.add_argument("--n", type=int, required=True, help="Grid size n (n x n)")
    parser.add_argument(
        "--pass",
        dest="pass_spec",
        choices=["1", "2", "3", "4", "234", "all"],
        default="all",
        help="Which pass to run: 1, 2, 3, 4, 234 (triple-mod passes 2..4), or all (default: all)",
    )
    parser.add_argument("--staging-mb", type=int, default=2048, help="Staging flush threshold in MB (default: 2048)")
    parser.add_argument("--prev-batch", type=int, default=8, help="Prev shard batch size (default: 8)")
    parser.add_argument("--zstd-level", type=int, default=3, help="zstd compression level (default: 3)")
    parser.add_argument("--spill-dir", type=str, default=None, help="Optional SSD spill directory for temporary shard files")
    parser.add_argument("--verify-only", action="store_true", help="Only run CRT reconstruction & verification from saved summary.json")
    parser.add_argument("--force", action="store_true", help="Rerun even if a pass is already recorded in summary.json")
    args = parser.parse_args()

    if args.n < 1 or args.n > 16:
        print(f"Error: --n must be in 1..=16 (got {args.n})", file=sys.stderr)
        return 1

    out_dir = ROOT / "results" / f"n{args.n}"
    summary_path = out_dir / "summary.json"
    summary = load_summary(summary_path, args.n)

    if not args.verify_only:
        if args.pass_spec == "234":
            run_triple_pass_234(
                n=args.n,
                staging_mb=args.staging_mb,
                prev_batch=args.prev_batch,
                zstd_level=args.zstd_level,
                spill_dir=args.spill_dir,
                out_dir=out_dir,
                summary_path=summary_path,
                summary=summary,
                force=args.force,
            )
        else:
            pass_list = [1, 2, 3, 4] if args.pass_spec == "all" else [int(args.pass_spec)]
            for pass_no in pass_list:
                modulus = PRIMES_4[pass_no - 1]
                run_single_pass(
                    n=args.n,
                    pass_no=pass_no,
                    modulus=modulus,
                    staging_mb=args.staging_mb,
                    prev_batch=args.prev_batch,
                    zstd_level=args.zstd_level,
                    spill_dir=args.spill_dir,
                    out_dir=out_dir,
                    summary_path=summary_path,
                    summary=summary,
                    force=args.force,
                )

    ok = verify_and_reconstruct(summary_path, summary)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
