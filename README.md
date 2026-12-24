# a392418_search

Exact Rust solver for **OEIS [A392418](https://oeis.org/A392418)**: the number of mutual-visibility sets in the $n \times n$ grid graph $P_n \square P_n$.

## Overview

A subset $S$ of vertices in a graph $G$ is a *mutual-visibility set* if every pair of vertices $u, v \in S$ has a shortest path in $G$ whose internal vertices are disjoint from $S$. On a grid graph, this allows at most 2 vertices per row and per column, and constrains horizontal/vertical visibility chains between rows.

This repository provides a high-performance, memory-bounded frontier dynamic programming implementation (`frontier_dp`) capable of computing exact values up to $n = 16$, together with automated verification suites and the full 4-prime CRT computation record for $a(16)$.

## Computed Values

Exact values of $a(n) = T(n, n)$ for $n = 1 \dots 16$:

| $n$ | $a(n)$ | Digits |
| ---: | ---: | ---: |
| 1 | `2` | 1 |
| 2 | `15` | 2 |
| 3 | `190` | 3 |
| 4 | `3771` | 4 |
| 5 | `109812` | 6 |
| 6 | `4387638` | 7 |
| 7 | `229485587` | 9 |
| 8 | `15185299528` | 11 |
| 9 | `1237368692173` | 13 |
| 10 | `121500459016089` | 15 |
| 11 | `14126881582632780` | 17 |
| 12 | `1917059582842081895` | 19 |
| 13 | `299980548885091024540` | 21 |
| 14 | `53573368134421575993182` | 23 |
| 15 | `10823057936736452233008541` | 26 |
| 16 | `2454359197923653219199731294` | 28 |

- Values for $n = 1 \dots 7$ match the OEIS reference dataset (`scripts/oeis_reference.json`).
- Values for $n = 1 \dots 11$ are also cross-checked against the independent memoized DFS implementation in `src/main.rs`.
- $a(16)$ is verified via 4-prime CRT in [`results/n16/summary.json`](results/n16/summary.json).

## Algorithm & Implementation Highlights

- **1-layer SoA Frontier DP (`src/bin/frontier_dp/`)**: Processes the grid row by row using compact 64-bit metadata + 20-bit packed visibility-interval entries (`state_map.rs`), stored in chunked arenas with 256-shard parallelism (`rayon`) and `mimalloc`.
- **Canonicalization & BMI2 Dead-Column Compression (`transition.rs`)**: Applies exact fixed-point pruning, collapses contiguous dead columns (preserving outer sentinel sources) using a `u32` carry trick + BMI2 `_pext_u32` (with an automatic software fallback), and reduces states by horizontal reflection symmetry.
- **Direct Evaluation of the Final 2 Rows (`rem = 2`)**: Stops DP at `row = rows - 2` and evaluates the remaining 2 rows directly with bitmask counting (`eval_penultimate_u64`), eliminating the last two massive DP layers.
- **5-Block `zstd` Compression & SSD Spill K-way Merge (`compressed.rs`, `spill.rs`)**: Separates sorted keys into 5 homogeneous blocks for high `zstd` compression ratios. In `--spill-dir` mode, flushed runs are written as indexed `.bin` files (`8 KB` TOC + 256 shards), merged at the end of each row with lock-free parallel reads (`seek_read` / `read_at`), and deleted immediately once consumed.
- **4-Prime 31-bit CRT Verification**: Computes residues modulo four pairwise-distinct 31-bit primes:
  `2147483647`, `2147483629`, `2147483587`, `2147483579`.
  The product of the largest three primes is `9903519940736477367306812281` ($\approx 9.90 \times 10^{27} > a(16)$), and `--triple-mod` computes Passes 2–4 simultaneously in a single DP sweep. All $\binom{4}{3} = 4$ subsets are reconstructed and cross-checked against the held-out prime.

## Build & Verification

### Build

```bash
cargo build --release --bin frontier_dp
```

> **Note on `.cargo/config.toml`:** This repository sets `rustflags = ["-C", "target-cpu=native"]` to leverage host SIMD/bit-manipulation instructions (e.g., AVX2, BMI2). To build a portable binary for a different machine, remove or override `RUSTFLAGS` (for example, `RUSTFLAGS="" cargo build --release --bin frontier_dp`). The BMI2 coordinate-compression path automatically falls back to a pure-Rust implementation when `target_feature = "bmi2"` is not enabled.

### Unit Tests & Differential Fuzzing

```bash
cargo test --release --bin frontier_dp
```

Runs 5 release test suites covering:
- Differential 1-step and 2-step transitions at width 16 (naive vs. fast canonicalized)
- Direct `eval_penultimate_u64` vs. naive 2-row enumeration
- 5-block `zstd` compression round-trip and 2-way merge
- BMI2 `_pext_u32` dead-column compression vs. legacy `col_map` (103,298 states, 0 mismatches)
- Multi-run SSD spill `--triple-mod` K-way merge and temporary file cleanup

### OEIS Regression Verification (296 Terms)

```bash
python scripts/verify_oeis.py
```

Verifies 296/296 terms from `scripts/oeis_reference.json` across `A392418` ($n \times n$), `A392417` ($T(m, n)$), `A389183` ($n \times 2$), `A392419` ($n \times 3$), and `A392420` ($n \times 4$), including compressed-mode checks.

### Width-16 Transpose Symmetry Verification

```bash
python scripts/verify_transpose_16.py
```

Checks $T(16, m) = T(m, 16)$ for $m = 3, 4, 5, 6$ alongside compressed-mode runs under both standard and forced-flush (`--staging-mb 1 --prev-batch 2`) settings (12 checks total).

## Reproducing `n = 16`

```bash
# Pass 1 (in-RAM compressed, mod 2147483647)
python scripts/run_crt_4primes.py --n 16 --pass 1 --staging-mb 1024 --prev-batch 4 --zstd-level 3

# Passes 2–4 simultaneously (Triple-Mod + SSD spill + K-way merge)
python scripts/run_crt_4primes.py --n 16 --pass 234 --spill-dir results/n16/tmp_shards --staging-mb 10240 --prev-batch 16 --zstd-level 1

# Re-verify CRT reconstruction from saved results/n16/summary.json
python scripts/run_crt_4primes.py --n 16 --verify-only
```

### Summary of `results/n16/summary.json`

- **Grid size**: $16 \times 16$ (`stop_row = 14`, `rem = 2`, `peak_states = 697,733,785`)
- **Pass 1** (`mod 2147483647`, in-RAM compressed): remainder `1945825828`, elapsed `39,695.26s`, peak RAM `17.38 GB` ([log](results/n16/pass1_mod2147483647.log))
- **Passes 2–4** (`triple_mod`, SSD spill, `staging=10240MB`, `prev_batch=16`, `zstd=L1`): elapsed `15,293.92s`, peak disk layer `15.31 GB`, peak RAM `17.26 GB` ([log](results/n16/pass234_triple.log))
  - Pass 2 (`mod 2147483629`): `298017450`
  - Pass 3 (`mod 2147483587`): `441570516`
  - Pass 4 (`mod 2147483579`): `136206785`
- **CRT Verification**: All 4/4 $\binom{4}{3}$ combinations agree identically on
  `a(16) = 2454359197923653219199731294` (28 digits).

## Repository Structure

```text
.
├── .cargo/config.toml            # target-cpu=native build configuration
├── Cargo.toml / Cargo.lock       # Rust dependencies (mimalloc, rayon, zstd)
├── LICENSE                       # MIT License
├── src/
│   ├── main.rs                   # Legacy shared-cache parallel DFS solver (n <= 11 cross-check)
│   └── bin/
│       ├── frontier_dp/          # Primary 1-layer SoA Frontier DP binary (8 modules)
│       │   ├── main.rs           # Allocator, module declarations, CLI, n=1..11 check
│       │   ├── math.rs           # Constants, CRT, Ways trait, Tables, bit packing
│       │   ├── state_map.rs      # ChunkedVec, ShardBatch, StateCore, StateMap
│       │   ├── transition.rs     # Canonicalization, BMI2 compression, rem=2 evaluation
│       │   ├── solver.rs         # Standard in-RAM DP engine and --diag mode
│       │   ├── compressed.rs     # 5-block zstd in-RAM compressed DP engine
│       │   ├── spill.rs          # SSD spill and end-of-row K-way merge engine
│       │   └── tests.rs          # Differential fuzzing, BMI2 equivalence, spill tests
│       └── nerode_diag.rs        # Myhill-Nerode equivalence diagnostic tool
├── scripts/
│   ├── run_crt_4primes.py        # 4-prime CRT runner (--pass 1..4 / 234 / --verify-only)
│   ├── verify_oeis.py            # 296-term OEIS regression checker
│   ├── oeis_reference.json       # Cached OEIS reference terms
│   └── verify_transpose_16.py    # Width-16 transpose & compressed-mode checker
└── results/
    └── n16/
        ├── summary.json          # Recorded 4-prime CRT result and 4/4 verification
        ├── pass1_mod2147483647.log
        └── pass234_triple.log
```

## License

This project is licensed under the [MIT License](LICENSE).
