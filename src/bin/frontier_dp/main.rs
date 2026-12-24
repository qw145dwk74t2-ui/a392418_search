use std::env;
use std::path::PathBuf;
use std::time::Instant;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(not(target_endian = "little"))]
compile_error!("frontier_dp requires a little-endian target architecture");

mod compressed;
mod math;
mod solver;
mod spill;
mod state_map;
#[cfg(test)]
mod tests;
mod transition;

use crate::compressed::solve_frontier_dp_compressed;
use crate::math::{MAX_N, Mod3, NUM_SHARDS};
use crate::solver::{solve_frontier_dp, solve_frontier_dp_crt};
use crate::spill::solve_frontier_dp_spilled;

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() >= 2 {
        let rows: usize = args[1]
            .parse()
            .expect("第1引数には正の整数（行数）を指定してください");
        let mut cols = rows;
        let mut i = 2;
        if i < args.len() && !args[i].starts_with("--") {
            cols = args[i]
                .parse()
                .expect("第2引数には 1〜16 の整数（列数）を指定してください");
            i += 1;
        }

        if rows == 0 {
            eprintln!("Error: rows must be >= 1 (got 0)");
            std::process::exit(1);
        }
        if cols == 0 || cols > MAX_N {
            eprintln!(
                "Error: cols (n) must be between 1 and {} (got {})",
                MAX_N, cols
            );
            std::process::exit(1);
        }

        let mut split_at_row: Option<usize> = None;
        let mut split_chunk = 1usize;
        let mut dp_only = false;
        let mut diag = false;
        let mut single_mod: Option<u32> = None;
        let mut triple_mod: Option<[u32; 3]> = None;
        let mut spill_dir: Option<PathBuf> = None;
        let mut compressed = false;
        let mut staging_mb = 2048usize;
        let mut zstd_level = 3i32;
        let mut prev_batch = 8usize;

        while i < args.len() {
            match args[i].as_str() {
                "--split-at" => {
                    i += 1;
                    split_at_row = Some(
                        args[i]
                            .parse()
                            .expect("--split-at には正の整数（行番号）を指定してください"),
                    );
                }
                "--split-chunk" => {
                    i += 1;
                    split_chunk = args[i]
                        .parse()
                        .expect("--split-chunk には正の整数を指定してください");
                    assert!(
                        split_chunk >= 1,
                        "--split-chunk は 1 以上を指定してください"
                    );
                }
                "--dp-only" => {
                    dp_only = true;
                }
                "--diag" => {
                    diag = true;
                }
                "--mod" => {
                    i += 1;
                    let m: u32 = args[i]
                        .parse()
                        .expect("--mod には 31-bit 正整数を指定してください");
                    assert!(
                        (2..=2_147_483_647).contains(&m),
                        "--mod は 2..=2147483647 の範囲で指定してください"
                    );
                    single_mod = Some(m);
                }
                "--triple-mod" => {
                    i += 1;
                    let parts: Vec<&str> = args[i].split(',').collect();
                    assert_eq!(
                        parts.len(),
                        3,
                        "--triple-mod は カンマ区切りの 3 整数 <p1>,<p2>,<p3> で指定してください"
                    );
                    let p0: u32 = parts[0]
                        .trim()
                        .parse()
                        .expect("--triple-mod の p1 が不正な整数です");
                    let p1: u32 = parts[1]
                        .trim()
                        .parse()
                        .expect("--triple-mod の p2 が不正な整数です");
                    let p2: u32 = parts[2]
                        .trim()
                        .parse()
                        .expect("--triple-mod の p3 が不正な整数です");
                    for p in [p0, p1, p2] {
                        assert!(
                            (2..=2_147_483_647).contains(&p),
                            "--triple-mod の各法は 2..=2147483647 の範囲で指定してください"
                        );
                    }
                    assert!(
                        p0 != p1 && p1 != p2 && p0 != p2,
                        "--triple-mod の 3 つの法は互いに異なる値を指定してください"
                    );
                    triple_mod = Some([p0, p1, p2]);
                }
                "--spill-dir" => {
                    i += 1;
                    spill_dir = Some(PathBuf::from(&args[i]));
                }
                "--compressed" => {
                    compressed = true;
                }
                "--staging-mb" => {
                    i += 1;
                    staging_mb = args[i]
                        .parse()
                        .expect("--staging-mb には正の整数（MB）を指定してください");
                    assert!(staging_mb >= 1, "--staging-mb は 1 以上を指定してください");
                }
                "--zstd-level" => {
                    i += 1;
                    zstd_level = args[i]
                        .parse()
                        .expect("--zstd-level には整数を指定してください");
                }
                "--prev-batch" => {
                    i += 1;
                    prev_batch = args[i]
                        .parse()
                        .expect("--prev-batch には正の整数を指定してください");
                    assert!(
                        (1..=NUM_SHARDS).contains(&prev_batch),
                        "--prev-batch は 1..={} の範囲で指定してください",
                        NUM_SHARDS
                    );
                }
                other => {
                    panic!("不明な引数: {}", other);
                }
            }
            i += 1;
        }

        if single_mod.is_some() && triple_mod.is_some() {
            eprintln!("Error: --mod と --triple-mod は同時に指定できません");
            std::process::exit(1);
        }
        if compressed && single_mod.is_none() && triple_mod.is_none() {
            eprintln!(
                "Error: --compressed は --mod <p> または --triple-mod <p1>,<p2>,<p3> と併用してください"
            );
            std::process::exit(1);
        }
        if spill_dir.is_some() && single_mod.is_none() && triple_mod.is_none() {
            eprintln!(
                "Error: --spill-dir は --triple-mod <p1>,<p2>,<p3> または --mod <p> と併用してください"
            );
            std::process::exit(1);
        }

        let start = Instant::now();
        if let Some(mods) = triple_mod {
            let (res, mode_tag) = if let Some(ref sdir) = spill_dir {
                (
                    solve_frontier_dp_spilled::<Mod3>(
                        rows, cols, dp_only, true, mods, staging_mb, zstd_level, prev_batch, sdir,
                    ),
                    "spilled",
                )
            } else {
                (
                    solve_frontier_dp_compressed::<Mod3>(
                        rows, cols, dp_only, true, mods, staging_mb, zstd_level, prev_batch,
                    ),
                    "compressed",
                )
            };
            let elapsed = start.elapsed();
            println!(
                "{} x {} (triple_mod={},{},{}, {}, staging={}MB, prev_batch={}, zstd=L{}): {},{},{} (elapsed: {:.4}s, stop_row: {}, rem: {}, peak_states: {}, comp_mem: {:.2} GB, peak_mem: {:.2} GB)",
                rows,
                cols,
                mods[0],
                mods[1],
                mods[2],
                mode_tag,
                staging_mb,
                prev_batch,
                zstd_level,
                res.count.0[0],
                res.count.0[1],
                res.count.0[2],
                elapsed.as_secs_f64(),
                res.stop_row,
                res.rem_rows,
                res.peak_states,
                (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                (res.transient_peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            );
        } else if let Some(m) = single_mod {
            if let Some(ref sdir) = spill_dir {
                let res = solve_frontier_dp_spilled::<u32>(
                    rows, cols, dp_only, true, m, staging_mb, zstd_level, prev_batch, sdir,
                );
                let elapsed = start.elapsed();
                println!(
                    "{} x {} (mod={}, spilled, staging={}MB, prev_batch={}, zstd=L{}): {} (elapsed: {:.4}s, stop_row: {}, rem: {}, peak_states: {}, comp_mem: {:.2} GB, peak_mem: {:.2} GB)",
                    rows,
                    cols,
                    m,
                    staging_mb,
                    prev_batch,
                    zstd_level,
                    res.count,
                    elapsed.as_secs_f64(),
                    res.stop_row,
                    res.rem_rows,
                    res.peak_states,
                    (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    (res.transient_peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                );
            } else if compressed {
                let res = solve_frontier_dp_compressed::<u32>(
                    rows, cols, dp_only, true, m, staging_mb, zstd_level, prev_batch,
                );
                let elapsed = start.elapsed();
                println!(
                    "{} x {} (mod={}, compressed, staging={}MB, prev_batch={}, zstd=L{}): {} (elapsed: {:.4}s, stop_row: {}, rem: {}, peak_states: {}, comp_mem: {:.2} GB, peak_mem: {:.2} GB)",
                    rows,
                    cols,
                    m,
                    staging_mb,
                    prev_batch,
                    zstd_level,
                    res.count,
                    elapsed.as_secs_f64(),
                    res.stop_row,
                    res.rem_rows,
                    res.peak_states,
                    (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    (res.transient_peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                );
            } else {
                let res = solve_frontier_dp::<u32>(
                    rows,
                    cols,
                    split_at_row,
                    split_chunk,
                    dp_only,
                    diag,
                    true,
                    m,
                );
                let elapsed = start.elapsed();
                println!(
                    "{} x {} (mod={}): {} (elapsed: {:.4}s, stop_row: {}, rem: {}, peak_states: {}, static_mem: {:.2} GB, peak_mem: {:.2} GB)",
                    rows,
                    cols,
                    m,
                    res.count,
                    elapsed.as_secs_f64(),
                    res.stop_row,
                    res.rem_rows,
                    res.peak_states,
                    (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    (res.transient_peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                );
            }
        } else {
            let res =
                solve_frontier_dp_crt(rows, cols, split_at_row, split_chunk, dp_only, diag, true);
            let elapsed = start.elapsed();
            println!(
                "{} x {} (CRT-1pass): {} (elapsed: {:.4}s, stop_row: {}, rem: {}, peak_states: {}, static_mem: {:.2} GB, peak_mem: {:.2} GB)",
                rows,
                cols,
                res.count,
                elapsed.as_secs_f64(),
                res.stop_row,
                res.rem_rows,
                res.peak_states,
                (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                (res.transient_peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            );
        }
        return;
    }

    let known: [(usize, u128); 11] = [
        (1, 2),
        (2, 15),
        (3, 190),
        (4, 3771),
        (5, 109812),
        (6, 4387638),
        (7, 229485587),
        (8, 15185299528),
        (9, 1237368692173),
        (10, 121500459016089),
        (11, 14126881582632780),
    ];

    println!(
        "OEIS A392418 1-Layer SoA Chunked-Arena Frontier DP Verification (threads: {}, CRT-1pass)",
        rayon::current_num_threads(),
    );
    println!("{:-<96}", "");
    println!(
        "{:<4} | {:>18} | {:<4} | {:>9} | {:>11} | {:>11} | {:>11}",
        "n", "Computed", "OK?", "Time", "PeakStates", "StaticMem", "PeakMem"
    );
    println!("{:-<96}", "");

    let mut all_ok = true;
    for &(n, expected) in &known {
        let verbose = n >= 10;
        let start = Instant::now();
        let res = solve_frontier_dp_crt(n, n, None, 1, false, false, verbose);
        let elapsed = start.elapsed();
        let ok = res.count == expected;
        if !ok {
            all_ok = false;
        }
        println!(
            "{:<4} | {:>18} | {:<4} | {:>8.4}s | {:>11} | {:>8.1} MB | {:>8.1} MB",
            n,
            res.count,
            if ok { "OK" } else { "NG" },
            elapsed.as_secs_f64(),
            res.peak_states,
            (res.peak_bytes as f64) / (1024.0 * 1024.0),
            (res.transient_peak_bytes as f64) / (1024.0 * 1024.0),
        );
    }
    println!("{:-<96}", "");

    if !all_ok {
        eprintln!("Verification FAILED!");
        std::process::exit(1);
    }
    println!("All values (n=1..11) matched 100%!");
}
