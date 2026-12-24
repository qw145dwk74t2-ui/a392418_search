use rayon::prelude::*;
use std::collections::HashMap;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::math::{
    FullState, KEY_MAX_EXT_BYTES, MAX_ACTIVE, MAX_N, MAX_PATTERNS, NUM_SHARDS, SHARD_SHIFT, Tables,
    Ways, packed_ext_bytes20, unpack_state_meta,
};
use crate::state_map::{BATCH_FLUSH, ShardBatch, StateMap, hash_state_bytes};
use crate::transition::{
    KeyScratch, advance_state_common, advance_state_valid, build_canonical_key,
    count_last_row_slice, eval_penultimate_u64,
};

pub(crate) struct DpResult<W: Ways> {
    pub(crate) count: W,
    pub(crate) peak_bytes: usize,
    pub(crate) transient_peak_bytes: usize,
    pub(crate) peak_states: usize,
    pub(crate) stop_row: usize,
    pub(crate) rem_rows: usize,
}

/// `--diag` 用：stop_row 到達後の凍結済み層に対し、
/// 1. フロントコーディング圧縮率（キー単体）
/// 2. 死列座標圧縮の削減見込み（事後重複カウント）
/// を計測して標準出力へ表示する
fn run_diag<W: Ways>(tables: &Tables, stop_row: usize, shards: &[StateMap<W>]) {
    let diag_start = Instant::now();
    let total_states: usize = shards.iter().map(|m| m.len()).sum();
    let cols = tables.all_mask.count_ones() as usize;

    // 1. フロントコーディング圧縮率＋zstd 圧縮計測用の方式 A / 方式 B バッファ生成
    let (fc_raw_bytes, fc_comp_bytes, raw_a_shards, raw_b_shards) = {
        let raw_sum = AtomicUsize::new(0);
        let comp_sum = AtomicUsize::new(0);
        let next_s = AtomicUsize::new(0);
        let a_slots: Vec<Mutex<Vec<u8>>> =
            (0..shards.len()).map(|_| Mutex::new(Vec::new())).collect();
        let b_slots: Vec<Mutex<Vec<u8>>> =
            (0..shards.len()).map(|_| Mutex::new(Vec::new())).collect();

        rayon::broadcast(|_| {
            let mut local_raw = 0usize;
            let mut local_comp = 0usize;
            let mut ext_tmp = [0u8; KEY_MAX_EXT_BYTES];

            loop {
                let s_idx = next_s.fetch_add(1, Ordering::Relaxed);
                if s_idx >= shards.len() {
                    break;
                }
                let shard = &shards[s_idx];
                let n = shard.len();
                if n == 0 {
                    continue;
                }
                let mut keys: Vec<Vec<u8>> = Vec::with_capacity(n);
                let mut byte_cursor = 0usize;
                let mut shard_raw_bytes = 0usize;
                for i in 0..n {
                    let meta = unsafe { shard.cores.get_unchecked(i).meta() };
                    let (allowed, col1, r_len, l_len, head_entry) = unpack_state_meta(meta);
                    let ext_len = packed_ext_bytes20(r_len + l_len);
                    shard
                        .ext_bytes
                        .copy_to(byte_cursor, &mut ext_tmp[..ext_len]);
                    byte_cursor += ext_len;

                    // (allowed, col1, r_len, l_len, head_entry) を上位から 8B ビッグエンディアン化 + ext_bytes
                    let hdr: u64 = ((allowed as u64) << 48)
                        | ((col1 as u64) << 32)
                        | ((r_len as u64) << 26)
                        | ((l_len as u64) << 20)
                        | ((head_entry & 0xF_FFFF) as u64);
                    let mut buf = Vec::with_capacity(8 + ext_len);
                    buf.extend_from_slice(&hdr.to_be_bytes());
                    buf.extend_from_slice(&ext_tmp[..ext_len]);
                    shard_raw_bytes += buf.len();
                    keys.push(buf);
                }
                keys.sort_unstable();

                // 方式 A: ソート済みキー列そのまま連結
                let mut raw_a = Vec::with_capacity(shard_raw_bytes);
                // 方式 B: 5 ブロック分離連結 (allowed 2B, col1 2B, len 2B, head_entry 3B, ext_bytes)
                let mut blk_allowed = Vec::with_capacity(n * 2);
                let mut blk_col1 = Vec::with_capacity(n * 2);
                let mut blk_len = Vec::with_capacity(n * 2);
                let mut blk_head = Vec::with_capacity(n * 3);
                let mut blk_ext = Vec::with_capacity(shard_raw_bytes.saturating_sub(n * 8));

                for i in 0..n {
                    let cur = &keys[i];
                    local_raw += cur.len();
                    let lcp = if i == 0 {
                        0
                    } else {
                        let prev = &keys[i - 1];
                        let lim = prev.len().min(cur.len()).min(255);
                        let mut k = 0usize;
                        while k < lim && prev[k] == cur[k] {
                            k += 1;
                        }
                        k
                    };
                    local_comp += 1 + (cur.len() - lcp);

                    raw_a.extend_from_slice(cur);

                    let hdr = u64::from_be_bytes([
                        cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], cur[6], cur[7],
                    ]);
                    let allowed = (hdr >> 48) as u16;
                    let col1 = ((hdr >> 32) & 0xFFFF) as u16;
                    let r_len = ((hdr >> 26) & 0x3F) as u8;
                    let l_len = ((hdr >> 20) & 0x3F) as u8;
                    let head_entry = (hdr & 0xF_FFFF) as u32;
                    blk_allowed.extend_from_slice(&allowed.to_le_bytes());
                    blk_col1.extend_from_slice(&col1.to_le_bytes());
                    blk_len.push(r_len);
                    blk_len.push(l_len);
                    let hb = head_entry.to_le_bytes();
                    blk_head.extend_from_slice(&hb[..3]);
                    blk_ext.extend_from_slice(&cur[8..]);
                }

                let mut raw_b = Vec::with_capacity(
                    blk_allowed.len()
                        + blk_col1.len()
                        + blk_len.len()
                        + blk_head.len()
                        + blk_ext.len(),
                );
                raw_b.extend_from_slice(&blk_allowed);
                raw_b.extend_from_slice(&blk_col1);
                raw_b.extend_from_slice(&blk_len);
                raw_b.extend_from_slice(&blk_head);
                raw_b.extend_from_slice(&blk_ext);

                *a_slots[s_idx].lock().unwrap() = raw_a;
                *b_slots[s_idx].lock().unwrap() = raw_b;
            }

            raw_sum.fetch_add(local_raw, Ordering::Relaxed);
            comp_sum.fetch_add(local_comp, Ordering::Relaxed);
        });

        let a_vec: Vec<Vec<u8>> = a_slots
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        let b_vec: Vec<Vec<u8>> = b_slots
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        (
            raw_sum.load(Ordering::Relaxed),
            comp_sum.load(Ordering::Relaxed),
            a_vec,
            b_vec,
        )
    };

    // zstd 並列オンメモリ圧縮・展開ベンチマークヘルパー
    let bench_zstd = |raw_shards: &[Vec<u8>], level: i32| -> (usize, f64, f64) {
        let comp_slots: Vec<Mutex<Vec<u8>>> = (0..raw_shards.len())
            .map(|_| Mutex::new(Vec::new()))
            .collect();
        let comp_bytes = AtomicUsize::new(0);

        let t_comp = Instant::now();
        let next_c = AtomicUsize::new(0);
        rayon::broadcast(|_| {
            let mut local_bytes = 0usize;
            loop {
                let s_idx = next_c.fetch_add(1, Ordering::Relaxed);
                if s_idx >= raw_shards.len() {
                    break;
                }
                let raw = &raw_shards[s_idx];
                if raw.is_empty() {
                    continue;
                }
                let comp = zstd::bulk::compress(raw, level).expect("zstd compress failed");
                local_bytes += comp.len();
                *comp_slots[s_idx].lock().unwrap() = comp;
            }
            comp_bytes.fetch_add(local_bytes, Ordering::Relaxed);
        });
        let comp_sec = t_comp.elapsed().as_secs_f64();

        let comp_shards: Vec<Vec<u8>> = comp_slots
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();

        let t_decomp = Instant::now();
        let next_d = AtomicUsize::new(0);
        rayon::broadcast(|_| {
            loop {
                let s_idx = next_d.fetch_add(1, Ordering::Relaxed);
                if s_idx >= comp_shards.len() {
                    break;
                }
                let comp = &comp_shards[s_idx];
                if comp.is_empty() {
                    continue;
                }
                let orig_len = raw_shards[s_idx].len();
                let dec = zstd::bulk::decompress(comp, orig_len).expect("zstd decompress failed");
                debug_assert_eq!(dec.len(), orig_len);
            }
        });
        let decomp_sec = t_decomp.elapsed().as_secs_f64();

        (comp_bytes.load(Ordering::Relaxed), comp_sec, decomp_sec)
    };

    let zstd_a_l1 = bench_zstd(&raw_a_shards, 1);
    let zstd_a_l3 = bench_zstd(&raw_a_shards, 3);
    drop(raw_a_shards);
    let zstd_b_l1 = bench_zstd(&raw_b_shards, 1);
    let zstd_b_l3 = bench_zstd(&raw_b_shards, 3);
    drop(raw_b_shards);

    // 2. 死列座標圧縮の削減見込み＋rem=2 厳密同値検証（256 シャード並列 HashMap）
    #[derive(Clone)]
    struct OrigStateSnap {
        allowed: u16,
        col1: u16,
        r_list: Vec<(u16, u16)>,
        l_list: Vec<(u16, u16)>,
    }

    let (dead_unique_states, merged_count, mismatch_count, mismatch_samples) = {
        let dedup_shards: Vec<Mutex<HashMap<Vec<u8>, (u64, OrigStateSnap)>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(HashMap::new()))
            .collect();
        let merged_sum = AtomicUsize::new(0);
        let mismatch_sum = AtomicUsize::new(0);
        let samples_mu: Mutex<Vec<(OrigStateSnap, u64, OrigStateSnap, u64)>> =
            Mutex::new(Vec::new());
        let next_s = AtomicUsize::new(0);

        rayon::broadcast(|_| {
            let mut st = FullState::empty();
            // (side_cols, mask, outer_src): outer_src=1 は外側死列番兵（r_list は -1 相当, l_list は new_w 相当）
            let mut r_tmp = [(0u16, 0u16, 0u8); MAX_ACTIVE];
            let mut l_tmp = [(0u16, 0u16, 0u8); MAX_ACTIVE];
            let mut rr_tmp = [(0u16, 0u16, 0u8); MAX_ACTIVE];
            let mut rl_tmp = [(0u16, 0u16, 0u8); MAX_ACTIVE];
            let mut local_sets: Vec<Vec<(Vec<u8>, u64, OrigStateSnap)>> =
                (0..NUM_SHARDS).map(|_| Vec::with_capacity(64)).collect();
            let mut local_merged = 0usize;
            let mut local_mismatch = 0usize;

            let sort_diag_list = |arr: &mut [(u16, u16, u8)], len: usize| {
                for i in 1..len {
                    let key = arr[i];
                    let mut j = i;
                    while j > 0 {
                        let prev = arr[j - 1];
                        let prev_k =
                            ((prev.0 as u64) << 24) | (((!prev.1) as u64) << 8) | (prev.2 as u64);
                        let key_k =
                            ((key.0 as u64) << 24) | (((!key.1) as u64) << 8) | (key.2 as u64);
                        if prev_k < key_k {
                            arr[j] = prev;
                            j -= 1;
                        } else {
                            break;
                        }
                    }
                    arr[j] = key;
                }
            };

            let flush_buf = |dst: usize,
                             buf: &mut Vec<(Vec<u8>, u64, OrigStateSnap)>,
                             local_merged: &mut usize,
                             local_mismatch: &mut usize| {
                let mut guard = dedup_shards[dst].lock().unwrap();
                for (k, v, snap) in buf.drain(..) {
                    match guard.get(&k) {
                        Some((v0, snap0)) => {
                            *local_merged += 1;
                            if *v0 != v {
                                *local_mismatch += 1;
                                let mut s_guard = samples_mu.lock().unwrap();
                                if s_guard.len() < 3 {
                                    s_guard.push((snap0.clone(), *v0, snap, v));
                                }
                            }
                        }
                        None => {
                            guard.insert(k, (v, snap));
                        }
                    }
                }
            };

            loop {
                let s_idx = next_s.fetch_add(1, Ordering::Relaxed);
                if s_idx >= shards.len() {
                    break;
                }
                let shard = &shards[s_idx];
                let n = shard.len();
                let mut byte_cursor = 0usize;

                for i in 0..n {
                    let _ = shard.unpack_state_seq(i, &mut byte_cursor, tables.all_mask, &mut st);
                    let allowed = tables.all_mask & !st.forbidden;
                    let v = eval_penultimate_u64(tables, &st);
                    let snap = OrigStateSnap {
                        allowed,
                        col1: st.col1,
                        r_list: st.r_list[..st.r_len as usize].to_vec(),
                        l_list: st.l_list[..st.l_len as usize].to_vec(),
                    };

                    let key_bytes = if allowed == 0 {
                        vec![0u8]
                    } else {
                        let min_a = allowed.trailing_zeros() as usize;
                        let max_a = (15 - allowed.leading_zeros()) as usize;
                        let mut col_map = [-1i8; MAX_N];
                        let mut new_w = 0usize;
                        let mut new_allowed = 0u16;
                        let mut new_col1 = 0u16;
                        let mut in_dead_run = false;
                        let mut dead_c = 0usize;

                        for c in min_a..=max_a {
                            if ((allowed >> c) & 1) != 0 {
                                let nc = new_w;
                                new_w += 1;
                                col_map[c] = nc as i8;
                                new_allowed |= 1u16 << nc;
                                if ((st.col1 >> c) & 1) != 0 {
                                    new_col1 |= 1u16 << nc;
                                }
                                in_dead_run = false;
                            } else {
                                if !in_dead_run {
                                    dead_c = new_w;
                                    new_w += 1;
                                    in_dead_run = true;
                                }
                                col_map[c] = dead_c as i8;
                            }
                        }

                        let new_all_mask = ((1u32 << new_w) - 1) as u16;
                        let rev_shift_w = (16 - new_w) as u32;
                        let rev_w = |x: u16| -> u16 { x.reverse_bits() >> rev_shift_w };

                        let r_len = st.r_len as usize;
                        for j in 0..r_len {
                            let (rc, rm) = st.r_list[j];
                            let old_left = rc.trailing_zeros() as usize;
                            let new_left = if old_left < min_a {
                                0
                            } else {
                                col_map[old_left] as u32
                            };
                            let new_rc = new_all_mask & !(((1u32 << new_left) - 1) as u16);
                            let mut new_rm = 0u16;
                            let mut outer_src = 0u8;
                            let mut m = rm;
                            while m != 0 {
                                let c = m.trailing_zeros() as usize;
                                m &= m - 1;
                                if c < min_a {
                                    // 左端外側死列の永久光源を番兵 (-1) として必ず保持
                                    outer_src = 1;
                                } else if c < cols && col_map[c] >= 0 {
                                    new_rm |= 1u16 << (col_map[c] as u32);
                                }
                            }
                            r_tmp[j] = (new_rc, new_rm, outer_src);
                        }
                        sort_diag_list(&mut r_tmp, r_len);

                        let l_len = st.l_len as usize;
                        for j in 0..l_len {
                            let (lc, lm) = st.l_list[j];
                            let old_right = (15 - lc.leading_zeros()) as usize;
                            let new_right = if old_right > max_a {
                                (new_w - 1) as u32
                            } else {
                                col_map[old_right] as u32
                            };
                            let new_lc = ((1u32 << (new_right + 1)) - 1) as u16;
                            let mut new_lm = 0u16;
                            let mut outer_src = 0u8;
                            let mut m = lm;
                            while m != 0 {
                                let c = m.trailing_zeros() as usize;
                                m &= m - 1;
                                if c > max_a && c < cols {
                                    // 右端外側死列の永久光源を番兵 (new_w) として必ず保持
                                    outer_src = 1;
                                } else if c < cols && col_map[c] >= 0 {
                                    new_lm |= 1u16 << (col_map[c] as u32);
                                }
                            }
                            l_tmp[j] = (new_lc, new_lm, outer_src);
                        }
                        sort_diag_list(&mut l_tmp, l_len);

                        // 左右反転正規化（new_w 幅; r_list の番兵 -1 と l_list の番兵 new_w は互いに入れ替わる）
                        let rev_allowed = rev_w(new_allowed);
                        let rev_col1 = rev_w(new_col1);
                        let fwd_hdr = (new_allowed, new_col1, r_len, l_len);
                        let rev_hdr = (rev_allowed, rev_col1, l_len, r_len);
                        let mut rev_built = false;
                        let use_rev = if fwd_hdr != rev_hdr {
                            rev_hdr < fwd_hdr
                        } else {
                            for j in 0..l_len {
                                rr_tmp[j] = (rev_w(l_tmp[j].0), rev_w(l_tmp[j].1), l_tmp[j].2);
                            }
                            sort_diag_list(&mut rr_tmp, l_len);
                            for j in 0..r_len {
                                rl_tmp[j] = (rev_w(r_tmp[j].0), rev_w(r_tmp[j].1), r_tmp[j].2);
                            }
                            sort_diag_list(&mut rl_tmp, r_len);
                            rev_built = true;

                            let mut cmp = 0i32;
                            for j in 0..r_len {
                                if rr_tmp[j] != r_tmp[j] {
                                    cmp = if rr_tmp[j] < r_tmp[j] { -1 } else { 1 };
                                    break;
                                }
                            }
                            if cmp == 0 {
                                for j in 0..l_len {
                                    if rl_tmp[j] != l_tmp[j] {
                                        cmp = if rl_tmp[j] < l_tmp[j] { -1 } else { 1 };
                                        break;
                                    }
                                }
                            }
                            cmp < 0
                        };

                        let (fa, fc, fr_slice, fl_slice) = if !use_rev {
                            (new_allowed, new_col1, &r_tmp[..r_len], &l_tmp[..l_len])
                        } else {
                            if !rev_built {
                                for j in 0..l_len {
                                    rr_tmp[j] = (rev_w(l_tmp[j].0), rev_w(l_tmp[j].1), l_tmp[j].2);
                                }
                                sort_diag_list(&mut rr_tmp, l_len);
                                for j in 0..r_len {
                                    rl_tmp[j] = (rev_w(r_tmp[j].0), rev_w(r_tmp[j].1), r_tmp[j].2);
                                }
                                sort_diag_list(&mut rl_tmp, r_len);
                            }
                            (rev_allowed, rev_col1, &rr_tmp[..l_len], &rl_tmp[..r_len])
                        };

                        let mut kb = Vec::with_capacity(7 + (fr_slice.len() + fl_slice.len()) * 5);
                        kb.push(new_w as u8);
                        kb.extend_from_slice(&fa.to_le_bytes());
                        kb.extend_from_slice(&fc.to_le_bytes());
                        kb.push(fr_slice.len() as u8);
                        kb.push(fl_slice.len() as u8);
                        for &(s, m, os) in fr_slice {
                            kb.extend_from_slice(&s.to_le_bytes());
                            kb.extend_from_slice(&m.to_le_bytes());
                            kb.push(os);
                        }
                        for &(s, m, os) in fl_slice {
                            kb.extend_from_slice(&s.to_le_bytes());
                            kb.extend_from_slice(&m.to_le_bytes());
                            kb.push(os);
                        }
                        kb
                    };

                    let h = hash_state_bytes(key_bytes.len() as u64, &key_bytes);
                    let dst = (h >> SHARD_SHIFT) as usize;
                    let buf = &mut local_sets[dst];
                    buf.push((key_bytes, v, snap));
                    if buf.len() == 64 {
                        flush_buf(dst, buf, &mut local_merged, &mut local_mismatch);
                    }
                }
            }

            for dst in 0..NUM_SHARDS {
                let buf = &mut local_sets[dst];
                if !buf.is_empty() {
                    flush_buf(dst, buf, &mut local_merged, &mut local_mismatch);
                }
            }

            merged_sum.fetch_add(local_merged, Ordering::Relaxed);
            mismatch_sum.fetch_add(local_mismatch, Ordering::Relaxed);
        });

        let uniq: usize = dedup_shards.iter().map(|m| m.lock().unwrap().len()).sum();
        let samples = samples_mu.into_inner().unwrap();
        (
            uniq,
            merged_sum.load(Ordering::Relaxed),
            mismatch_sum.load(Ordering::Relaxed),
            samples,
        )
    };

    let denom = total_states.max(1) as f64;
    let avg_raw = (fc_raw_bytes as f64) / denom;
    let avg_fc = (fc_comp_bytes as f64) / denom;
    let fc_ratio = if fc_raw_bytes > 0 {
        (fc_comp_bytes as f64) * 100.0 / (fc_raw_bytes as f64)
    } else {
        100.0
    };
    let dead_reduction = if total_states > 0 {
        ((total_states - dead_unique_states) as f64) * 100.0 / (total_states as f64)
    } else {
        0.0
    };

    println!(
        "=== [--diag] stop_row={} (states: {}, diag_time: {:.2}s) ===",
        stop_row,
        total_states,
        diag_start.elapsed().as_secs_f64()
    );
    println!(
        "  1. Front-Coding (key only): raw avg = {:.2} B/state | FC avg = {:.2} B/state (incl. 1B LCP) | ratio = {:.2}% (saved {:.2}%)",
        avg_raw,
        avg_fc,
        fc_ratio,
        100.0 - fc_ratio,
    );
    let print_zstd = |label: &str, (bytes, c_sec, d_sec): (usize, f64, f64)| {
        let avg_b = (bytes as f64) / denom;
        let ratio = if fc_raw_bytes > 0 {
            (bytes as f64) * 100.0 / (fc_raw_bytes as f64)
        } else {
            100.0
        };
        println!(
            "  {} : avg = {:5.2} B/state | ratio = {:5.2}% (saved {:5.2}%) | comp = {:6.3}s | decomp = {:6.3}s",
            label,
            avg_b,
            ratio,
            100.0 - ratio,
            c_sec,
            d_sec,
        );
    };
    print_zstd("1A-1. Zstd-A (sorted raw, L1)", zstd_a_l1);
    print_zstd("1A-3. Zstd-A (sorted raw, L3)", zstd_a_l3);
    print_zstd("1B-1. Zstd-B (5-blocks,  L1)", zstd_b_l1);
    print_zstd("1B-3. Zstd-B (5-blocks,  L3)", zstd_b_l3);
    println!(
        "  2. Dead-Col Compression   : orig = {} | unique = {} | reduction = {:.2}%",
        total_states, dead_unique_states, dead_reduction,
    );
    println!(
        "  3. Dead-Col Equivalence Check: mismatches = {} / {} merged",
        mismatch_count, merged_count,
    );
    for (idx, (s0, v0, s1, v1)) in mismatch_samples.iter().enumerate() {
        println!("     [Mismatch #{}]", idx + 1);
        println!(
            "       S0 (v={}): allowed={:#06x}, col1={:#06x}, r_list={:?}, l_list={:?}",
            v0, s0.allowed, s0.col1, s0.r_list, s0.l_list
        );
        println!(
            "       S1 (v={}): allowed={:#06x}, col1={:#06x}, r_list={:?}, l_list={:?}",
            v1, s1.allowed, s1.col1, s1.r_list, s1.l_list
        );
    }
}

/// 任意の `current_shards` と `start_row` から 1 層 SoA フロンティア DP（stop_row = rows - 2）および rem = 2 回収を実行する
#[allow(clippy::too_many_arguments)]
fn run_dp_from_shards<W: Ways>(
    tables: &Tables,
    rows: usize,
    start_row: usize,
    mut current_shards: Vec<StateMap<W>>,
    mut cur_states: usize,
    split_at_row: Option<usize>,
    split_chunk: usize,
    verbose: bool,
    dp_only: bool,
    diag: bool,
    ctx: W::Ctx,
) -> DpResult<W> {
    let init_bytes: usize = current_shards.iter().map(|m| m.bytes()).sum();
    let mut peak_states = cur_states;
    let mut peak_bytes = init_bytes;
    let mut max_transient_bytes = peak_bytes;
    let num_threads = rayon::current_num_threads();

    let mut row = start_row;
    while row + 2 < rows {
        if split_at_row == Some(row) {
            let split_start = Instant::now();
            let base_bytes: usize = current_shards.iter().map(|m| m.bytes()).sum();
            let total_pats = tables.patterns.len();
            let chunk_size = split_chunk.max(1);
            let total_chunks = (total_pats + chunk_size - 1) / chunk_size;
            let mut total_count = W::zero();
            let mut sum_chunk_states = 0usize;
            let mut min_stop_row = rows;
            let mut max_rem_rows = 0usize;

            if verbose {
                eprintln!(
                    "  [Split row {:>2}] freezing base layer (states: {}, base_mem: {:.2} GB) -> {} chunks ({} patterns, chunk_size={})",
                    row,
                    cur_states,
                    (base_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    total_chunks,
                    total_pats,
                    chunk_size
                );
                let _ = std::io::stderr().flush();
            }

            let est_pat_states =
                ((cur_states * chunk_size) / total_pats / NUM_SHARDS).clamp(64, 1 << 22);

            for (chunk_idx, pat_chunk) in tables.patterns.chunks(chunk_size).enumerate() {
                let chunk_start = Instant::now();
                let pat_start_no = chunk_idx * chunk_size + 1;
                let pat_end_no = pat_start_no + pat_chunk.len() - 1;
                let next_shards: Vec<Mutex<StateMap<W>>> = (0..NUM_SHARDS)
                    .map(|_| Mutex::new(StateMap::new(est_pat_states)))
                    .collect();
                let next_in_shard = AtomicUsize::new(0);

                rayon::broadcast(|_| {
                    let mut st = FullState::empty();
                    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
                    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
                    let mut scratch = KeyScratch::new();

                    let mut local_batches: Vec<ShardBatch<W>> =
                        (0..NUM_SHARDS).map(|_| ShardBatch::new()).collect();

                    loop {
                        let s_idx = next_in_shard.fetch_add(1, Ordering::Relaxed);
                        if s_idx >= NUM_SHARDS {
                            break;
                        }
                        let in_map = &current_shards[s_idx];
                        let n_states = in_map.len();
                        let mut byte_cursor = 0usize;

                        for i in 0..n_states {
                            let ways = in_map.unpack_state_seq(
                                i,
                                &mut byte_cursor,
                                tables.all_mask,
                                &mut st,
                            );
                            for pat in pat_chunk {
                                let Some((nf, r_len, l_len)) =
                                    advance_state_common(&st, pat, &mut tmp_r, &mut tmp_l)
                                else {
                                    continue;
                                };
                                let (meta, hash, ext_len) = build_canonical_key(
                                    tables,
                                    &mut scratch,
                                    nf,
                                    st.col1 | pat.mask,
                                    &tmp_r[..r_len],
                                    &tmp_l[..l_len],
                                    &pat.add_r[..pat.add_r_len],
                                    &pat.add_l[..pat.add_l_len],
                                );
                                let dst = (hash >> SHARD_SHIFT) as usize;
                                let batch = unsafe { local_batches.get_unchecked_mut(dst) };
                                batch.push(meta, hash, &scratch.ext_data[..ext_len], ways);

                                if batch.len() == BATCH_FLUSH {
                                    let mut guard = next_shards[dst].lock().unwrap();
                                    guard.add_batch(&batch.items, &batch.ext_buf, ctx);
                                    batch.clear();
                                }
                            }
                        }
                    }

                    for dst in 0..NUM_SHARDS {
                        let batch = &mut local_batches[dst];
                        if !batch.is_empty() {
                            let mut guard = next_shards[dst].lock().unwrap();
                            guard.add_batch(&batch.items, &batch.ext_buf, ctx);
                            batch.clear();
                        }
                    }
                });

                let mut pat_shards: Vec<StateMap<W>> = next_shards
                    .into_iter()
                    .map(|m| m.into_inner().unwrap())
                    .collect();
                let pre_pat_bytes: usize = pat_shards.iter().map(|m| m.bytes()).sum();
                pat_shards.par_iter_mut().for_each(|m| m.freeze());

                let chunk_states: usize = pat_shards.iter().map(|m| m.len()).sum();
                sum_chunk_states += chunk_states;
                let split_local_buf_bytes =
                    num_threads * NUM_SHARDS * ShardBatch::<W>::approx_bytes();
                max_transient_bytes =
                    max_transient_bytes.max(base_bytes + pre_pat_bytes + split_local_buf_bytes);

                if chunk_states == 0 {
                    continue;
                }

                let res = run_dp_from_shards(
                    tables,
                    rows,
                    row + 1,
                    pat_shards,
                    chunk_states,
                    None,
                    1,
                    false,
                    dp_only,
                    false,
                    ctx,
                );
                total_count.add_assign(res.count, ctx);
                let combined_peak_bytes = base_bytes + res.peak_bytes;
                let combined_trans_bytes = base_bytes + res.transient_peak_bytes;
                if combined_peak_bytes > peak_bytes {
                    peak_bytes = combined_peak_bytes;
                }
                if combined_trans_bytes > max_transient_bytes {
                    max_transient_bytes = combined_trans_bytes;
                }
                if res.peak_states > peak_states {
                    peak_states = res.peak_states;
                }
                min_stop_row = min_stop_row.min(res.stop_row);
                max_rem_rows = max_rem_rows.max(res.rem_rows);

                if verbose {
                    eprintln!(
                        "  [Split row {:>2}] chunk {:>2}/{:>2} (pats {:>2}..={:>2}) | chunk_states: {:>9} | peak_states: {:>9} | peak_mem: {:>5.2} GB | chunk_time: {:>6.2}s | elapsed: {:>7.1}s",
                        row,
                        chunk_idx + 1,
                        total_chunks,
                        pat_start_no,
                        pat_end_no,
                        chunk_states,
                        res.peak_states,
                        (combined_peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                        chunk_start.elapsed().as_secs_f64(),
                        split_start.elapsed().as_secs_f64(),
                    );
                    let _ = std::io::stderr().flush();
                }
            }

            if verbose {
                eprintln!(
                    "  [Split row {:>2} Done] chunks: {} (size={}) | sum_chunk_states: {} | peak_mem: {:.2} GB | split_time: {:.2}s",
                    row,
                    total_chunks,
                    chunk_size,
                    sum_chunk_states,
                    (peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    split_start.elapsed().as_secs_f64(),
                );
                let _ = std::io::stderr().flush();
            }

            return DpResult {
                count: total_count,
                peak_bytes,
                transient_peak_bytes: max_transient_bytes,
                peak_states,
                stop_row: min_stop_row,
                rem_rows: max_rem_rows,
            };
        }

        let step_start = Instant::now();

        let est_states = (cur_states / NUM_SHARDS).clamp(64, 1 << 22);
        let next_shards: Vec<Mutex<StateMap<W>>> = (0..NUM_SHARDS)
            .into_par_iter()
            .map(|_| Mutex::new(StateMap::new(est_states)))
            .collect();

        let local_buf_bytes = num_threads * NUM_SHARDS * ShardBatch::<W>::approx_bytes();
        let prev_total_bytes: usize = current_shards.iter().map(|m| m.bytes()).sum();
        let next_init_bytes: usize = next_shards.iter().map(|m| m.lock().unwrap().bytes()).sum();
        let live_prev_bytes = AtomicUsize::new(prev_total_bytes);
        let live_next_bytes = AtomicUsize::new(next_init_bytes);
        let step_peak_bytes =
            AtomicUsize::new(prev_total_bytes + next_init_bytes + local_buf_bytes);

        let input_slots: Vec<Mutex<Option<StateMap<W>>>> = current_shards
            .into_iter()
            .map(|m| Mutex::new(Some(m)))
            .collect();
        let next_in_shard = AtomicUsize::new(0);

        rayon::broadcast(|_| {
            let mut st = FullState::empty();
            let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
            let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
            let mut valid_pats = [0u8; MAX_PATTERNS];
            let mut scratch = KeyScratch::new();
            let pats = tables.patterns.as_slice();

            let mut local_batches: Vec<ShardBatch<W>> =
                (0..NUM_SHARDS).map(|_| ShardBatch::new()).collect();

            loop {
                let s_idx = next_in_shard.fetch_add(1, Ordering::Relaxed);
                if s_idx >= NUM_SHARDS {
                    break;
                }
                let map_opt = input_slots[s_idx].lock().unwrap().take();
                let Some(in_map) = map_opt else { continue };
                let in_map_bytes = in_map.bytes();
                let n_states = in_map.len();
                let mut byte_cursor = 0usize;

                for i in 0..n_states {
                    let ways =
                        in_map.unpack_state_seq(i, &mut byte_cursor, tables.all_mask, &mut st);

                    let vp_len = tables.collect_valid_patterns(&st, &mut valid_pats);
                    for pi in 0..vp_len {
                        let pat =
                            unsafe { pats.get_unchecked(*valid_pats.get_unchecked(pi) as usize) };
                        let (nf, r_len, l_len) =
                            advance_state_valid(&st, pat, &mut tmp_r, &mut tmp_l);
                        let (meta, hash, ext_len) = build_canonical_key(
                            tables,
                            &mut scratch,
                            nf,
                            st.col1 | pat.mask,
                            &tmp_r[..r_len],
                            &tmp_l[..l_len],
                            &pat.add_r[..pat.add_r_len],
                            &pat.add_l[..pat.add_l_len],
                        );
                        let dst = (hash >> SHARD_SHIFT) as usize;
                        let batch = unsafe { local_batches.get_unchecked_mut(dst) };
                        batch.push(meta, hash, &scratch.ext_data[..ext_len], ways);

                        if batch.len() == BATCH_FLUSH {
                            let mut guard = next_shards[dst].lock().unwrap();
                            let b_before = guard.bytes();
                            guard.add_batch(&batch.items, &batch.ext_buf, ctx);
                            let b_after = guard.bytes();
                            drop(guard);
                            if b_after > b_before {
                                let delta = b_after - b_before;
                                let cur_next =
                                    live_next_bytes.fetch_add(delta, Ordering::Relaxed) + delta;
                                let cur_prev = live_prev_bytes.load(Ordering::Relaxed);
                                step_peak_bytes.fetch_max(
                                    cur_prev + cur_next + local_buf_bytes,
                                    Ordering::Relaxed,
                                );
                            }
                            batch.clear();
                        }
                    }
                }

                drop(in_map);
                live_prev_bytes.fetch_sub(in_map_bytes, Ordering::Relaxed);
            }

            for dst in 0..NUM_SHARDS {
                let batch = &mut local_batches[dst];
                if !batch.is_empty() {
                    let mut guard = next_shards[dst].lock().unwrap();
                    let b_before = guard.bytes();
                    guard.add_batch(&batch.items, &batch.ext_buf, ctx);
                    let b_after = guard.bytes();
                    drop(guard);
                    if b_after > b_before {
                        let delta = b_after - b_before;
                        let cur_next = live_next_bytes.fetch_add(delta, Ordering::Relaxed) + delta;
                        let cur_prev = live_prev_bytes.load(Ordering::Relaxed);
                        step_peak_bytes
                            .fetch_max(cur_prev + cur_next + local_buf_bytes, Ordering::Relaxed);
                    }
                    batch.clear();
                }
            }
        });

        current_shards = next_shards
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        current_shards.par_iter_mut().for_each(|m| m.freeze());

        cur_states = current_shards.iter().map(|m| m.len()).sum();
        let cur_bytes: usize = current_shards.iter().map(|m| m.bytes()).sum();
        let trans_peak = step_peak_bytes.load(Ordering::Relaxed);
        if cur_states > peak_states {
            peak_states = cur_states;
        }
        if cur_bytes > peak_bytes {
            peak_bytes = cur_bytes;
        }
        if trans_peak > max_transient_bytes {
            max_transient_bytes = trans_peak;
        }

        let sec = step_start.elapsed().as_secs_f64();
        let mem_mb = (cur_bytes as f64) / (1024.0 * 1024.0);
        let trans_mb = (trans_peak as f64) / (1024.0 * 1024.0);
        if verbose {
            eprintln!(
                "  [DP row {:>2}/{:>2}] states: {:>10} | mem: {:>7.1} MB (peak: {:>7.1} MB) | step: {:>6.2}s",
                row + 1,
                rows,
                cur_states,
                mem_mb,
                trans_mb,
                sec
            );
            let _ = std::io::stderr().flush();
        }

        row += 1;
    }

    let rem_rows = rows - row;
    if diag {
        run_diag(tables, row, &current_shards);
    }
    if dp_only {
        return DpResult {
            count: W::zero(),
            peak_bytes,
            transient_peak_bytes: max_transient_bytes,
            peak_states,
            stop_row: row,
            rem_rows,
        };
    }

    // 残り 2 行を並列回収（各シャード処理完了直後に即時解放）
    debug_assert_eq!(rem_rows, 2);
    let eval_start = Instant::now();
    let eval_slots: Vec<Mutex<Option<StateMap<W>>>> = current_shards
        .into_iter()
        .map(|m| Mutex::new(Some(m)))
        .collect();
    let next_shard = AtomicUsize::new(0);
    let done_states = AtomicUsize::new(0);
    let total_sum = Mutex::new(W::zero());
    let last_report = Mutex::new(eval_start);

    rayon::broadcast(|_| {
        let mut st = FullState::empty();
        let mut local_sum = W::zero();

        loop {
            let s_idx = next_shard.fetch_add(1, Ordering::Relaxed);
            if s_idx >= NUM_SHARDS {
                break;
            }
            let Some(shard) = eval_slots[s_idx].lock().unwrap().take() else {
                continue;
            };
            let n_states = shard.len();
            let mut byte_cursor = 0usize;

            for i in 0..n_states {
                let ways = shard.unpack_state_seq(i, &mut byte_cursor, tables.all_mask, &mut st);
                let cnt = eval_penultimate_u64(tables, &st);
                local_sum.mul_u64_add_assign(ways, cnt, ctx);
            }
            drop(shard);

            if verbose && n_states > 0 {
                let done = done_states.fetch_add(n_states, Ordering::Relaxed) + n_states;
                if done == cur_states || (s_idx & 7) == 0 {
                    if let Ok(mut last) = last_report.try_lock() {
                        let now = Instant::now();
                        if done == cur_states || now.duration_since(*last).as_secs() >= 5 {
                            *last = now;
                            let elapsed = now.duration_since(eval_start).as_secs_f64();
                            let pct = (done as f64) * 100.0 / (cur_states.max(1) as f64);
                            let eta = if done > 0 && done < cur_states {
                                elapsed * ((cur_states - done) as f64) / (done as f64)
                            } else {
                                0.0
                            };
                            eprintln!(
                                "  [Progress rem=2] {:5.1}% ({:>10} / {} states) | elapsed: {:7.1}s | ETA: {:7.1}s ({:.1}m)",
                                pct,
                                done,
                                cur_states,
                                elapsed,
                                eta,
                                eta / 60.0
                            );
                            let _ = std::io::stderr().flush();
                        }
                    }
                }
            }
        }

        let mut guard = total_sum.lock().unwrap();
        guard.add_assign(local_sum, ctx);
    });

    let count_ways = *total_sum.lock().unwrap();
    if verbose {
        eprintln!(
            "  [Eval rem=2] time: {:.2}s",
            eval_start.elapsed().as_secs_f64()
        );
        let _ = std::io::stderr().flush();
    }

    DpResult {
        count: count_ways,
        peak_bytes,
        transient_peak_bytes: max_transient_bytes,
        peak_states,
        stop_row: row,
        rem_rows,
    }
}

pub(crate) fn solve_frontier_dp<W: Ways>(
    rows: usize,
    cols: usize,
    split_at_row: Option<usize>,
    split_chunk: usize,
    dp_only: bool,
    diag: bool,
    verbose: bool,
    ctx: W::Ctx,
) -> DpResult<W> {
    assert!(rows >= 1, "rows must be >= 1");
    let tables = Tables::new(cols);

    if rows == 1 {
        let cnt = count_last_row_slice(tables.all_mask, &[], &[]);
        return DpResult {
            count: W::from_count_u64(cnt, ctx),
            peak_bytes: 0,
            transient_peak_bytes: 0,
            peak_states: 1,
            stop_row: 0,
            rem_rows: 1,
        };
    }
    if rows == 2 {
        let init = FullState::empty();
        let cnt = eval_penultimate_u64(&tables, &init);
        return DpResult {
            count: W::from_count_u64(cnt, ctx),
            peak_bytes: 0,
            transient_peak_bytes: 0,
            peak_states: 1,
            stop_row: 0,
            rem_rows: 2,
        };
    }

    // 1 行目の正規化済み状態を直接シャードへ投入
    let init = FullState::empty();
    let mut current_shards: Vec<StateMap<W>> = (0..NUM_SHARDS).map(|_| StateMap::new(0)).collect();
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
    let mut scratch = KeyScratch::new();

    for pat in &tables.patterns {
        if let Some((nf, r_len, l_len)) = advance_state_common(&init, pat, &mut tmp_r, &mut tmp_l) {
            let (meta, hash, ext_len) = build_canonical_key(
                &tables,
                &mut scratch,
                nf,
                pat.mask,
                &tmp_r[..r_len],
                &tmp_l[..l_len],
                &pat.add_r[..pat.add_r_len],
                &pat.add_l[..pat.add_l_len],
            );
            let dst = (hash >> SHARD_SHIFT) as usize;
            current_shards[dst].add_state(meta, hash, &scratch.ext_data[..ext_len], W::one(), ctx);
        }
    }
    for m in &mut current_shards {
        m.freeze();
    }
    let cur_states: usize = current_shards.iter().map(|m| m.len()).sum();

    if verbose {
        eprintln!("  [DP row  1/{:>2}] states: {:>10}", rows, cur_states);
        let _ = std::io::stderr().flush();
    }

    run_dp_from_shards(
        &tables,
        rows,
        1,
        current_shards,
        cur_states,
        split_at_row,
        split_chunk,
        verbose,
        dp_only,
        diag,
        ctx,
    )
}

pub(crate) struct FinalDpResult {
    pub(crate) count: u128,
    pub(crate) peak_bytes: usize,
    pub(crate) transient_peak_bytes: usize,
    pub(crate) peak_states: usize,
    pub(crate) stop_row: usize,
    pub(crate) rem_rows: usize,
}

/// 1 パス 3 法同時 CRT（[u32; 3]）で厳密な u128 を復元する
pub(crate) fn solve_frontier_dp_crt(
    rows: usize,
    cols: usize,
    split_at_row: Option<usize>,
    split_chunk: usize,
    dp_only: bool,
    diag: bool,
    verbose: bool,
) -> FinalDpResult {
    let res = solve_frontier_dp::<[u32; 3]>(
        rows,
        cols,
        split_at_row,
        split_chunk,
        dp_only,
        diag,
        verbose,
        (),
    );
    FinalDpResult {
        count: if dp_only {
            0
        } else {
            res.count.finalize_u128()
        },
        peak_bytes: res.peak_bytes,
        transient_peak_bytes: res.transient_peak_bytes,
        peak_states: res.peak_states,
        stop_row: res.stop_row,
        rem_rows: res.rem_rows,
    }
}
