use std::collections::HashMap;
use std::fs;
use std::time::Instant;

use crate::compressed::{BlockCursor, CompressedShard, flush_staging_to_compressed};
use crate::math::{
    FullState, MAX_ACTIVE, MAX_N, MAX_PATTERNS, Mod3, NUM_SHARDS, RowPattern, SHARD_SHIFT, Tables,
    add_mod, pack_state_meta, unpack_bytes_to_full_state,
};
use crate::solver::solve_frontier_dp_crt;
use crate::spill::solve_frontier_dp_spilled;
use crate::state_map::StateMap;
use crate::transition::{
    KeyScratch, advance_state_common, advance_state_valid, build_canonical_key, dedup_side_list,
    eval_penultimate_u64, pext_u32, pext_u32_sw,
};

/// 再現可能な固定シード XorShift64 疑似乱数生成器
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline(always)]
    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

/// 死列圧縮・左右反転を一切行わない素朴 1 行遷移（幅 16 の生 FullState を返す）
fn naive_step_raw(tables: &Tables, st: &FullState, pat: &RowPattern) -> Option<FullState> {
    let mut out_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut out_l = [(0u16, 0u16); MAX_ACTIVE];
    let (nf, r_len, l_len) = advance_state_common(st, pat, &mut out_r, &mut out_l)?;
    let mut next = FullState::empty();
    next.forbidden = nf & tables.all_mask;
    next.col1 = (st.col1 | pat.mask) & (tables.all_mask & !next.forbidden);

    let mut nr = 0usize;
    for i in 0..r_len {
        next.r_list[nr] = out_r[i];
        nr += 1;
    }
    for i in 0..pat.add_r_len {
        next.r_list[nr] = pat.add_r[i];
        nr += 1;
    }
    let mut nl = 0usize;
    for i in 0..l_len {
        next.l_list[nl] = out_l[i];
        nl += 1;
    }
    for i in 0..pat.add_l_len {
        next.l_list[nl] = pat.add_l[i];
        nl += 1;
    }
    next.r_len = nr as u8;
    next.l_len = nl as u8;
    Some(next)
}

/// 生状態 `raw_st` を正規化・死列圧縮・左右反転した (meta, ext_vec) と展開済み FullState に変換する
fn canonicalize_state(
    tables: &Tables,
    scratch: &mut KeyScratch,
    raw_st: &FullState,
) -> ((u64, Vec<u8>), FullState) {
    let (meta, _hash, ext_len) = build_canonical_key(
        tables,
        scratch,
        raw_st.forbidden,
        raw_st.col1,
        &raw_st.r_list[..raw_st.r_len as usize],
        &raw_st.l_list[..raw_st.l_len as usize],
        &[],
        &[],
    );
    let ext = scratch.ext_data[..ext_len].to_vec();
    let mut norm_st = FullState::empty();
    unpack_bytes_to_full_state(meta, &ext, tables.all_mask, &mut norm_st);
    ((meta, ext), norm_st)
}

/// 幅 16 の実在する途中状態（1〜5 行ランダム遷移）をサンプリングする
fn sample_width16_states(tables: &Tables, count: usize, seed: u64) -> Vec<FullState> {
    let mut rng = Rng64::new(seed);
    let mut samples = Vec::with_capacity(count);
    let mut valid_pats = Vec::with_capacity(tables.patterns.len());

    for idx in 0..count {
        let target_steps = (idx % 5) + 1; // 1..=5 行を均等にサンプリング
        let mut st = FullState::empty();
        for _ in 0..target_steps {
            valid_pats.clear();
            for (pi, pat) in tables.patterns.iter().enumerate() {
                if let Some(next_st) = naive_step_raw(tables, &st, pat) {
                    // MAX_ACTIVE に余裕があるもののみ採用（5 行以内なら通常収まる）
                    if (next_st.r_len as usize) + 2 < MAX_ACTIVE
                        && (next_st.l_len as usize) + 2 < MAX_ACTIVE
                    {
                        valid_pats.push(pi);
                    }
                }
            }
            if valid_pats.is_empty() {
                break;
            }
            let pick = valid_pats[rng.gen_range(valid_pats.len())];
            st = naive_step_raw(tables, &st, &tables.patterns[pick]).unwrap();
        }
        samples.push(st);
    }
    samples
}

/// 差動テスト A: 死列圧縮・左右反転なしの素朴遷移 vs 高速版（1 行遷移 600 状態 + 2 行連続遷移 60 状態）
#[test]
fn fuzz_diff_a_naive_vs_fast_transitions() {
    let t0 = Instant::now();
    let tables = Tables::new(16);
    let samples = sample_width16_states(&tables, 600, 0xA160_0001_2026_0001);

    let mut scratch = KeyScratch::new();
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
    let mut valid_pats = [0u8; MAX_PATTERNS];

    let mut stat_full = 0usize;
    let mut stat_dead1 = 0usize;
    let mut stat_dead_multi = 0usize;
    let mut stat_col0_15 = 0usize;
    let mut stat_asym = 0usize;

    // 1 行遷移の差動検証（600 状態）
    let mut mismatch_1step = 0usize;
    for (si, raw_st) in samples.iter().enumerate() {
        let allowed = tables.all_mask & !raw_st.forbidden;
        let dead = raw_st.forbidden.count_ones();
        if dead == 0 {
            stat_full += 1;
        } else if dead == 1 {
            stat_dead1 += 1;
        } else {
            stat_dead_multi += 1;
        }
        if (allowed & 1) != 0 && (allowed & (1 << 15)) != 0 {
            stat_col0_15 += 1;
        }
        if allowed != allowed.reverse_bits() || raw_st.col1 != raw_st.col1.reverse_bits() {
            stat_asym += 1;
        }

        // 素朴側: raw_st から全パターンを advance_state_common で遷移し、出力を正規化集計
        let mut naive_dist: HashMap<(u64, Vec<u8>), u64> = HashMap::new();
        for pat in &tables.patterns {
            if let Some(next_raw) = naive_step_raw(&tables, raw_st, pat) {
                let (key, _) = canonicalize_state(&tables, &mut scratch, &next_raw);
                *naive_dist.entry(key).or_insert(0) += 1;
            }
        }

        // 高速版側: raw_st を先に正規化・死列圧縮・左右反転し、collect_valid_patterns + advance_state_valid で遷移
        let (_, norm_st) = canonicalize_state(&tables, &mut scratch, raw_st);
        let mut fast_dist: HashMap<(u64, Vec<u8>), u64> = HashMap::new();
        let vp_len = tables.collect_valid_patterns(&norm_st, &mut valid_pats);
        for pi in 0..vp_len {
            let pat = &tables.patterns[valid_pats[pi] as usize];
            let (nf, r_len, l_len) = advance_state_valid(&norm_st, pat, &mut tmp_r, &mut tmp_l);
            let (meta, _h, ext_len) = build_canonical_key(
                &tables,
                &mut scratch,
                nf,
                norm_st.col1 | pat.mask,
                &tmp_r[..r_len],
                &tmp_l[..l_len],
                &pat.add_r[..pat.add_r_len],
                &pat.add_l[..pat.add_l_len],
            );
            let key = (meta, scratch.ext_data[..ext_len].to_vec());
            *fast_dist.entry(key).or_insert(0) += 1;
        }

        if naive_dist != fast_dist {
            mismatch_1step += 1;
            eprintln!(
                "[Test A 1-step MISMATCH] sample #{}: naive_keys={} fast_keys={}",
                si,
                naive_dist.len(),
                fast_dist.len()
            );
        }
    }

    // 2 行連続遷移の差動検証（60 状態）
    let samples_2 = sample_width16_states(&tables, 60, 0xA160_0002_2026_0002);
    let mut mismatch_2step = 0usize;
    for (si, raw_st) in samples_2.iter().enumerate() {
        // 素朴側: 1 行目・2 行目とも圧縮/反転なしで展開し、2 行目の結果のみ最後に正規化集計
        let mut naive_dist2: HashMap<(u64, Vec<u8>), u64> = HashMap::new();
        for pat1 in &tables.patterns {
            let Some(st1_raw) = naive_step_raw(&tables, raw_st, pat1) else {
                continue;
            };
            for pat2 in &tables.patterns {
                if let Some(st2_raw) = naive_step_raw(&tables, &st1_raw, pat2) {
                    let (key2, _) = canonicalize_state(&tables, &mut scratch, &st2_raw);
                    *naive_dist2.entry(key2).or_insert(0) += 1;
                }
            }
        }

        // 高速版側: 毎行、死列圧縮・左右反転正規化・重み集約しながら 2 行遷移
        let (_, norm_st) = canonicalize_state(&tables, &mut scratch, raw_st);
        let mut fast_dist1: HashMap<(u64, Vec<u8>), u64> = HashMap::new();
        let vp1 = tables.collect_valid_patterns(&norm_st, &mut valid_pats);
        for pi in 0..vp1 {
            let pat1 = &tables.patterns[valid_pats[pi] as usize];
            let (nf, r_len, l_len) = advance_state_valid(&norm_st, pat1, &mut tmp_r, &mut tmp_l);
            let (meta, _h, ext_len) = build_canonical_key(
                &tables,
                &mut scratch,
                nf,
                norm_st.col1 | pat1.mask,
                &tmp_r[..r_len],
                &tmp_l[..l_len],
                &pat1.add_r[..pat1.add_r_len],
                &pat1.add_l[..pat1.add_l_len],
            );
            let key = (meta, scratch.ext_data[..ext_len].to_vec());
            *fast_dist1.entry(key).or_insert(0) += 1;
        }

        let mut fast_dist2: HashMap<(u64, Vec<u8>), u64> = HashMap::new();
        let mut st1 = FullState::empty();
        for ((meta1, ext1), w1) in &fast_dist1 {
            unpack_bytes_to_full_state(*meta1, ext1, tables.all_mask, &mut st1);
            let vp2 = tables.collect_valid_patterns(&st1, &mut valid_pats);
            for pi in 0..vp2 {
                let pat2 = &tables.patterns[valid_pats[pi] as usize];
                let (nf, r_len, l_len) = advance_state_valid(&st1, pat2, &mut tmp_r, &mut tmp_l);
                let (meta2, _h, ext_len2) = build_canonical_key(
                    &tables,
                    &mut scratch,
                    nf,
                    st1.col1 | pat2.mask,
                    &tmp_r[..r_len],
                    &tmp_l[..l_len],
                    &pat2.add_r[..pat2.add_r_len],
                    &pat2.add_l[..pat2.add_l_len],
                );
                let key2 = (meta2, scratch.ext_data[..ext_len2].to_vec());
                *fast_dist2.entry(key2).or_insert(0) += *w1;
            }
        }

        if naive_dist2 != fast_dist2 {
            mismatch_2step += 1;
            eprintln!(
                "[Test A 2-step MISMATCH] sample #{}: naive_keys={} fast_keys={}",
                si,
                naive_dist2.len(),
                fast_dist2.len()
            );
        }
    }

    println!(
        "[Fuzz Test A] 1-step: {} states (full={}, dead1={}, dead2+={}, col0&15={}, asym={}), mismatches={} | 2-step: {} states, mismatches={} | elapsed: {:.3}s",
        samples.len(),
        stat_full,
        stat_dead1,
        stat_dead_multi,
        stat_col0_15,
        stat_asym,
        mismatch_1step,
        samples_2.len(),
        mismatch_2step,
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(
        mismatch_1step, 0,
        "1-step differential test found mismatches"
    );
    assert_eq!(
        mismatch_2step, 0,
        "2-step differential test found mismatches"
    );
}

/// 差動テスト B: eval_penultimate_u64 vs 素朴な 2 行遷移展開（1,200 状態）
#[test]
fn fuzz_diff_b_eval_penultimate_vs_naive_2step() {
    let t0 = Instant::now();
    let tables = Tables::new(16);
    let samples = sample_width16_states(&tables, 1200, 0xB160_0003_2026_0003);
    let mut scratch = KeyScratch::new();
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];

    let mut mismatches = 0usize;
    let mut full_cnt = 0usize;
    let mut dead_cnt = 0usize;

    for (si, raw_st) in samples.iter().enumerate() {
        if raw_st.forbidden == 0 {
            full_cnt += 1;
        } else {
            dead_cnt += 1;
        }

        // 素朴な残り 2 行総和（eval_penultimate_u64 / count_last_row_slice 不使用）
        let mut naive_total = 0u64;
        for pat1 in &tables.patterns {
            let Some(st1) = naive_step_raw(&tables, raw_st, pat1) else {
                continue;
            };
            for pat2 in &tables.patterns {
                if advance_state_common(&st1, pat2, &mut tmp_r, &mut tmp_l).is_some() {
                    naive_total += 1;
                }
            }
        }

        // 正規化・死列圧縮後の状態に対する eval_penultimate_u64
        let (_, norm_st) = canonicalize_state(&tables, &mut scratch, raw_st);
        let fast_norm = eval_penultimate_u64(&tables, &norm_st);
        if fast_norm != naive_total {
            mismatches += 1;
            eprintln!(
                "[Test B MISMATCH] sample #{}: eval_penultimate(norm)={} != naive={}",
                si, fast_norm, naive_total
            );
        }
    }

    println!(
        "[Fuzz Test B] states={} (full={}, with_dead={}), mismatches={} | elapsed: {:.3}s",
        samples.len(),
        full_cnt,
        dead_cnt,
        mismatches,
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(
        mismatches, 0,
        "eval_penultimate_u64 differential test found mismatches"
    );
}

/// 差動テスト C: 幅 16 状態群の 5 ブロック分離 + zstd 圧縮・2-way マージ・展開ラウンドトリップ
#[test]
fn fuzz_diff_c_compressed_roundtrip_and_merge() {
    let t0 = Instant::now();
    let tables = Tables::new(16);
    let modulus = 2_147_483_647u32;
    let zstd_level = 3i32;

    // 初期状態から幅 16 の多様な正規化状態（全ビット境界・死列あり/なし混在）を 30,000 件以上収集
    let seeds = sample_width16_states(&tables, 300, 0xC160_0004_2026_0004);
    let mut rng = Rng64::new(0xC160_9999_2026_7777);
    let mut scratch = KeyScratch::new();
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
    let mut valid_pats = [0u8; MAX_PATTERNS];

    let mut expected_map: HashMap<(u64, Vec<u8>), u32> = HashMap::new();
    let mut staging1: Vec<StateMap<u32>> = (0..NUM_SHARDS).map(|_| StateMap::new(0)).collect();
    let mut staging2: Vec<StateMap<u32>> = (0..NUM_SHARDS).map(|_| StateMap::new(0)).collect();
    let mut inserted_events = 0usize;

    for (idx, raw_st) in seeds.iter().enumerate() {
        let (_, norm_st) = canonicalize_state(&tables, &mut scratch, raw_st);
        let vp = tables.collect_valid_patterns(&norm_st, &mut valid_pats);
        for pi in 0..vp {
            let pat = &tables.patterns[valid_pats[pi] as usize];
            let (nf, r_len, l_len) = advance_state_valid(&norm_st, pat, &mut tmp_r, &mut tmp_l);
            let (meta, hash, ext_len) = build_canonical_key(
                &tables,
                &mut scratch,
                nf,
                norm_st.col1 | pat.mask,
                &tmp_r[..r_len],
                &tmp_l[..l_len],
                &pat.add_r[..pat.add_r_len],
                &pat.add_l[..pat.add_l_len],
            );
            let ext = scratch.ext_data[..ext_len].to_vec();
            let w = ((rng.next_u64() % (modulus as u64 - 1)) as u32) + 1;
            let dst = (hash >> SHARD_SHIFT) as usize;

            // 前半は staging1、後半は staging2 へ投入して 2-way 線形マージも検証
            if idx < seeds.len() / 2 {
                staging1[dst].add_state(meta, hash, &ext, w, modulus);
            } else {
                staging2[dst].add_state(meta, hash, &ext, w, modulus);
            }
            let entry = expected_map.entry((meta, ext)).or_insert(0);
            *entry = add_mod(*entry, w, modulus);
            inserted_events += 1;
        }
    }

    // 2 回のフラッシュ（初回圧縮 + 2-way 線形マージ再圧縮）を実行
    let mut comp_shards: Vec<Option<CompressedShard>> = (0..NUM_SHARDS).map(|_| None).collect();
    flush_staging_to_compressed(staging1, &mut comp_shards, modulus, zstd_level);
    flush_staging_to_compressed(staging2, &mut comp_shards, modulus, zstd_level);

    // 全シャードを展開し、昇順性・キー・重みの完全一致を検証
    let mut decoded_map: HashMap<(u64, Vec<u8>), u32> = HashMap::with_capacity(expected_map.len());
    let mut order_errors = 0usize;
    let mut dup_errors = 0usize;
    let mut total_decoded = 0usize;

    for shard in comp_shards.into_iter().flatten() {
        let raw = if shard.raw_len > 0 {
            zstd::bulk::decompress(&shard.key_zstd, shard.raw_len).expect("zstd decompress failed")
        } else {
            Vec::new()
        };
        let mut cur = BlockCursor::new(&raw, shard.count);
        let mut prev_key: Option<(u64, Vec<u8>)> = None;

        while !cur.is_done() {
            let (sort_hdr, allowed, col1, r_len, l_len, head_entry, ext) = cur.peek();
            let w = shard.ways[cur.idx];
            let meta = pack_state_meta(allowed, col1, r_len, l_len, head_entry);
            let ext_vec = ext.to_vec();
            cur.advance(ext.len());

            if let Some((ph, ref pe)) = prev_key {
                if ph
                    .cmp(&sort_hdr)
                    .then_with(|| pe.as_slice().cmp(ext_vec.as_slice()))
                    != std::cmp::Ordering::Less
                {
                    order_errors += 1;
                }
            }
            prev_key = Some((sort_hdr, ext_vec.clone()));

            if decoded_map.insert((meta, ext_vec), w).is_some() {
                dup_errors += 1;
            }
            total_decoded += 1;
        }
    }

    let mut mismatch_entries = 0usize;
    for (k, &ew) in &expected_map {
        if decoded_map.get(k).copied() != Some(ew) {
            mismatch_entries += 1;
        }
    }
    for k in decoded_map.keys() {
        if !expected_map.contains_key(k) {
            mismatch_entries += 1;
        }
    }

    println!(
        "[Fuzz Test C] events={}, unique_states={}, decoded={}, order_err={}, dup_err={}, mismatch={} | elapsed: {:.3}s",
        inserted_events,
        expected_map.len(),
        total_decoded,
        order_errors,
        dup_errors,
        mismatch_entries,
        t0.elapsed().as_secs_f64()
    );
    assert!(
        expected_map.len() >= 10_000,
        "expected >= 10,000 unique width-16 states"
    );
    assert_eq!(order_errors, 0, "CompressedShard key order violation");
    assert_eq!(dup_errors, 0, "CompressedShard duplicate key found");
    assert_eq!(
        mismatch_entries, 0,
        "CompressedShard roundtrip/merge mismatch"
    );
}

/// 旧 `col_map` ループ方式による死列座標圧縮（BMI2 `_pext_u32` + 加算キャリートリックとの厳密比較用リファレンス）
#[allow(clippy::too_many_arguments)]
fn legacy_col_map_dead_compress(
    cols: usize,
    allowed: u16,
    col1: u16,
    r_buf: &mut [(u16, u16); MAX_ACTIVE],
    mut r_len: usize,
    l_buf: &mut [(u16, u16); MAX_ACTIVE],
    mut l_len: usize,
) -> (u16, u16, usize, usize, usize) {
    if allowed == 0 {
        return (0, 0, 0, 0, 0);
    }
    let min_a = allowed.trailing_zeros() as usize;
    let max_a = (15 - allowed.leading_zeros()) as usize;

    let mut has_left_src = false;
    if min_a > 0 {
        let left_dead_mask = ((1u32 << min_a) - 1) as u16;
        for i in 0..r_len {
            if (r_buf[i].1 & left_dead_mask) != 0 {
                has_left_src = true;
                break;
            }
        }
    }
    let mut has_right_src = false;
    if max_a + 1 < cols {
        let all_mask = ((1u32 << cols) - 1) as u16;
        let right_dead_mask = all_mask & !(((1u32 << (max_a + 1)) - 1) as u16);
        for i in 0..l_len {
            if (l_buf[i].1 & right_dead_mask) != 0 {
                has_right_src = true;
                break;
            }
        }
    }

    let mut col_map = [-1i8; MAX_N];
    let mut new_w = 0usize;
    let mut new_allowed = 0u16;
    let mut new_col1 = 0u16;

    if has_left_src {
        for c in 0..min_a {
            col_map[c] = 0;
        }
        new_w = 1;
    }
    let min_a_new = new_w;

    let mut in_dead_run = false;
    let mut dead_c = 0usize;
    for c in min_a..=max_a {
        if ((allowed >> c) & 1) != 0 {
            let nc = new_w;
            new_w += 1;
            col_map[c] = nc as i8;
            new_allowed |= 1u16 << nc;
            if ((col1 >> c) & 1) != 0 {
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
    let max_a_new = new_w - 1;

    if has_right_src {
        let rc = new_w as i8;
        new_w += 1;
        for c in (max_a + 1)..cols {
            col_map[c] = rc;
        }
    }

    if new_w == cols {
        return (allowed, col1, r_len, l_len, cols);
    }

    let new_all_mask = ((1u32 << new_w) - 1) as u16;
    let new_forbidden = new_all_mask & !new_allowed;
    let mut r_filters = [0u16; MAX_ACTIVE];
    let mut l_filters = [0u16; MAX_ACTIVE];

    for i in 0..r_len {
        let (rc, rm) = r_buf[i];
        let old_left = rc.trailing_zeros() as usize;
        let new_left = if old_left < min_a {
            min_a_new as u32
        } else {
            col_map[old_left] as u32
        };
        let new_rc = new_all_mask & !(((1u32 << new_left) - 1) as u16);
        let mut new_rm = 0u16;
        let mut m = rm;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            if c < cols && col_map[c] >= 0 {
                new_rm |= 1u16 << (col_map[c] as u32);
            }
        }
        r_buf[i] = (new_rc, new_rm);

        let sources = new_rm & new_forbidden & (((1u32 << new_left) - 1) as u16);
        let lo_mask = if sources != 0 {
            let f_max = 15 - sources.leading_zeros();
            !(((1u32 << f_max) - 1) as u16)
        } else {
            u16::MAX
        };
        let undone = (new_rc & new_allowed) & !(new_rm & new_col1);
        let hi_mask = if undone != 0 {
            let c_star = 15 - undone.leading_zeros();
            ((1u32 << (c_star + 1)) - 1) as u16
        } else {
            0
        };
        r_filters[i] = lo_mask & hi_mask;
    }
    r_len = dedup_side_list(r_buf, &mut r_filters, r_len);

    for i in 0..l_len {
        let (lc, lm) = l_buf[i];
        let old_right = (15 - lc.leading_zeros()) as usize;
        let new_right = if old_right > max_a {
            max_a_new as u32
        } else {
            col_map[old_right] as u32
        };
        let new_lc = ((1u32 << (new_right + 1)) - 1) as u16;
        let mut new_lm = 0u16;
        let mut m = lm;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            if c < cols && col_map[c] >= 0 {
                new_lm |= 1u16 << (col_map[c] as u32);
            }
        }
        l_buf[i] = (new_lc, new_lm);

        let above_right = new_all_mask & !new_lc;
        let sources = new_lm & new_forbidden & above_right;
        let hi_mask = if sources != 0 {
            let f_min = sources.trailing_zeros();
            ((1u32 << (f_min + 1)) - 1) as u16
        } else {
            u16::MAX
        };
        let undone = (new_lc & new_allowed) & !(new_lm & new_col1);
        let lo_mask = if undone != 0 {
            let c_star = undone.trailing_zeros();
            !(((1u32 << c_star) - 1) as u16)
        } else {
            0
        };
        l_filters[i] = lo_mask & hi_mask;
    }
    l_len = dedup_side_list(l_buf, &mut l_filters, l_len);

    (new_allowed, new_col1, r_len, l_len, new_w)
}

/// 新 BMI2 (`_pext_u32` + u32 加算キャリートリック) 死列座標圧縮の単体関数（収束直後の状態を入力とする）
#[allow(clippy::too_many_arguments)]
fn bmi2_dead_compress_only(
    cols: usize,
    all_mask: u16,
    allowed: u16,
    col1: u16,
    r_buf: &mut [(u16, u16); MAX_ACTIVE],
    mut r_len: usize,
    l_buf: &mut [(u16, u16); MAX_ACTIVE],
    mut l_len: usize,
) -> (u16, u16, usize, usize, usize) {
    if allowed == 0 {
        return (0, 0, 0, 0, 0);
    }
    let forbidden = all_mask & !allowed;
    let a32 = allowed as u32;
    let d32 = forbidden as u32;
    let min_a = a32.trailing_zeros();
    let max_a = 31 - a32.leading_zeros();

    if min_a == 0 && (max_a as usize) + 1 == cols && (d32 & (d32 >> 1)) == 0 {
        return (allowed, col1, r_len, l_len, cols);
    }

    let below_min: u32 = (1u32 << min_a) - 1;
    let above_max: u32 = (all_mask as u32) & !((1u32 << (max_a + 1)) - 1);
    let in_span: u32 = ((1u32 << (max_a + 1)) - 1) & !below_min;

    let mut r_or = 0u32;
    if below_min != 0 {
        for i in 0..r_len {
            r_or |= r_buf[i].1 as u32;
        }
    }
    let mut l_or = 0u32;
    if above_max != 0 {
        for i in 0..l_len {
            l_or |= l_buf[i].1 as u32;
        }
    }

    let dead_ends: u32 = d32 & !(d32 >> 1);
    let inner_rep: u32 = dead_ends & in_span;
    let left_rep: u32 = if (r_or & below_min) != 0 {
        1u32 << (min_a - 1)
    } else {
        0
    };
    let right_rep: u32 = if (l_or & above_max) != 0 {
        1u32 << (cols - 1)
    } else {
        0
    };

    let keep_mask: u32 = a32 | inner_rep | left_rep | right_rep;
    let new_w = keep_mask.count_ones() as usize;
    if new_w == cols {
        return (allowed, col1, r_len, l_len, cols);
    }

    let new_allowed = pext_u32(a32, keep_mask) as u16;
    let new_col1 = pext_u32(col1 as u32, keep_mask) as u16;
    let new_all_mask = ((1u32 << new_w) - 1) as u16;
    let new_forbidden = new_all_mask & !new_allowed;
    let mut r_filters = [0u16; MAX_ACTIVE];
    let mut l_filters = [0u16; MAX_ACTIVE];

    for i in 0..r_len {
        let (rc, rm) = r_buf[i];
        let old_left = rc.trailing_zeros();
        let new_left = (keep_mask & ((1u32 << old_left) - 1)).count_ones();
        let new_rc = new_all_mask & !(((1u32 << new_left) - 1) as u16);
        let m32 = rm as u32;
        let dead_or = (((m32 & d32) + d32) & !d32) >> 1;
        let new_rm = pext_u32((m32 & a32) | dead_or, keep_mask) as u16;
        r_buf[i] = (new_rc, new_rm);

        let sources = new_rm & new_forbidden & (((1u32 << new_left) - 1) as u16);
        let lo_mask = if sources != 0 {
            let f_max = 15 - sources.leading_zeros();
            !(((1u32 << f_max) - 1) as u16)
        } else {
            u16::MAX
        };
        let undone = (new_rc & new_allowed) & !(new_rm & new_col1);
        let hi_mask = if undone != 0 {
            let c_star = 15 - undone.leading_zeros();
            ((1u32 << (c_star + 1)) - 1) as u16
        } else {
            0
        };
        r_filters[i] = lo_mask & hi_mask;
    }
    r_len = dedup_side_list(r_buf, &mut r_filters, r_len);

    for i in 0..l_len {
        let (lc, lm) = l_buf[i];
        let old_right = 15 - lc.leading_zeros();
        let new_right = (keep_mask & ((1u32 << old_right) - 1)).count_ones();
        let new_lc = ((1u32 << (new_right + 1)) - 1) as u16;
        let m32 = lm as u32;
        let dead_or = (((m32 & d32) + d32) & !d32) >> 1;
        let new_lm = pext_u32((m32 & a32) | dead_or, keep_mask) as u16;
        l_buf[i] = (new_lc, new_lm);

        let above_right = new_all_mask & !new_lc;
        let sources = new_lm & new_forbidden & above_right;
        let hi_mask = if sources != 0 {
            let f_min = sources.trailing_zeros();
            ((1u32 << (f_min + 1)) - 1) as u16
        } else {
            u16::MAX
        };
        let undone = (new_lc & new_allowed) & !(new_lm & new_col1);
        let lo_mask = if undone != 0 {
            let c_star = undone.trailing_zeros();
            !(((1u32 << c_star) - 1) as u16)
        } else {
            0
        };
        l_filters[i] = lo_mask & hi_mask;
    }
    l_len = dedup_side_list(l_buf, &mut l_filters, l_len);

    (new_allowed, new_col1, r_len, l_len, new_w)
}

/// テスト D: 旧 `col_map` 実装 vs 新 BMI2 (`_pext_u32` + 加算キャリー) 実装の幅 16 ランダム 60,000+ 状態の全ビット完全一致テスト
#[test]
fn test_bmi2_vs_legacy_col_map_equivalence() {
    let t0 = Instant::now();
    let mut rng = Rng64::new(0xD160_B312_2026_F00D);

    // 1. ハードウェア pext_u32 とソフトウェア pext_u32_sw の一致検証（20,000 ケース）
    for _ in 0..20_000 {
        let v = rng.next_u64() as u32;
        let m = rng.next_u64() as u32;
        assert_eq!(pext_u32(v, m), pext_u32_sw(v, m));
    }

    // 2. 幅 16 の実 DP 遷移状態（400 シード × 全有効パターン展開 ≒ 30,000+ 状態）での全ビット一致検証
    let tables16 = Tables::new(16);
    let seeds = sample_width16_states(&tables16, 400, 0xD160_0005_2026_0005);
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
    let mut tested_states = 0usize;
    let mut compressed_cases = 0usize;

    let verify_post_conv = |cols: usize,
                            all_mask: u16,
                            allowed: u16,
                            col1: u16,
                            r_in: &[(u16, u16)],
                            l_in: &[(u16, u16)],
                            compressed_cases: &mut usize| {
        let mut r_leg = [(0u16, 0u16); MAX_ACTIVE];
        let mut l_leg = [(0u16, 0u16); MAX_ACTIVE];
        let mut r_bmi = [(0u16, 0u16); MAX_ACTIVE];
        let mut l_bmi = [(0u16, 0u16); MAX_ACTIVE];
        r_leg[..r_in.len()].copy_from_slice(r_in);
        l_leg[..l_in.len()].copy_from_slice(l_in);
        r_bmi[..r_in.len()].copy_from_slice(r_in);
        l_bmi[..l_in.len()].copy_from_slice(l_in);

        let out_leg = legacy_col_map_dead_compress(
            cols,
            allowed,
            col1,
            &mut r_leg,
            r_in.len(),
            &mut l_leg,
            l_in.len(),
        );
        let out_bmi = bmi2_dead_compress_only(
            cols,
            all_mask,
            allowed,
            col1,
            &mut r_bmi,
            r_in.len(),
            &mut l_bmi,
            l_in.len(),
        );
        if out_bmi.4 < cols {
            *compressed_cases += 1;
        }
        assert_eq!(
            out_leg, out_bmi,
            "header mismatch: cols={}, allowed={:#06x}, col1={:#06x}",
            cols, allowed, col1
        );
        assert_eq!(
            &r_leg[..out_leg.2],
            &r_bmi[..out_bmi.2],
            "r_buf mismatch: cols={}, allowed={:#06x}",
            cols,
            allowed
        );
        assert_eq!(
            &l_leg[..out_leg.3],
            &l_bmi[..out_bmi.3],
            "l_buf mismatch: cols={}, allowed={:#06x}",
            cols,
            allowed
        );
    };

    // normalize_state_raw の収束ループ完了時点と等価な正規化入力を作るため、
    // 実遷移状態に死列摂動（端の死列・連続死列・col 15 境界死列）を加えた上で両者を比較
    for raw_st in &seeds {
        for pat in &tables16.patterns {
            let Some((nf, r_len, l_len)) =
                advance_state_common(raw_st, pat, &mut tmp_r, &mut tmp_l)
            else {
                continue;
            };
            // (a) そのままの nf
            // (b) ランダム追加 forbidden マスク（両端や複数連続死列を強制発生）
            let extra_dead = (rng.next_u64() as u16) & (rng.next_u64() as u16);
            for forb in [nf, nf | extra_dead] {
                let allowed = tables16.all_mask & !forb;
                let col1 = (raw_st.col1 | pat.mask) & allowed;
                let mut r_vec = Vec::with_capacity(r_len + pat.add_r_len);
                for &(rc, rm) in tmp_r[..r_len]
                    .iter()
                    .chain(pat.add_r[..pat.add_r_len].iter())
                {
                    let eff = rc & allowed;
                    if eff != 0 {
                        let new_left = eff.trailing_zeros();
                        let norm_rc = tables16.all_mask & !(((1u32 << new_left) - 1) as u16);
                        r_vec.push((norm_rc, rm & tables16.all_mask));
                    }
                }
                let mut l_vec = Vec::with_capacity(l_len + pat.add_l_len);
                for &(lc, lm) in tmp_l[..l_len]
                    .iter()
                    .chain(pat.add_l[..pat.add_l_len].iter())
                {
                    let eff = lc & allowed;
                    if eff != 0 {
                        let new_right = 15 - eff.leading_zeros();
                        let norm_lc = ((1u32 << (new_right + 1)) - 1) as u16;
                        l_vec.push((norm_lc, lm & tables16.all_mask));
                    }
                }
                verify_post_conv(
                    16,
                    tables16.all_mask,
                    allowed,
                    col1,
                    &r_vec,
                    &l_vec,
                    &mut compressed_cases,
                );
                tested_states += 1;
            }
        }
    }

    // 3. 完全ランダム合成状態 30,000 件（幅 8..=16、bit 0 / bit 15 の連続死列・永久光源あり/なし全網羅）
    let special_forbs: [u16; 8] = [
        0x0000, 0xFFFF, 0x8001, 0xC003, 0xE007, 0x7FFE, 0x5555, 0x3C3C,
    ];
    for case_i in 0..30_000usize {
        let cols = if case_i < 24_000 {
            16
        } else {
            8 + (case_i % 9)
        };
        let all_mask = ((1u32 << cols) - 1) as u16;
        let forb = if case_i % 8 == 0 {
            special_forbs[(case_i / 8) % special_forbs.len()] & all_mask
        } else {
            (rng.next_u64() as u16) & all_mask
        };
        let allowed = all_mask & !forb;
        let col1 = (rng.next_u64() as u16) & allowed;

        let nr = rng.gen_range(8);
        let nl = rng.gen_range(8);
        let mut r_vec = Vec::with_capacity(nr);
        let mut l_vec = Vec::with_capacity(nl);

        if allowed != 0 {
            for _ in 0..nr {
                let shift = 1 + rng.gen_range(cols);
                let rc = all_mask & !(((1u32 << shift) - 1) as u16);
                let eff = rc & allowed;
                if eff != 0 {
                    let new_left = eff.trailing_zeros();
                    let norm_rc = all_mask & !(((1u32 << new_left) - 1) as u16);
                    let rm = (rng.next_u64() as u16) & all_mask;
                    r_vec.push((norm_rc, rm));
                }
            }
            for _ in 0..nl {
                let shift = 1 + rng.gen_range(cols);
                let lc = ((1u32 << shift) - 1) as u16;
                let eff = lc & allowed;
                if eff != 0 {
                    let new_right = 15 - eff.leading_zeros();
                    let norm_lc = ((1u32 << (new_right + 1)) - 1) as u16;
                    let lm = (rng.next_u64() as u16) & all_mask;
                    l_vec.push((norm_lc, lm));
                }
            }
        }

        verify_post_conv(
            cols,
            all_mask,
            allowed,
            col1,
            &r_vec,
            &l_vec,
            &mut compressed_cases,
        );
        tested_states += 1;
    }

    println!(
        "[BMI2 Equivalence Test] tested_states={}, compressed_cases={}, mismatches=0 | elapsed: {:.3}s",
        tested_states,
        compressed_cases,
        t0.elapsed().as_secs_f64()
    );
    assert!(tested_states >= 50_000, "expected >= 50,000 tested states");
}

/// テスト E: Triple-Mod + SSD 一時退避 + 複数ラン K-way マージの厳密一致＆一時ファイル完全削除テスト
#[test]
fn test_spilled_triple_mod_kway_merge_and_cleanup() {
    let t0 = Instant::now();
    let mods = [2_147_483_629u32, 2_147_483_587, 2_147_483_579];
    let spill_dir = std::env::temp_dir().join(format!("a392418_test_spill_{}", std::process::id()));

    // 起動時残存 .bin 掃除の検証用にダミー .bin を置いておく
    fs::create_dir_all(&spill_dir).unwrap();
    let stale_bin = spill_dir.join("stale_leftover.bin");
    fs::write(&stale_bin, b"stale").unwrap();
    assert!(stale_bin.exists());

    // 幅 16 を含む長方形 (5 x 16, 37万状態) で staging_mb=1, prev_batch=32 に絞り、強制的に 8 本のラン K-way マージを発生させる
    let expected = solve_frontier_dp_crt(5, 16, None, 1, false, false, false).count;
    let res = solve_frontier_dp_spilled::<Mod3>(
        5, 16, false, false, mods,
        1, // 1 MB staging -> 複数 run_r*_f*.bin フラッシュ＋行末 K-way マージを強制発火
        1, 32, &spill_dir,
    );

    assert!(
        !stale_bin.exists(),
        "startup .bin cleanup did not remove stale .bin"
    );
    let remaining_bins: usize = fs::read_dir(&spill_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("bin"))
        .count();
    let _ = fs::remove_dir_all(&spill_dir);

    assert_eq!(
        remaining_bins, 0,
        "temporary .bin files leaked in spill_dir"
    );
    for (k, &p) in mods.iter().enumerate() {
        assert_eq!(
            res.count.0[k] as u128,
            expected % (p as u128),
            "5x16 triple_mod remainder mismatch for prime {}",
            p
        );
    }
    println!(
        "[Spilled Triple-Mod K-way Test] 5x16 exact={}, mods={:?}, rems={:?}, leaked_bins=0 | elapsed: {:.3}s",
        expected,
        mods,
        res.count.0,
        t0.elapsed().as_secs_f64()
    );
}
