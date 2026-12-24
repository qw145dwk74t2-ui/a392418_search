use rayon::prelude::*;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::math::{
    FullState, KEY_MAX_EXT_BYTES, MAX_ACTIVE, MAX_PATTERNS, NUM_SHARDS, SHARD_SHIFT, Tables, Ways,
    pack_state_meta, packed_ext_bytes20, unpack_bytes_to_full_state, unpack_state_meta,
};
use crate::solver::DpResult;
use crate::state_map::{BATCH_FLUSH, ShardBatch, StateMap};
use crate::transition::{
    KeyScratch, advance_state_common, advance_state_valid, build_canonical_key,
    count_last_row_slice, eval_penultimate_u64,
};

/// 圧縮モード（オンメモリ / SSD 一時退避共通）用の圧縮シャード
/// - `key_zstd`: 5 ブロック分離（allowed / col1 / len / head_entry / ext_bytes）をキー辞書順昇順で zstd 圧縮
/// - `ways`: 非圧縮のカウント配列（キー昇順と 1 対 1 対応; `u32` は 4B/状態、`Mod3` は 12B/状態）
pub(crate) struct CompressedShard<W: Ways = u32> {
    pub(crate) count: usize,
    pub(crate) raw_len: usize,
    pub(crate) key_zstd: Vec<u8>,
    pub(crate) ways: Vec<W>,
}

impl<W: Ways> CompressedShard<W> {
    #[inline(always)]
    pub(crate) fn empty() -> Self {
        Self {
            count: 0,
            raw_len: 0,
            key_zstd: Vec::new(),
            ways: Vec::new(),
        }
    }

    #[inline(always)]
    pub(crate) fn bytes(&self) -> usize {
        self.key_zstd.capacity() + self.ways.capacity() * std::mem::size_of::<W>()
    }
}

#[inline(always)]
pub(crate) fn pack_sort_hdr(
    allowed: u16,
    col1: u16,
    r_len: usize,
    l_len: usize,
    head_entry: u32,
) -> u64 {
    ((allowed as u64) << 48)
        | ((col1 as u64) << 32)
        | ((r_len as u64) << 26)
        | ((l_len as u64) << 20)
        | ((head_entry & 0xF_FFFF) as u64)
}

#[inline(always)]
pub(crate) fn unpack_sort_hdr(hdr: u64) -> (u16, u16, usize, usize, u32) {
    let allowed = (hdr >> 48) as u16;
    let col1 = ((hdr >> 32) & 0xFFFF) as u16;
    let r_len = ((hdr >> 26) & 0x3F) as usize;
    let l_len = ((hdr >> 20) & 0x3F) as usize;
    let head_entry = (hdr & 0xF_FFFF) as u32;
    (allowed, col1, r_len, l_len, head_entry)
}

/// 5 ブロック分離フォーマットの展開済みバッファに対するゼロコピー逐次カーソル
pub(crate) struct BlockCursor<'a> {
    count: usize,
    pub(crate) idx: usize,
    ext_pos: usize,
    allowed_blk: &'a [u8],
    col1_blk: &'a [u8],
    len_blk: &'a [u8],
    head_blk: &'a [u8],
    ext_blk: &'a [u8],
}

impl<'a> BlockCursor<'a> {
    pub(crate) fn new(raw: &'a [u8], count: usize) -> Self {
        Self::new_range(raw, count, 0, count, 0)
    }

    pub(crate) fn new_range(
        raw: &'a [u8],
        total_count: usize,
        start_idx: usize,
        end_idx: usize,
        start_ext_pos: usize,
    ) -> Self {
        let p1 = total_count * 2;
        let p2 = p1 + total_count * 2;
        let p3 = p2 + total_count * 2;
        let p4 = p3 + total_count * 3;
        Self {
            count: end_idx,
            idx: start_idx,
            ext_pos: start_ext_pos,
            allowed_blk: &raw[0..p1],
            col1_blk: &raw[p1..p2],
            len_blk: &raw[p2..p3],
            head_blk: &raw[p3..p4],
            ext_blk: &raw[p4..],
        }
    }

    #[inline(always)]
    pub(crate) fn is_done(&self) -> bool {
        self.idx >= self.count
    }

    #[inline(always)]
    pub(crate) fn peek_hdr(&self) -> u64 {
        let i = self.idx;
        let allowed = u16::from_le_bytes([self.allowed_blk[i * 2], self.allowed_blk[i * 2 + 1]]);
        let col1 = u16::from_le_bytes([self.col1_blk[i * 2], self.col1_blk[i * 2 + 1]]);
        let r_len = self.len_blk[i * 2] as usize;
        let l_len = self.len_blk[i * 2 + 1] as usize;
        let h_off = i * 3;
        let head_entry = u32::from_le_bytes([
            self.head_blk[h_off],
            self.head_blk[h_off + 1],
            self.head_blk[h_off + 2],
            0,
        ]);
        pack_sort_hdr(allowed, col1, r_len, l_len, head_entry)
    }

    #[inline(always)]
    pub(crate) fn peek_ext(&self) -> &'a [u8] {
        let i = self.idx;
        let r_len = self.len_blk[i * 2] as usize;
        let l_len = self.len_blk[i * 2 + 1] as usize;
        let ext_len = packed_ext_bytes20(r_len + l_len);
        &self.ext_blk[self.ext_pos..self.ext_pos + ext_len]
    }

    /// 現在位置の `(sort_hdr, allowed, col1, r_len, l_len, head_entry, ext_slice)` を返す
    #[inline(always)]
    pub(crate) fn peek(&self) -> (u64, u16, u16, usize, usize, u32, &'a [u8]) {
        let i = self.idx;
        let allowed = u16::from_le_bytes([self.allowed_blk[i * 2], self.allowed_blk[i * 2 + 1]]);
        let col1 = u16::from_le_bytes([self.col1_blk[i * 2], self.col1_blk[i * 2 + 1]]);
        let r_len = self.len_blk[i * 2] as usize;
        let l_len = self.len_blk[i * 2 + 1] as usize;
        let h_off = i * 3;
        let head_entry = u32::from_le_bytes([
            self.head_blk[h_off],
            self.head_blk[h_off + 1],
            self.head_blk[h_off + 2],
            0,
        ]);
        let ext_len = packed_ext_bytes20(r_len + l_len);
        let ext = &self.ext_blk[self.ext_pos..self.ext_pos + ext_len];
        let hdr = pack_sort_hdr(allowed, col1, r_len, l_len, head_entry);
        (hdr, allowed, col1, r_len, l_len, head_entry, ext)
    }

    #[inline(always)]
    pub(crate) fn advance(&mut self, ext_len: usize) {
        self.idx += 1;
        self.ext_pos += ext_len;
    }
}

/// 5 ブロック分離 + zstd 圧縮エンコーダ（スレッドローカル `Compressor` 再利用対応）
pub(crate) struct BlockEncoder<W: Ways = u32> {
    blk_allowed: Vec<u8>,
    blk_col1: Vec<u8>,
    blk_len: Vec<u8>,
    blk_head: Vec<u8>,
    blk_ext: Vec<u8>,
    ways: Vec<W>,
}

impl<W: Ways> BlockEncoder<W> {
    pub(crate) fn with_capacity(cap_states: usize, cap_ext: usize) -> Self {
        Self {
            blk_allowed: Vec::with_capacity(cap_states * 2),
            blk_col1: Vec::with_capacity(cap_states * 2),
            blk_len: Vec::with_capacity(cap_states * 2),
            blk_head: Vec::with_capacity(cap_states * 3),
            blk_ext: Vec::with_capacity(cap_ext),
            ways: Vec::with_capacity(cap_states),
        }
    }

    #[inline(always)]
    pub(crate) fn push(
        &mut self,
        allowed: u16,
        col1: u16,
        r_len: usize,
        l_len: usize,
        head_entry: u32,
        ext: &[u8],
        w: W,
    ) {
        self.blk_allowed.extend_from_slice(&allowed.to_le_bytes());
        self.blk_col1.extend_from_slice(&col1.to_le_bytes());
        self.blk_len.push(r_len as u8);
        self.blk_len.push(l_len as u8);
        let hb = head_entry.to_le_bytes();
        self.blk_head.extend_from_slice(&hb[..3]);
        self.blk_ext.extend_from_slice(ext);
        self.ways.push(w);
    }

    pub(crate) fn finish_with(
        mut self,
        zcomp: &mut zstd::bulk::Compressor<'_>,
    ) -> CompressedShard<W> {
        let count = self.ways.len();
        let raw_len = self.blk_allowed.len()
            + self.blk_col1.len()
            + self.blk_len.len()
            + self.blk_head.len()
            + self.blk_ext.len();
        let mut raw = Vec::with_capacity(raw_len);
        raw.extend_from_slice(&self.blk_allowed);
        drop(self.blk_allowed);
        raw.extend_from_slice(&self.blk_col1);
        drop(self.blk_col1);
        raw.extend_from_slice(&self.blk_len);
        drop(self.blk_len);
        raw.extend_from_slice(&self.blk_head);
        drop(self.blk_head);
        raw.extend_from_slice(&self.blk_ext);
        drop(self.blk_ext);

        let mut key_zstd = if raw_len > 0 {
            zcomp.compress(&raw).expect("zstd compress failed")
        } else {
            Vec::new()
        };
        drop(raw);
        key_zstd.shrink_to_fit();
        self.ways.shrink_to_fit();

        CompressedShard {
            count,
            raw_len,
            key_zstd,
            ways: self.ways,
        }
    }
}

/// 凍結済み `StateMap<W>` からソート済みフラット配列 `(st_items, st_ext)` を抽出し、マップ本体を即解放する
pub(crate) fn extract_sorted_staging_shard<W: Ways>(
    st_map: StateMap<W>,
) -> (Vec<(u64, u32, W, u8)>, Vec<u8>) {
    let n_st = st_map.len();
    let mut ext_tmp = [0u8; KEY_MAX_EXT_BYTES];
    let mut st_items: Vec<(u64, u32, W, u8)> = Vec::with_capacity(n_st);
    let mut st_ext: Vec<u8> = Vec::with_capacity(st_map.ext_bytes.len());
    let mut byte_cursor = 0usize;
    for i in 0..n_st {
        let core = unsafe { st_map.cores.get_unchecked(i) };
        let (allowed, col1, r_len, l_len, head_entry) = unpack_state_meta(core.meta());
        let ext_len = packed_ext_bytes20(r_len + l_len);
        let off = st_ext.len() as u32;
        if ext_len > 0 {
            st_map
                .ext_bytes
                .copy_to(byte_cursor, &mut ext_tmp[..ext_len]);
            byte_cursor += ext_len;
            st_ext.extend_from_slice(&ext_tmp[..ext_len]);
        }
        let hdr = pack_sort_hdr(allowed, col1, r_len, l_len, head_entry);
        st_items.push((hdr, off, core.ways, ext_len as u8));
    }
    drop(st_map);

    st_items.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0).then_with(|| {
            let ea = &st_ext[a.1 as usize..a.1 as usize + a.3 as usize];
            let eb = &st_ext[b.1 as usize..b.1 as usize + b.3 as usize];
            ea.cmp(eb)
        })
    });
    (st_items, st_ext)
}

/// ステージング用 `StateMap<W>` 群を `next` 圧縮シャード群へ 256 シャード並列で 2-way 線形マージ＆zstd 圧縮する
pub(crate) fn flush_staging_to_compressed<W: Ways>(
    mut staging: Vec<StateMap<W>>,
    next: &mut [Option<CompressedShard<W>>],
    ctx: W::Ctx,
    zstd_level: i32,
) {
    // (a) ピーク抑制＋1T 区間排除のため、全シャードのハッシュ表補助領域を Rayon で並列解放
    staging.par_iter_mut().for_each(|m| m.freeze());

    let staging_slots: Vec<Mutex<Option<StateMap<W>>>> =
        staging.into_iter().map(|m| Mutex::new(Some(m))).collect();
    let next_slots: Vec<Mutex<Option<CompressedShard<W>>>> =
        next.iter_mut().map(|s| Mutex::new(s.take())).collect();
    let next_d = AtomicUsize::new(0);

    // (b)-(c) 256 シャード並列でソート・2-way 線形マージ・方式 B zstd 圧縮（Compressor/Decompressor スレッドローカル再利用）
    rayon::broadcast(|_| {
        let mut zcomp =
            zstd::bulk::Compressor::new(zstd_level).expect("zstd Compressor init failed");
        let mut zdecomp = zstd::bulk::Decompressor::new().expect("zstd Decompressor init failed");

        loop {
            let d = next_d.fetch_add(1, Ordering::Relaxed);
            if d >= NUM_SHARDS {
                break;
            }
            let Some(st_map) = staging_slots[d].lock().unwrap().take() else {
                continue;
            };
            let n_st = st_map.len();
            if n_st == 0 {
                drop(st_map);
                continue;
            }

            let (st_items, st_ext) = extract_sorted_staging_shard(st_map);

            let old_opt = next_slots[d].lock().unwrap().take();
            let merged = match old_opt {
                None => {
                    let mut enc = BlockEncoder::with_capacity(n_st, st_ext.len());
                    for &(hdr, off, w, elen) in &st_items {
                        let (allowed, col1, r_len, l_len, head_entry) = unpack_sort_hdr(hdr);
                        let ext = &st_ext[off as usize..off as usize + elen as usize];
                        enc.push(allowed, col1, r_len, l_len, head_entry, ext, w);
                    }
                    drop(st_items);
                    drop(st_ext);
                    enc.finish_with(&mut zcomp)
                }
                Some(old_shard) => {
                    let old_raw = if old_shard.raw_len > 0 {
                        zdecomp
                            .decompress(&old_shard.key_zstd, old_shard.raw_len)
                            .expect("zstd decompress failed")
                    } else {
                        Vec::new()
                    };
                    let old_count = old_shard.count;
                    let old_ways = old_shard.ways;
                    drop(old_shard.key_zstd);

                    let mut cur = BlockCursor::new(&old_raw, old_count);
                    let mut enc = BlockEncoder::with_capacity(
                        old_count + n_st,
                        old_raw.len().saturating_sub(old_count * 9) + st_ext.len(),
                    );
                    let mut si = 0usize;

                    while !cur.is_done() && si < n_st {
                        let (ohdr, o_a, o_c1, o_rl, o_ll, o_he, o_ext) = cur.peek();
                        let (shdr, soff, sw, selen) = st_items[si];
                        let s_ext = &st_ext[soff as usize..soff as usize + selen as usize];

                        match ohdr.cmp(&shdr).then_with(|| o_ext.cmp(s_ext)) {
                            std::cmp::Ordering::Less => {
                                let ow = old_ways[cur.idx];
                                enc.push(o_a, o_c1, o_rl, o_ll, o_he, o_ext, ow);
                                cur.advance(o_ext.len());
                            }
                            std::cmp::Ordering::Greater => {
                                let (sa, sc1, srl, sll, she) = unpack_sort_hdr(shdr);
                                enc.push(sa, sc1, srl, sll, she, s_ext, sw);
                                si += 1;
                            }
                            std::cmp::Ordering::Equal => {
                                let mut sum_w = old_ways[cur.idx];
                                sum_w.add_assign(sw, ctx);
                                enc.push(o_a, o_c1, o_rl, o_ll, o_he, o_ext, sum_w);
                                cur.advance(o_ext.len());
                                si += 1;
                            }
                        }
                    }
                    while !cur.is_done() {
                        let (_, o_a, o_c1, o_rl, o_ll, o_he, o_ext) = cur.peek();
                        let ow = old_ways[cur.idx];
                        enc.push(o_a, o_c1, o_rl, o_ll, o_he, o_ext, ow);
                        cur.advance(o_ext.len());
                    }
                    while si < n_st {
                        let (shdr, soff, sw, selen) = st_items[si];
                        let s_ext = &st_ext[soff as usize..soff as usize + selen as usize];
                        let (sa, sc1, srl, sll, she) = unpack_sort_hdr(shdr);
                        enc.push(sa, sc1, srl, sll, she, s_ext, sw);
                        si += 1;
                    }

                    drop(old_raw);
                    drop(old_ways);
                    drop(st_items);
                    drop(st_ext);
                    enc.finish_with(&mut zcomp)
                }
            };

            *next_slots[d].lock().unwrap() = Some(merged);
        }
    });

    for (dst, slot) in next.iter_mut().zip(next_slots.into_iter()) {
        *dst = slot.into_inner().unwrap();
    }
}

/// オンメモリ圧縮モード（In-RAM LSM: 5 ブロック分離 + zstd、`u32` および `Mod3` 共通）
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_frontier_dp_compressed<W: Ways>(
    rows: usize,
    cols: usize,
    dp_only: bool,
    verbose: bool,
    ctx: W::Ctx,
    staging_mb: usize,
    zstd_level: i32,
    prev_batch: usize,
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

    // 1 行目の正規化済み状態を初期圧縮シャード群 `prev` に格納
    let init = FullState::empty();
    let mut init_staging: Vec<StateMap<W>> = (0..NUM_SHARDS).map(|_| StateMap::new(0)).collect();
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
            init_staging[dst].add_state(meta, hash, &scratch.ext_data[..ext_len], W::one(), ctx);
        }
    }
    let mut prev: Vec<Option<CompressedShard<W>>> = (0..NUM_SHARDS).map(|_| None).collect();
    flush_staging_to_compressed(init_staging, &mut prev, ctx, zstd_level);

    let mut cur_states: usize = prev.iter().flatten().map(|s| s.count).sum();
    let mut peak_states = cur_states;
    let mut peak_bytes: usize = prev.iter().flatten().map(|s| s.bytes()).sum();
    let mut max_transient_bytes = peak_bytes;
    let num_threads = rayon::current_num_threads();
    let staging_limit_bytes = staging_mb.saturating_mul(1024 * 1024);
    let local_buf_bytes = num_threads * NUM_SHARDS * ShardBatch::<W>::approx_bytes();

    if verbose {
        eprintln!("  [DP row  1/{:>2}] states: {:>10}", rows, cur_states);
        let _ = std::io::stderr().flush();
    }

    let mut row = 1usize;
    while row + 2 < rows {
        let step_start = Instant::now();
        let mut last_flush_log = step_start;
        let mut next: Vec<Option<CompressedShard<W>>> = (0..NUM_SHARDS).map(|_| None).collect();
        let mut prev_bytes_rem: usize = prev.iter().flatten().map(|s| s.bytes()).sum();
        let mut step_peak_bytes: usize = prev_bytes_rem + local_buf_bytes;
        let mut flush_count = 0usize;

        // 初期バケットサイズ：staging 上限に収まるよう控えめに確保（小閾値時は 0 でオンデマンド成長）
        let init_est = if staging_limit_bytes < 64 * 1024 * 1024 {
            0
        } else {
            (staging_limit_bytes / NUM_SHARDS / 64).min(1 << 18)
        };

        let make_staging = || -> (Vec<Mutex<StateMap<W>>>, usize) {
            let shards: Vec<Mutex<StateMap<W>>> = (0..NUM_SHARDS)
                .into_par_iter()
                .map(|_| Mutex::new(StateMap::new(init_est)))
                .collect();
            let b: usize = shards.iter().map(|m| m.lock().unwrap().bytes()).sum();
            (shards, b)
        };

        let (mut staging_shards, staging_init_b) = make_staging();
        let mut live_staging_bytes = staging_init_b;
        let mut cur_next_bytes = 0usize;

        const CHUNK_STATES: usize = 1024;
        let mut batch_start = 0usize;
        while batch_start < NUM_SHARDS {
            let batch_end = (batch_start + prev_batch).min(NUM_SHARDS);

            // 1-2. prev[batch_start..batch_end] を Rayon で並列展開しつつ CHUNK_STATES 単位の tasks も同時構築
            let mut taken_shards: Vec<CompressedShard<W>> =
                Vec::with_capacity(batch_end - batch_start);
            for s_idx in batch_start..batch_end {
                if let Some(in_shard) = prev[s_idx].take() {
                    prev_bytes_rem = prev_bytes_rem.saturating_sub(in_shard.bytes());
                    taken_shards.push(in_shard);
                }
            }

            let expanded_parts: Vec<(Vec<u8>, Vec<W>, usize, Vec<(usize, usize, usize)>)> =
                taken_shards
                    .into_par_iter()
                    .map_init(
                        || zstd::bulk::Decompressor::new().expect("zstd Decompressor init failed"),
                        |zdecomp, in_shard| {
                            let count = in_shard.count;
                            let raw = if in_shard.raw_len > 0 {
                                zdecomp
                                    .decompress(&in_shard.key_zstd, in_shard.raw_len)
                                    .expect("zstd decompress failed")
                            } else {
                                Vec::new()
                            };
                            let ways_vec = in_shard.ways;
                            drop(in_shard.key_zstd);

                            let mut local_tasks = Vec::new();
                            if count > 0 {
                                let len_blk = &raw[count * 4..count * 6];
                                let mut idx = 0usize;
                                let mut ext_pos = 0usize;
                                while idx < count {
                                    let end = (idx + CHUNK_STATES).min(count);
                                    local_tasks.push((idx, end, ext_pos));
                                    for k in idx..end {
                                        let r_len = len_blk[k * 2] as usize;
                                        let l_len = len_blk[k * 2 + 1] as usize;
                                        ext_pos += packed_ext_bytes20(r_len + l_len);
                                    }
                                    idx = end;
                                }
                            }
                            (raw, ways_vec, count, local_tasks)
                        },
                    )
                    .collect();

            let mut expanded: Vec<(Vec<u8>, Vec<W>, usize)> =
                Vec::with_capacity(expanded_parts.len());
            let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::new();
            let mut expanded_bytes = 0usize;
            for (loc_idx, (raw, ways_vec, count, local_tasks)) in
                expanded_parts.into_iter().enumerate()
            {
                expanded_bytes += raw.capacity() + ways_vec.capacity() * std::mem::size_of::<W>();
                for (s_i, e_i, ext_p) in local_tasks {
                    tasks.push((loc_idx, s_i, e_i, ext_p));
                }
                expanded.push((raw, ways_vec, count));
            }

            let base_other_bytes =
                prev_bytes_rem + expanded_bytes + cur_next_bytes + local_buf_bytes;
            let live_st_atomic = AtomicUsize::new(live_staging_bytes);
            let peak_atomic =
                AtomicUsize::new(step_peak_bytes.max(base_other_bytes + live_staging_bytes));
            let next_task = AtomicUsize::new(0);

            if !tasks.is_empty() {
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
                        let t_idx = next_task.fetch_add(1, Ordering::Relaxed);
                        if t_idx >= tasks.len() {
                            break;
                        }
                        let (loc_idx, start_i, end_i, start_ext) = tasks[t_idx];
                        let (ref raw, ref ways_vec, total_count) = expanded[loc_idx];
                        let mut cur =
                            BlockCursor::new_range(raw, total_count, start_i, end_i, start_ext);

                        while !cur.is_done() {
                            let (_, allowed, col1, r_len, l_len, head_entry, ext) = cur.peek();
                            let w_val = ways_vec[cur.idx];
                            let meta = pack_state_meta(allowed, col1, r_len, l_len, head_entry);
                            unpack_bytes_to_full_state(meta, ext, tables.all_mask, &mut st);
                            cur.advance(ext.len());

                            let vp_len = tables.collect_valid_patterns(&st, &mut valid_pats);
                            for pi in 0..vp_len {
                                let pat = unsafe {
                                    pats.get_unchecked(*valid_pats.get_unchecked(pi) as usize)
                                };
                                let (nf, nr_len, nl_len) =
                                    advance_state_valid(&st, pat, &mut tmp_r, &mut tmp_l);
                                let (nmeta, hash, ext_len) = build_canonical_key(
                                    &tables,
                                    &mut scratch,
                                    nf,
                                    st.col1 | pat.mask,
                                    &tmp_r[..nr_len],
                                    &tmp_l[..nl_len],
                                    &pat.add_r[..pat.add_r_len],
                                    &pat.add_l[..pat.add_l_len],
                                );
                                let dst = (hash >> SHARD_SHIFT) as usize;
                                let batch = unsafe { local_batches.get_unchecked_mut(dst) };
                                batch.push(nmeta, hash, &scratch.ext_data[..ext_len], w_val);

                                if batch.len() == BATCH_FLUSH {
                                    let mut guard = staging_shards[dst].lock().unwrap();
                                    let b_before = guard.bytes();
                                    guard.add_batch(&batch.items, &batch.ext_buf, ctx);
                                    let b_after = guard.bytes();
                                    drop(guard);
                                    if b_after > b_before {
                                        let delta = b_after - b_before;
                                        let cur_st = live_st_atomic
                                            .fetch_add(delta, Ordering::Relaxed)
                                            + delta;
                                        peak_atomic.fetch_max(
                                            base_other_bytes + cur_st,
                                            Ordering::Relaxed,
                                        );
                                    }
                                    batch.clear();
                                }
                            }
                        }
                    }

                    for dst in 0..NUM_SHARDS {
                        let batch = &mut local_batches[dst];
                        if !batch.is_empty() {
                            let mut guard = staging_shards[dst].lock().unwrap();
                            let b_before = guard.bytes();
                            guard.add_batch(&batch.items, &batch.ext_buf, ctx);
                            let b_after = guard.bytes();
                            drop(guard);
                            if b_after > b_before {
                                let delta = b_after - b_before;
                                let cur_st =
                                    live_st_atomic.fetch_add(delta, Ordering::Relaxed) + delta;
                                peak_atomic.fetch_max(base_other_bytes + cur_st, Ordering::Relaxed);
                            }
                            batch.clear();
                        }
                    }
                });
            }

            drop(expanded);
            live_staging_bytes = live_st_atomic.load(Ordering::Relaxed);
            step_peak_bytes = peak_atomic.load(Ordering::Relaxed);

            // 3. バッチ完了ごとに staging 容量をチェックし、閾値到達または最終バッチでフラッシュ
            if live_staging_bytes >= staging_limit_bytes || batch_end >= NUM_SHARDS {
                let staging_vec: Vec<StateMap<W>> = staging_shards
                    .into_iter()
                    .map(|m| m.into_inner().unwrap())
                    .collect();
                let has_any = staging_vec.iter().any(|m| m.len() > 0);
                if has_any {
                    flush_staging_to_compressed(staging_vec, &mut next, ctx, zstd_level);
                    flush_count += 1;
                    cur_next_bytes = next.iter().flatten().map(|s| s.bytes()).sum();
                    step_peak_bytes = step_peak_bytes.max(prev_bytes_rem + cur_next_bytes);

                    if verbose && batch_end < NUM_SHARDS && last_flush_log.elapsed().as_secs() >= 30
                    {
                        last_flush_log = Instant::now();
                        let pct = (batch_end as f64) * 100.0 / (NUM_SHARDS as f64);
                        println!(
                            "    [row {:>2} flush {:>2}] prev: {:>3}/{} ({:5.1}%) | next_comp: {:>7.1} MB | peak: {:>7.1} MB | elapsed: {:>6.1}s",
                            row + 1,
                            flush_count,
                            batch_end,
                            NUM_SHARDS,
                            pct,
                            (cur_next_bytes as f64) / (1024.0 * 1024.0),
                            (step_peak_bytes as f64) / (1024.0 * 1024.0),
                            step_start.elapsed().as_secs_f64(),
                        );
                        let _ = std::io::stdout().flush();
                    }
                }
                if batch_end < NUM_SHARDS {
                    let (new_st, new_b) = make_staging();
                    staging_shards = new_st;
                    live_staging_bytes = new_b;
                } else {
                    staging_shards = Vec::new();
                    live_staging_bytes = 0;
                }
            }

            batch_start = batch_end;
        }

        prev = next;
        cur_states = prev.iter().flatten().map(|s| s.count).sum();
        let cur_bytes: usize = prev.iter().flatten().map(|s| s.bytes()).sum();
        let trans_peak = step_peak_bytes.max(cur_bytes);
        if cur_states > peak_states {
            peak_states = cur_states;
        }
        if cur_bytes > peak_bytes {
            peak_bytes = cur_bytes;
        }
        if trans_peak > max_transient_bytes {
            max_transient_bytes = trans_peak;
        }

        if verbose {
            eprintln!(
                "  [DP row {:>2}/{:>2}] states: {:>10} | comp_mem: {:>7.1} MB (peak: {:>7.1} MB) | flushes: {:>2} | step: {:>6.2}s",
                row + 1,
                rows,
                cur_states,
                (cur_bytes as f64) / (1024.0 * 1024.0),
                (trans_peak as f64) / (1024.0 * 1024.0),
                flush_count,
                step_start.elapsed().as_secs_f64(),
            );
            let _ = std::io::stderr().flush();
        }
        row += 1;
    }

    let rem_rows = rows - row;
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

    // 残り 2 行を並列回収（1 シャードずつ展開して評価し即時解放、Decompressor スレッドローカル再利用）
    debug_assert_eq!(rem_rows, 2);
    let eval_start = Instant::now();
    let eval_slots: Vec<Mutex<Option<CompressedShard<W>>>> =
        prev.into_iter().map(Mutex::new).collect();
    let next_shard = AtomicUsize::new(0);
    let done_states = AtomicUsize::new(0);
    let total_sum = Mutex::new(W::zero());
    let last_report = Mutex::new(eval_start);

    rayon::broadcast(|_| {
        let mut zdecomp = zstd::bulk::Decompressor::new().expect("zstd Decompressor init failed");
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
            let n_states = shard.count;
            let raw = if shard.raw_len > 0 {
                zdecomp
                    .decompress(&shard.key_zstd, shard.raw_len)
                    .expect("zstd decompress failed")
            } else {
                Vec::new()
            };
            let ways_vec = shard.ways;
            drop(shard.key_zstd);

            let mut cur = BlockCursor::new(&raw, n_states);
            while !cur.is_done() {
                let (_, allowed, col1, r_len, l_len, head_entry, ext) = cur.peek();
                let w_val = ways_vec[cur.idx];
                let meta = pack_state_meta(allowed, col1, r_len, l_len, head_entry);
                unpack_bytes_to_full_state(meta, ext, tables.all_mask, &mut st);
                cur.advance(ext.len());

                let cnt = eval_penultimate_u64(&tables, &st);
                local_sum.mul_u64_add_assign(w_val, cnt, ctx);
            }
            drop(raw);
            drop(ways_vec);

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
