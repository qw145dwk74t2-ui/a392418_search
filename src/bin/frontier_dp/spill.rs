use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::compressed::{
    BlockCursor, BlockEncoder, CompressedShard, extract_sorted_staging_shard, unpack_sort_hdr,
};
use crate::math::{
    FullState, KEY_MAX_EXT_BYTES, MAX_ACTIVE, MAX_PATTERNS, NUM_SHARDS, SHARD_SHIFT, Tables, Ways,
    pack_state_meta, packed_ext_bytes20, unpack_bytes_to_full_state,
};
use crate::solver::DpResult;
use crate::state_map::{BATCH_FLUSH, ShardBatch, StateMap};
use crate::transition::{
    KeyScratch, advance_state_common, advance_state_valid, build_canonical_key,
    count_last_row_slice, eval_penultimate_u64,
};

/// SSD 一時退避ファイルのシャード目次エントリ（32B × 256 シャード = 先頭 8192B）
#[derive(Clone, Copy, Default)]
struct ShardTocEntry {
    offset: u64,
    key_zstd_len: u64,
    count: u64,
    raw_len: u64,
}

const TOC_ENTRY_BYTES: usize = 32;
const TOC_BYTES: usize = NUM_SHARDS * TOC_ENTRY_BYTES; // 8192 bytes

fn encode_toc(toc: &[ShardTocEntry; NUM_SHARDS]) -> [u8; TOC_BYTES] {
    let mut buf = [0u8; TOC_BYTES];
    for (i, e) in toc.iter().enumerate() {
        let base = i * TOC_ENTRY_BYTES;
        buf[base..base + 8].copy_from_slice(&e.offset.to_le_bytes());
        buf[base + 8..base + 16].copy_from_slice(&e.key_zstd_len.to_le_bytes());
        buf[base + 16..base + 24].copy_from_slice(&e.count.to_le_bytes());
        buf[base + 24..base + 32].copy_from_slice(&e.raw_len.to_le_bytes());
    }
    buf
}

/// 指定オフセットから厳密に `buf.len()` バイトを読み込む（スレッド固有 `File` ハンドルと併用で完全ロックフリー）
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, buf, offset)
            .expect("spill file seek_read failed");
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, buf, offset)
            .expect("spill file read_at failed");
        assert!(n > 0, "unexpected EOF while reading spill file");
        buf = &mut buf[n..];
        offset += n as u64;
    }
}

/// 起動時に `--spill-dir` を作成し、残存している `.bin` 一時ファイルのみを安全に掃除する
fn prepare_clean_spill_dir(spill_dir: &Path) {
    fs::create_dir_all(spill_dir).expect("failed to create --spill-dir");
    if let Ok(entries) = fs::read_dir(spill_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("bin") {
                let _ = fs::remove_file(&p);
            }
        }
    }
}

/// 一時ファイルから 1 シャード分の圧縮済み `(key_zstd, ways)` を読み出す
fn read_compressed_shard_from_file<W: Ways>(
    file: &File,
    entry: ShardTocEntry,
) -> CompressedShard<W> {
    if entry.count == 0 {
        return CompressedShard::empty();
    }
    let count = entry.count as usize;
    let zlen = entry.key_zstd_len as usize;
    let mut key_zstd = vec![0u8; zlen];
    if zlen > 0 {
        read_exact_at(file, &mut key_zstd, entry.offset);
    }
    let mut ways = vec![W::zero(); count];
    read_exact_at(
        file,
        W::as_le_bytes_mut(&mut ways),
        entry.offset + entry.key_zstd_len,
    );
    CompressedShard {
        count,
        raw_len: entry.raw_len as usize,
        key_zstd,
        ways,
    }
}

/// `staging`（256 シャード）をソート＋方式 B zstd 圧縮し、先頭 8KB 目次付きの単一ランファイルへ書き出す
/// 32 シャード単位でバッチ並列圧縮→順次追記するため、フラッシュ中の追加 RAM も最小限に抑える
fn write_staging_to_run_file<W: Ways>(
    mut staging: Vec<StateMap<W>>,
    run_path: &Path,
    zstd_level: i32,
) -> ([ShardTocEntry; NUM_SHARDS], usize, usize, usize) {
    staging.par_iter_mut().for_each(|m| m.freeze());
    let mut rem_frozen_bytes: usize = staging.iter().map(|m| m.bytes()).sum();
    let mut flush_ram_peak = rem_frozen_bytes;

    let mut staging_opts: Vec<Option<StateMap<W>>> = staging.into_iter().map(Some).collect();
    let mut toc = [ShardTocEntry::default(); NUM_SHARDS];

    let file = File::create(run_path).expect("failed to create spill run file");
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);
    writer
        .write_all(&[0u8; TOC_BYTES])
        .expect("failed to write dummy TOC");
    let mut cur_offset = TOC_BYTES as u64;
    let mut total_states = 0usize;

    const FLUSH_SHARD_BATCH: usize = 32;
    let mut b_start = 0usize;
    while b_start < NUM_SHARDS {
        let b_end = (b_start + FLUSH_SHARD_BATCH).min(NUM_SHARDS);
        let mut batch_maps: Vec<StateMap<W>> = Vec::with_capacity(b_end - b_start);
        let mut batch_in_bytes = 0usize;
        for d in b_start..b_end {
            let m = staging_opts[d].take().unwrap();
            batch_in_bytes += m.bytes();
            batch_maps.push(m);
        }
        rem_frozen_bytes = rem_frozen_bytes.saturating_sub(batch_in_bytes);

        let encoded: Vec<(CompressedShard<W>, usize)> = batch_maps
            .into_par_iter()
            .map_init(
                || zstd::bulk::Compressor::new(zstd_level).expect("zstd Compressor init failed"),
                |zcomp, st_map| {
                    let n_st = st_map.len();
                    if n_st == 0 {
                        return (CompressedShard::empty(), 0usize);
                    }
                    let (st_items, st_ext) = extract_sorted_staging_shard(st_map);
                    let work_bytes = st_items.capacity() * std::mem::size_of::<(u64, u32, W, u8)>()
                        + st_ext.capacity();
                    let mut enc = BlockEncoder::with_capacity(n_st, st_ext.len());
                    for &(hdr, off, w, elen) in &st_items {
                        let (allowed, col1, r_len, l_len, head_entry) = unpack_sort_hdr(hdr);
                        let ext = &st_ext[off as usize..off as usize + elen as usize];
                        enc.push(allowed, col1, r_len, l_len, head_entry, ext, w);
                    }
                    drop(st_items);
                    drop(st_ext);
                    let comp = enc.finish_with(zcomp);
                    (comp, work_bytes)
                },
            )
            .collect();

        let batch_work_bytes: usize = encoded.iter().map(|(c, wb)| c.bytes() + *wb).sum();
        flush_ram_peak = flush_ram_peak.max(rem_frozen_bytes + batch_work_bytes);

        for (i, (shard, _)) in encoded.into_iter().enumerate() {
            let d = b_start + i;
            if shard.count == 0 {
                continue;
            }
            let zlen = shard.key_zstd.len() as u64;
            let ways_bytes = W::as_le_bytes(&shard.ways);
            let wlen = ways_bytes.len() as u64;
            writer
                .write_all(&shard.key_zstd)
                .expect("failed to write run key_zstd");
            writer
                .write_all(ways_bytes)
                .expect("failed to write run ways");
            toc[d] = ShardTocEntry {
                offset: cur_offset,
                key_zstd_len: zlen,
                count: shard.count as u64,
                raw_len: shard.raw_len as u64,
            };
            cur_offset += zlen + wlen;
            total_states += shard.count;
        }

        b_start = b_end;
    }

    writer.flush().expect("failed to flush run BufWriter");
    let mut file = writer.into_inner().expect("failed to unwrap run BufWriter");
    file.seek(SeekFrom::Start(0))
        .expect("failed to seek run TOC");
    file.write_all(&encode_toc(&toc))
        .expect("failed to write run TOC");
    drop(file);

    (toc, cur_offset as usize, total_states, flush_ram_peak)
}

/// 1 つのシャード `d` について `K` 本のランファイルをゼロコピー K-way 線形マージし、再圧縮した `CompressedShard<W>` とピーク作業バイト数を返す
fn kway_merge_single_shard<W: Ways>(
    d: usize,
    runs: &[(PathBuf, [ShardTocEntry; NUM_SHARDS])],
    files: &[File],
    zdecomp: &mut zstd::bulk::Decompressor<'_>,
    zcomp: &mut zstd::bulk::Compressor<'_>,
    ctx: W::Ctx,
) -> (CompressedShard<W>, usize) {
    let mut non_empty_runs = Vec::with_capacity(runs.len());
    for (r_idx, (_, toc)) in runs.iter().enumerate() {
        if toc[d].count > 0 {
            non_empty_runs.push((r_idx, toc[d]));
        }
    }
    if non_empty_runs.is_empty() {
        return (CompressedShard::empty(), 0);
    }
    // 対象シャードを持つランが 1 本だけなら展開・再圧縮すら不要（圧縮バイト列をそのまま通過）
    if non_empty_runs.len() == 1 {
        let (r_idx, entry) = non_empty_runs[0];
        let shard = read_compressed_shard_from_file::<W>(&files[r_idx], entry);
        let b = shard.bytes();
        return (shard, b);
    }

    let k = non_empty_runs.len();
    let mut raw_bufs: Vec<Vec<u8>> = Vec::with_capacity(k);
    let mut ways_bufs: Vec<Vec<W>> = Vec::with_capacity(k);
    let mut counts: Vec<usize> = Vec::with_capacity(k);
    let mut total_in_states = 0usize;
    let mut total_in_ext = 0usize;
    let mut in_ram_bytes = 0usize;

    for (r_idx, entry) in non_empty_runs {
        let shard = read_compressed_shard_from_file::<W>(&files[r_idx], entry);
        let raw = if shard.raw_len > 0 {
            zdecomp
                .decompress(&shard.key_zstd, shard.raw_len)
                .expect("zstd decompress failed in K-way merge")
        } else {
            Vec::new()
        };
        drop(shard.key_zstd);
        let cnt = shard.count;
        total_in_states += cnt;
        total_in_ext += raw.len().saturating_sub(cnt * 9);
        in_ram_bytes += raw.capacity() + shard.ways.capacity() * std::mem::size_of::<W>();
        raw_bufs.push(raw);
        ways_bufs.push(shard.ways);
        counts.push(cnt);
    }

    let mut cursors: Vec<BlockCursor<'_>> = raw_bufs
        .iter()
        .zip(counts.iter())
        .map(|(raw, &cnt)| BlockCursor::new(raw, cnt))
        .collect();
    let mut active: Vec<usize> = Vec::with_capacity(k);
    let mut cur_hdrs: Vec<u64> = vec![0u64; k];
    for r in 0..k {
        if !cursors[r].is_done() {
            cur_hdrs[r] = cursors[r].peek_hdr();
            active.push(r);
        }
    }

    let mut enc = BlockEncoder::<W>::with_capacity(total_in_states, total_in_ext);
    let mut min_ext_buf = [0u8; KEY_MAX_EXT_BYTES];

    while !active.is_empty() {
        let mut best_r = active[0];
        let mut best_hdr = cur_hdrs[best_r];
        for &r in &active[1..] {
            let h = cur_hdrs[r];
            if h < best_hdr || (h == best_hdr && cursors[r].peek_ext() < cursors[best_r].peek_ext())
            {
                best_hdr = h;
                best_r = r;
            }
        }

        let (min_hdr, min_a, min_c1, min_rl, min_ll, min_he, best_ext) = cursors[best_r].peek();
        let min_ext_len = best_ext.len();
        min_ext_buf[..min_ext_len].copy_from_slice(best_ext);
        let min_ext = &min_ext_buf[..min_ext_len];

        let mut sum_w = W::zero();
        for pos in (0..active.len()).rev() {
            let r = active[pos];
            if r == best_r || (cur_hdrs[r] == min_hdr && cursors[r].peek_ext() == min_ext) {
                sum_w.add_assign(ways_bufs[r][cursors[r].idx], ctx);
                cursors[r].advance(min_ext_len);
                if cursors[r].is_done() {
                    active.swap_remove(pos);
                } else {
                    cur_hdrs[r] = cursors[r].peek_hdr();
                }
            }
        }

        enc.push(min_a, min_c1, min_rl, min_ll, min_he, min_ext, sum_w);
    }

    drop(cursors);
    drop(raw_bufs);
    drop(ways_bufs);

    let out_est_bytes = total_in_states * (9 + std::mem::size_of::<W>()) + total_in_ext;
    let merged = enc.finish_with(zcomp);
    (merged, in_ram_bytes + out_est_bytes)
}

/// 行末に `runs`（`K` 本の `run_r{row}_f*.bin`）を 16 シャード単位でバッチ並列 K-way マージして `layer_r{row}.bin` を生成し、
/// 完了直後に全 `File` ハンドルを閉じてから不要な `run_r{row}_f*.bin` を即座に削除する
fn merge_runs_to_layer_file<W: Ways>(
    runs: Vec<(PathBuf, [ShardTocEntry; NUM_SHARDS])>,
    layer_path: &Path,
    ctx: W::Ctx,
    zstd_level: i32,
) -> ([ShardTocEntry; NUM_SHARDS], usize, usize, usize) {
    if runs.is_empty() {
        let toc = [ShardTocEntry::default(); NUM_SHARDS];
        let mut f = File::create(layer_path).expect("failed to create empty layer file");
        f.write_all(&encode_toc(&toc))
            .expect("failed to write empty layer TOC");
        return (toc, TOC_BYTES, 0, 0);
    }

    // フラッシュが 1 回だけ（K == 1）なら K-way マージ不要：リネームのみでゼロコスト完了
    if runs.len() == 1 {
        let (run_path, toc) = &runs[0];
        if layer_path.exists() {
            let _ = fs::remove_file(layer_path);
        }
        fs::rename(run_path, layer_path).expect("failed to rename single run file to layer file");
        let total_states: usize = toc.iter().map(|e| e.count as usize).sum();
        let file_bytes = TOC_BYTES
            + toc
                .iter()
                .map(|e| (e.key_zstd_len as usize) + (e.count as usize) * std::mem::size_of::<W>())
                .sum::<usize>();
        return (*toc, file_bytes, total_states, 0);
    }

    let file = File::create(layer_path).expect("failed to create merged layer file");
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);
    writer
        .write_all(&[0u8; TOC_BYTES])
        .expect("failed to write dummy layer TOC");
    let mut cur_offset = TOC_BYTES as u64;
    let mut toc = [ShardTocEntry::default(); NUM_SHARDS];
    let mut total_states = 0usize;
    let mut merge_ram_peak = 0usize;

    // 16 シャード単位（16 スレッドで各 1 シャード担当）でバッチ並列 K-way マージ -> マージ中ピーク RAM < 4 GB
    const MERGE_SHARD_BATCH: usize = 16;
    let mut b_start = 0usize;
    while b_start < NUM_SHARDS {
        let b_end = (b_start + MERGE_SHARD_BATCH).min(NUM_SHARDS);
        let merged_batch: Vec<(CompressedShard<W>, usize)> = (b_start..b_end)
            .into_par_iter()
            .map_init(
                || {
                    let files: Vec<File> = runs
                        .iter()
                        .map(|(p, _)| File::open(p).expect("failed to open run file for merge"))
                        .collect();
                    let zdecomp =
                        zstd::bulk::Decompressor::new().expect("zstd Decompressor init failed");
                    let zcomp = zstd::bulk::Compressor::new(zstd_level)
                        .expect("zstd Compressor init failed");
                    (files, zdecomp, zcomp)
                },
                |(files, zdecomp, zcomp), d| {
                    kway_merge_single_shard::<W>(d, &runs, files, zdecomp, zcomp, ctx)
                },
            )
            .collect();

        let batch_peak: usize = merged_batch.iter().map(|(_, wb)| *wb).sum();
        merge_ram_peak = merge_ram_peak.max(batch_peak);

        for (i, (shard, _)) in merged_batch.into_iter().enumerate() {
            let d = b_start + i;
            if shard.count == 0 {
                continue;
            }
            let zlen = shard.key_zstd.len() as u64;
            let ways_bytes = W::as_le_bytes(&shard.ways);
            let wlen = ways_bytes.len() as u64;
            writer
                .write_all(&shard.key_zstd)
                .expect("failed to write merged layer key_zstd");
            writer
                .write_all(ways_bytes)
                .expect("failed to write merged layer ways");
            toc[d] = ShardTocEntry {
                offset: cur_offset,
                key_zstd_len: zlen,
                count: shard.count as u64,
                raw_len: shard.raw_len as u64,
            };
            cur_offset += zlen + wlen;
            total_states += shard.count;
        }

        b_start = b_end;
    }

    writer
        .flush()
        .expect("failed to flush merged layer BufWriter");
    let mut file = writer
        .into_inner()
        .expect("failed to unwrap merged layer BufWriter");
    file.seek(SeekFrom::Start(0))
        .expect("failed to seek merged layer TOC");
    file.write_all(&encode_toc(&toc))
        .expect("failed to write merged layer TOC");
    drop(file);

    // 全スレッドの File ハンドルは into_par_iter 終了時点で閉じているため、全 run ファイルを即座に削除
    for (run_path, _) in runs {
        let _ = fs::remove_file(&run_path);
    }

    (toc, cur_offset as usize, total_states, merge_ram_peak)
}

/// SSD 一時退避 + 行末一括 K-way マージエンジン（`--spill-dir <PATH>` 指定時、`u32` および `Mod3` 共通）
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_frontier_dp_spilled<W: Ways>(
    rows: usize,
    cols: usize,
    dp_only: bool,
    verbose: bool,
    ctx: W::Ctx,
    staging_mb: usize,
    zstd_level: i32,
    prev_batch: usize,
    spill_dir: &Path,
) -> DpResult<W> {
    assert!(rows >= 1, "rows must be >= 1");
    prepare_clean_spill_dir(spill_dir);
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

    // 1 行目の正規化済み状態を layer_r01.bin として書き出す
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

    let mut prev_path = spill_dir.join("layer_r01.bin");
    let (mut prev_toc, init_disk_bytes, mut cur_states, init_ram_peak) =
        write_staging_to_run_file(init_staging, &prev_path, zstd_level);

    let mut peak_states = cur_states;
    let mut peak_layer_disk_bytes = init_disk_bytes;
    let mut max_ram_peak_bytes = init_ram_peak;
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
        let target_row = row + 1;
        let mut runs: Vec<(PathBuf, [ShardTocEntry; NUM_SHARDS])> = Vec::new();
        let mut runs_disk_bytes = 0usize;
        let mut step_ram_peak = local_buf_bytes;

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

        const CHUNK_STATES: usize = 1024;
        let mut batch_start = 0usize;
        while batch_start < NUM_SHARDS {
            let batch_end = (batch_start + prev_batch).min(NUM_SHARDS);

            // 1. prev_path (layer_r{row:02}.bin) から対象バッチのシャードをロックなし並列読み込み＋並列展開＋tasks 構築
            let non_empty_indices: Vec<usize> = (batch_start..batch_end)
                .filter(|&s_idx| prev_toc[s_idx].count > 0)
                .collect();

            let expanded_parts: Vec<(Vec<u8>, Vec<W>, usize, Vec<(usize, usize, usize)>)> =
                non_empty_indices
                    .into_par_iter()
                    .map_init(
                        || {
                            let f = File::open(&prev_path).expect("failed to open prev layer file");
                            let zdecomp = zstd::bulk::Decompressor::new()
                                .expect("zstd Decompressor init failed");
                            (f, zdecomp)
                        },
                        |(file, zdecomp), s_idx| {
                            let entry = prev_toc[s_idx];
                            let in_shard = read_compressed_shard_from_file::<W>(file, entry);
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

            // 最終バッチの読み込みが完了した瞬間に全 File ハンドルは閉じているため、前層のファイルを即座に削除して SSD 空き容量を回収
            if batch_end >= NUM_SHARDS {
                let _ = fs::remove_file(&prev_path);
            }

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

            // prev と runs は SSD 上にあるため、RAM 上は expanded + staging + local_batches のみ！
            let base_other_bytes = expanded_bytes + local_buf_bytes;
            let live_st_atomic = AtomicUsize::new(live_staging_bytes);
            let peak_atomic =
                AtomicUsize::new(step_ram_peak.max(base_other_bytes + live_staging_bytes));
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
            step_ram_peak = peak_atomic.load(Ordering::Relaxed);

            // 3. staging 容量が閾値到達または最終バッチなら SSD ランファイルへ書き出して即 RAM 解放（2-way 再圧縮なし！）
            if live_staging_bytes >= staging_limit_bytes || batch_end >= NUM_SHARDS {
                let staging_vec: Vec<StateMap<W>> = staging_shards
                    .into_iter()
                    .map(|m| m.into_inner().unwrap())
                    .collect();
                let has_any = staging_vec.iter().any(|m| m.len() > 0);
                if has_any {
                    let flush_idx = runs.len();
                    let run_path =
                        spill_dir.join(format!("run_r{:02}_f{:02}.bin", target_row, flush_idx));
                    let (run_toc, run_bytes, _run_states, flush_ram) =
                        write_staging_to_run_file(staging_vec, &run_path, zstd_level);
                    runs.push((run_path, run_toc));
                    runs_disk_bytes += run_bytes;
                    step_ram_peak = step_ram_peak.max(flush_ram);

                    if verbose && batch_end < NUM_SHARDS && last_flush_log.elapsed().as_secs() >= 30
                    {
                        last_flush_log = Instant::now();
                        let pct = (batch_end as f64) * 100.0 / (NUM_SHARDS as f64);
                        println!(
                            "    [row {:>2} flush {:>2}] prev: {:>3}/{} ({:5.1}%) | runs_disk: {:>7.1} MB | ram_peak: {:>7.1} MB | elapsed: {:>6.1}s",
                            target_row,
                            runs.len(),
                            batch_end,
                            NUM_SHARDS,
                            pct,
                            (runs_disk_bytes as f64) / (1024.0 * 1024.0),
                            (step_ram_peak as f64) / (1024.0 * 1024.0),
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

        // 4. 行末一括 K-way マージ（K == 1 なら rename のみ、K >= 2 なら 16 シャード単位バッチマージ＋run 即削除）
        let merge_start = Instant::now();
        let num_runs = runs.len();
        let next_layer_path = spill_dir.join(format!("layer_r{:02}.bin", target_row));
        let (next_toc, layer_disk_bytes, next_states, merge_ram_peak) =
            merge_runs_to_layer_file::<W>(runs, &next_layer_path, ctx, zstd_level);
        let merge_sec = merge_start.elapsed().as_secs_f64();

        prev_path = next_layer_path;
        prev_toc = next_toc;
        cur_states = next_states;
        step_ram_peak = step_ram_peak.max(merge_ram_peak);

        if cur_states > peak_states {
            peak_states = cur_states;
        }
        if layer_disk_bytes > peak_layer_disk_bytes {
            peak_layer_disk_bytes = layer_disk_bytes;
        }
        if step_ram_peak > max_ram_peak_bytes {
            max_ram_peak_bytes = step_ram_peak;
        }

        if verbose {
            eprintln!(
                "  [DP row {:>2}/{:>2}] states: {:>10} | layer_disk: {:>7.1} MB | ram_peak: {:>7.1} MB | runs: {:>2} (merge: {:>5.2}s) | step: {:>6.2}s",
                target_row,
                rows,
                cur_states,
                (layer_disk_bytes as f64) / (1024.0 * 1024.0),
                (step_ram_peak as f64) / (1024.0 * 1024.0),
                num_runs,
                merge_sec,
                step_start.elapsed().as_secs_f64(),
            );
            let _ = std::io::stderr().flush();
        }
        row += 1;
    }

    let rem_rows = rows - row;
    if dp_only {
        let _ = fs::remove_file(&prev_path);
        return DpResult {
            count: W::zero(),
            peak_bytes: peak_layer_disk_bytes,
            transient_peak_bytes: max_ram_peak_bytes,
            peak_states,
            stop_row: row,
            rem_rows,
        };
    }

    // 残り 2 行を layer_r{stop_row:02}.bin からロックなし並列読み込み＆展開して回収し、最後にファイルを削除
    debug_assert_eq!(rem_rows, 2);
    let eval_start = Instant::now();
    let next_shard = AtomicUsize::new(0);
    let done_states = AtomicUsize::new(0);
    let total_sum = Mutex::new(W::zero());
    let last_report = Mutex::new(eval_start);
    let eval_ram_per_shard = AtomicUsize::new(0);

    rayon::broadcast(|_| {
        let file = File::open(&prev_path).expect("failed to open final layer file for rem=2 eval");
        let mut zdecomp = zstd::bulk::Decompressor::new().expect("zstd Decompressor init failed");
        let mut st = FullState::empty();
        let mut local_sum = W::zero();

        loop {
            let s_idx = next_shard.fetch_add(1, Ordering::Relaxed);
            if s_idx >= NUM_SHARDS {
                break;
            }
            let entry = prev_toc[s_idx];
            if entry.count == 0 {
                continue;
            }
            let shard = read_compressed_shard_from_file::<W>(&file, entry);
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
            eval_ram_per_shard.fetch_max(
                raw.capacity() + ways_vec.capacity() * std::mem::size_of::<W>(),
                Ordering::Relaxed,
            );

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

    // 全スレッドの File ハンドルが閉じた直後に最終層ファイルも削除
    let _ = fs::remove_file(&prev_path);
    max_ram_peak_bytes =
        max_ram_peak_bytes.max(eval_ram_per_shard.load(Ordering::Relaxed) * num_threads);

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
        peak_bytes: peak_layer_disk_bytes,
        transient_peak_bytes: max_ram_peak_bytes,
        peak_states,
        stop_row: row,
        rem_rows,
    }
}
