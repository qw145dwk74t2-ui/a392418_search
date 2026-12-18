use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::env;
use std::io::Write;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// アクティブな追跡点の最大数（n <= 12 で非最終行最大 11 行 -> 最大 22 点）
const MAX_ACTIVE: usize = 24;

/// 16-bit 圧縮エントリの最大数（24個 = 48B、全体 64B に収まる）
const KEY_MAX_ENTRIES: usize = 24;

/// 並列集約用のシャード数（2 のべき乗）
const NUM_SHARDS: usize = 256;
const SHARD_SHIFT: u32 = 56; // 上位 8 bit をシャード番号に使用

/// 単一バッチ時の DP 停止閾値（共有キャッシュは DP 完了後に確保するため 2,500 万まで展開可能）
const MAX_DP_STATES_SINGLE: usize = 25_000_000;

/// 分割バッチ時の DP 停止閾値（共有キャッシュ常駐のまま安全に収める）
const MAX_DP_STATES_BATCHED: usize = 12_000_000;

/// --split-row2 時の DP 停止閾値（8GB 常駐キャッシュ + DP マップ 4〜8GB = 12〜16GB 以内に収める）
const MAX_DP_STATES_ROW2: usize = 10_000_000;

/// デフォルトの共有キャッシュサイズ（GB）
const DEFAULT_CACHE_GB: usize = 8;

/// 共有キャッシュ用 meta_seq ビットレイアウト（n <= 12 対応）:
///   bit  0..12 : col1 (12 bits)
///   bit 12..24 : allowed (12 bits)
///   bit 24..29 : r_len (5 bits, 0..=24)
///   bit 29..34 : l_len (5 bits, 0..=24)
///   bit 34..38 : rem_rows (4 bits, 0..=12)
///   bit 38     : SEQ_LOCK_BIT (1 = 書き込み中, 0 = 確定)
///   bit 39..64 : 世代カウンタ上位 (25 bits)
const CACHE_META_MASK: u64 = (1u64 << 38) - 1;
const SEQ_LOCK_BIT: u64 = 1u64 << 38;
const SEQ_INC: u64 = 1u64 << 38;
const SEQ_MASK: u64 = !CACHE_META_MASK;

#[inline(always)]
fn pack_dp_meta(col1: u16, allowed: u16, r_len: usize, l_len: usize) -> u64 {
    (col1 as u64)
        | ((allowed as u64) << 12)
        | ((r_len as u64) << 24)
        | ((l_len as u64) << 29)
}

#[inline(always)]
fn pack_cache_meta(dp_meta: u64, rem_rows: usize) -> u64 {
    dp_meta | ((rem_rows as u64) << 34)
}

#[inline(always)]
fn unpack_cache_rem_rows(meta_seq: u64) -> usize {
    ((meta_seq >> 34) & 0xF) as usize
}

/// 1行に配置できる点のパターン（0個、1個、または2個）
/// Kogge-Stone フラッドフィル用の事前計算マスク（右・左各 4 つ）を保持
#[derive(Clone, Copy)]
struct RowPattern {
    mask: u16,
    er0: u16,
    er1: u16,
    er2: u16,
    er4: u16,
    el0: u16,
    el1: u16,
    el2: u16,
    el4: u16,
    add_r: [(u16, u16); 2],
    add_r_len: usize,
    add_l: [(u16, u16); 2],
    add_l_len: usize,
}

impl RowPattern {
    fn new(
        mask: u16,
        all_mask: u16,
        add_r: [(u16, u16); 2],
        add_r_len: usize,
        add_l: [(u16, u16); 2],
        add_l_len: usize,
    ) -> Self {
        let empty = all_mask & !mask;
        let er0 = empty;
        let er1 = er0 & (er0 << 1);
        let er2 = er1 & (er1 << 2);
        let er4 = er2 & (er2 << 4);
        let el0 = empty;
        let el1 = el0 & (el0 >> 1);
        let el2 = el1 & (el1 >> 2);
        let el4 = el2 & (el2 >> 4);
        Self {
            mask,
            er0,
            er1,
            er2,
            er4,
            el0,
            el1,
            el2,
            el4,
            add_r,
            add_r_len,
            add_l,
            add_l_len,
        }
    }

    /// Kogge-Stone 4 ステップによる右方向フラッドフィル（最大 15 マス伝播、n <= 12 完全対応）
    #[inline(always)]
    fn propagate_right(&self, mask: u16) -> u16 {
        let mut x = mask & self.er0;
        x |= (x << 1) & self.er0;
        x |= (x << 2) & self.er1;
        x |= (x << 4) & self.er2;
        x |= (x << 8) & self.er4;
        x
    }

    /// Kogge-Stone 4 ステップによる左方向フラッドフィル（最大 15 マス伝播、n <= 12 完全対応）
    #[inline(always)]
    fn propagate_left(&self, mask: u16) -> u16 {
        let mut x = mask & self.el0;
        x |= (x >> 1) & self.el0;
        x |= (x >> 2) & self.el1;
        x |= (x >> 4) & self.el2;
        x |= (x >> 8) & self.el4;
        x
    }
}

/// 探索用の事前計算テーブル（u16 ビットマスク、n <= 12 対応、next_r/next_l テーブル廃止済み）
struct Tables {
    all_mask: u16,
    patterns: Vec<RowPattern>,
    rev_mask: Vec<u16>,
}

fn reverse_mask(mask: u16, n: usize) -> u16 {
    let mut rev = 0u16;
    for c in 0..n {
        if (mask & (1u16 << c)) != 0 {
            rev |= 1u16 << (n - 1 - c);
        }
    }
    rev
}

impl Tables {
    fn new(n: usize) -> Self {
        assert!((1..=12).contains(&n), "n must be between 1 and 12");
        let mask_stride = 1usize << n;
        let all_mask: u16 = ((1u32 << n) - 1) as u16;

        let mut rev_mask = vec![0u16; mask_stride];
        for m in 0..mask_stride {
            rev_mask[m] = reverse_mask(m as u16, n);
        }

        let mut patterns = Vec::new();

        // 0個配置
        patterns.push(RowPattern::new(0, all_mask, [(0, 0); 2], 0, [(0, 0); 2], 0));

        // 1個配置
        for c in 0..n {
            let mask = 1u16 << c;
            let mut add_r = [(0u16, 0u16); 2];
            let mut add_r_len = 0;
            let mut add_l = [(0u16, 0u16); 2];
            let mut add_l_len = 0;

            if c + 1 < n {
                let right_cols = all_mask & !((1u16 << (c + 1)) - 1);
                let init_r = all_mask & !((1u16 << c) - 1);
                add_r[add_r_len] = (right_cols, init_r);
                add_r_len += 1;
            }
            if c > 0 {
                let left_cols = (1u16 << c) - 1;
                let init_l = (1u16 << (c + 1)) - 1;
                add_l[add_l_len] = (left_cols, init_l);
                add_l_len += 1;
            }

            patterns.push(RowPattern::new(
                mask, all_mask, add_r, add_r_len, add_l, add_l_len,
            ));
        }

        // 2個配置 (c1 < c2)
        for c1 in 0..n {
            for c2 in (c1 + 1)..n {
                let mask = (1u16 << c1) | (1u16 << c2);
                let mut add_r = [(0u16, 0u16); 2];
                let mut add_r_len = 0;
                let mut add_l = [(0u16, 0u16); 2];
                let mut add_l_len = 0;

                {
                    let right_cols = all_mask & !((1u16 << (c1 + 1)) - 1);
                    let init_r = ((1u16 << c2) - 1) & !((1u16 << c1) - 1);
                    add_r[add_r_len] = (right_cols, init_r);
                    add_r_len += 1;
                }
                if c2 + 1 < n {
                    let right_cols = all_mask & !((1u16 << (c2 + 1)) - 1);
                    let init_r = all_mask & !((1u16 << c2) - 1);
                    add_r[add_r_len] = (right_cols, init_r);
                    add_r_len += 1;
                }

                if c1 > 0 {
                    let left_cols = (1u16 << c1) - 1;
                    let init_l = (1u16 << (c1 + 1)) - 1;
                    add_l[add_l_len] = (left_cols, init_l);
                    add_l_len += 1;
                }
                {
                    let left_cols = (1u16 << c2) - 1;
                    let init_l = ((1u16 << (c2 + 1)) - 1) & !((1u16 << (c1 + 1)) - 1);
                    add_l[add_l_len] = (left_cols, init_l);
                    add_l_len += 1;
                }

                patterns.push(RowPattern::new(
                    mask, all_mask, add_r, add_r_len, add_l, add_l_len,
                ));
            }
        }

        Self {
            all_mask,
            patterns,
            rev_mask,
        }
    }
}

/// 展開用の作業状態
#[derive(Clone, Copy)]
struct State {
    col1: u16,
    forbidden: u16,
    r_len: u8,
    l_len: u8,
    r_list: [(u16, u16); MAX_ACTIVE],
    l_list: [(u16, u16); MAX_ACTIVE],
}

impl State {
    #[inline(always)]
    fn empty() -> Self {
        Self {
            col1: 0,
            forbidden: 0,
            r_len: 0,
            l_len: 0,
            r_list: [(0, 0); MAX_ACTIVE],
            l_list: [(0, 0); MAX_ACTIVE],
        }
    }
}

/// 16-bit 圧縮: 上位 4 bit に side_cols の境界位置 (1..=11)、下位 12 bit に到達マスク
#[inline(always)]
fn pack_r_entry(right_cols: u16, r_mask: u16) -> u16 {
    ((right_cols.trailing_zeros() as u16) << 12) | r_mask
}

#[inline(always)]
fn pack_l_entry(left_cols: u16, l_mask: u16) -> u16 {
    (((16 - left_cols.leading_zeros()) as u16) << 12) | l_mask
}

#[inline(always)]
fn unpack_r_entry(packed: u16, all_mask: u16) -> (u16, u16) {
    let shift = (packed >> 12) as u32;
    let right_cols = all_mask & !((1u16 << shift) - 1);
    let r_mask = packed & 0x0FFF;
    (right_cols, r_mask)
}

#[inline(always)]
fn unpack_l_entry(packed: u16) -> (u16, u16) {
    let shift = (packed >> 12) as u32;
    let left_cols = (1u16 << shift) - 1;
    let l_mask = packed & 0x0FFF;
    (left_cols, l_mask)
}

/// 64 バイトのハッシュテーブル／フラット配列エントリ（ways == 0 を空きスロットとする）
#[repr(C)]
#[derive(Clone, Copy)]
struct MapEntry {
    ways: u64,
    meta: u64,
    data: [u64; 6],
}

impl MapEntry {
    const EMPTY: Self = Self {
        ways: 0,
        meta: 0,
        data: [0; 6],
    };

    #[inline(always)]
    fn unpack_to_state(&self, all_mask: u16, out: &mut State) {
        let col1 = (self.meta & 0x0FFF) as u16;
        let allowed = ((self.meta >> 12) & 0x0FFF) as u16;
        let r_len = ((self.meta >> 24) & 0x1F) as usize;
        let l_len = ((self.meta >> 29) & 0x1F) as usize;

        out.col1 = col1;
        out.forbidden = all_mask & !allowed;
        out.r_len = r_len as u8;
        out.l_len = l_len as u8;

        for i in 0..r_len {
            let word = self.data[i >> 2];
            let packed = ((word >> ((i & 3) * 16)) & 0xFFFF) as u16;
            out.r_list[i] = unpack_r_entry(packed, all_mask);
        }
        for i in 0..l_len {
            let idx = r_len + i;
            let word = self.data[idx >> 2];
            let packed = ((word >> ((idx & 3) * 16)) & 0xFFFF) as u16;
            out.l_list[i] = unpack_l_entry(packed);
        }
    }
}

/// 正規化済みキー（ハッシュ付き）
#[derive(Clone, Copy)]
struct CanonicalKey {
    meta: u64,
    words: usize,
    data: [u64; 6],
    hash: u64,
}

#[inline(always)]
fn hash_entry(meta: u64, data: &[u64; 6], words: usize) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let mut h = meta.wrapping_mul(K);
    for w in 0..words {
        h = (h.rotate_left(5) ^ data[w]).wrapping_mul(K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h
}

/// 省メモリ・高速なオープンアドレッシング（Linear Probing）マップ
struct CompactMap {
    entries: Vec<MapEntry>,
    mask: usize,
    len: usize,
    grow_at: usize,
}

impl CompactMap {
    fn new(initial_cap: usize) -> Self {
        if initial_cap == 0 {
            return Self {
                entries: Vec::new(),
                mask: 0,
                len: 0,
                grow_at: 0,
            };
        }
        let cap = initial_cap.next_power_of_two().max(16);
        Self {
            entries: vec![MapEntry::EMPTY; cap],
            mask: cap - 1,
            len: 0,
            grow_at: (cap * 7) / 10,
        }
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<MapEntry>()
    }

    fn grow(&mut self) {
        let new_cap = if self.entries.is_empty() {
            64
        } else {
            self.entries.len() * 2
        };
        let mut new_entries = vec![MapEntry::EMPTY; new_cap];
        let new_mask = new_cap - 1;

        for e in &self.entries {
            if e.ways != 0 {
                let r_len = ((e.meta >> 24) & 0x1F) as usize;
                let l_len = ((e.meta >> 29) & 0x1F) as usize;
                let words = (r_len + l_len + 3) >> 2;
                let h = hash_entry(e.meta, &e.data, words);
                let mut idx = (h as usize) & new_mask;
                loop {
                    if new_entries[idx].ways == 0 {
                        new_entries[idx] = *e;
                        break;
                    }
                    idx = (idx + 1) & new_mask;
                }
            }
        }

        self.entries = new_entries;
        self.mask = new_mask;
        self.grow_at = (new_cap * 7) / 10;
    }

    #[inline(always)]
    fn add_ways(&mut self, key: &CanonicalKey, ways: u64) {
        if self.len >= self.grow_at {
            self.grow();
        }
        let mut idx = (key.hash as usize) & self.mask;
        let words = key.words;
        loop {
            let slot = unsafe { self.entries.get_unchecked_mut(idx) };
            if slot.ways == 0 {
                slot.ways = ways;
                slot.meta = key.meta;
                for w in 0..words {
                    slot.data[w] = key.data[w];
                }
                for w in words..6 {
                    slot.data[w] = 0;
                }
                self.len += 1;
                return;
            }
            if slot.meta == key.meta {
                let mut eq = true;
                for w in 0..words {
                    if slot.data[w] != key.data[w] {
                        eq = false;
                        break;
                    }
                }
                if eq {
                    slot.ways += ways;
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// 非空エントリだけを allowed 上位ビット別の 256 バケットへ振り分けつつ即座に解放する
    fn drain_into_sorted_buckets(self, buckets: &mut [Vec<MapEntry>], n: usize) {
        let shift = n.saturating_sub(8);
        for e in self.entries {
            if e.ways != 0 {
                let allowed = ((e.meta >> 12) & 0x0FFF) as usize;
                let b_idx = (allowed >> shift) & 0xFF;
                unsafe { buckets.get_unchecked_mut(b_idx).push(e) };
            }
        }
    }
}

/// 似た状態（allowed, col1, エントリ内容）が隣り合うソートキー
#[inline(always)]
fn entry_sort_key(e: &MapEntry) -> (u16, u16, u64, u64) {
    let col1 = (e.meta & 0x0FFF) as u16;
    let allowed = ((e.meta >> 12) & 0x0FFF) as u16;
    (allowed, col1, e.data[0], e.data[1])
}

/// 64バイト（キャッシュライン1本）のロックフリー共有キャッシュスロット（SeqLock方式）
#[repr(C, align(64))]
struct SharedEntry {
    meta_seq: AtomicU64,
    value: AtomicU64,
    data: [AtomicU64; 6],
}

/// 回収フェーズ用のロックフリー共有キャッシュ（任意サイズ対応・alloc_zeroed による高速確保）
struct SharedCache {
    ptr: *mut SharedEntry,
    len: usize,
    layout: Layout,
}

unsafe impl Sync for SharedCache {}
unsafe impl Send for SharedCache {}

impl SharedCache {
    fn new(slots: usize) -> Self {
        if slots == 0 {
            return Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                layout: Layout::new::<SharedEntry>(),
            };
        }
        assert_eq!(std::mem::size_of::<SharedEntry>(), 64);
        let layout = Layout::array::<SharedEntry>(slots).expect("invalid cache layout");
        let ptr = unsafe { alloc_zeroed(layout) as *mut SharedEntry };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { ptr, len: slots, layout }
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<SharedEntry>()
    }

    /// Lemire の fast range reduction（x86-64 では mul 1 命令で [0, len) にマップ）
    #[inline(always)]
    fn slot_index(&self, hash: u64) -> usize {
        (((hash as u128) * (self.len as u128)) >> 64) as usize
    }

    #[inline(always)]
    fn lookup(&self, cache_meta: u64, key: &CanonicalKey, hash: u64) -> Option<u64> {
        let idx = self.slot_index(hash);
        let slot = unsafe { &*self.ptr.add(idx) };

        let s1 = slot.meta_seq.load(Ordering::Acquire);
        if s1 == 0 || (s1 & SEQ_LOCK_BIT) != 0 || (s1 & CACHE_META_MASK) != cache_meta {
            return None;
        }

        let val = slot.value.load(Ordering::Relaxed);
        for i in 0..key.words {
            if slot.data[i].load(Ordering::Relaxed) != key.data[i] {
                return None;
            }
        }

        fence(Ordering::Acquire);
        if s1 == slot.meta_seq.load(Ordering::Relaxed) {
            Some(val)
        } else {
            None
        }
    }

    #[inline(always)]
    fn store(&self, cache_meta: u64, rem_rows: usize, key: &CanonicalKey, hash: u64, val: u64) {
        let idx = self.slot_index(hash);
        let slot = unsafe { &*self.ptr.add(idx) };

        let s = slot.meta_seq.load(Ordering::Relaxed);
        if (s & SEQ_LOCK_BIT) != 0 {
            return;
        }
        // Depth-Preferred Replacement: より上位層（重い計算結果）を保護
        if s != 0 && unpack_cache_rem_rows(s) > rem_rows {
            return;
        }

        let locked = (s.wrapping_add(SEQ_INC) & SEQ_MASK) | SEQ_LOCK_BIT;
        if slot
            .meta_seq
            .compare_exchange(s, locked, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return;
        }

        fence(Ordering::Release);
        slot.value.store(val, Ordering::Relaxed);
        for i in 0..key.words {
            slot.data[i].store(key.data[i], Ordering::Relaxed);
        }

        let mut next_seq = locked.wrapping_add(SEQ_INC) & SEQ_MASK;
        if next_seq == 0 {
            next_seq = SEQ_INC * 2;
        }
        slot.meta_seq.store(next_seq | cache_meta, Ordering::Release);
    }
}

impl Drop for SharedCache {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                dealloc(self.ptr as *mut u8, self.layout);
            }
        }
    }
}

#[derive(Default)]
struct LocalCacheStats {
    hits: u64,
    misses: u64,
}

/// 配列を (side_cols 降順, mask 昇順) に挿入ソートし、重複・支配エントリを除去する
#[inline(always)]
fn normalize_side_list(arr: &mut [(u16, u16)], len: usize) -> usize {
    if len <= 1 {
        return len;
    }
    for i in 1..len {
        let key = arr[i];
        let mut j = i;
        while j > 0 {
            let prev = arr[j - 1];
            if prev.0 < key.0 || (prev.0 == key.0 && prev.1 > key.1) {
                arr[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }
        arr[j] = key;
    }

    let mut out = 0usize;
    for i in 0..len {
        let (s2, m2) = arr[i];
        let mut dominated = false;
        for j in 0..out {
            if (arr[j].1 & !m2) == 0 {
                dominated = true;
                break;
            }
        }
        if !dominated {
            arr[out] = (s2, m2);
            out += 1;
        }
    }
    out
}

/// domain ビットマスク内のみで右方向へ Kogge-Stone フラッドフィルする
#[inline(always)]
fn flood_right_in_domain(start: u16, domain: u16) -> u16 {
    let mut x = start & domain;
    if x == 0 {
        return 0;
    }
    let d1 = domain & (domain << 1);
    let d2 = d1 & (d1 << 2);
    let d4 = d2 & (d2 << 4);
    x |= (x << 1) & domain;
    x |= (x << 2) & d1;
    x |= (x << 4) & d2;
    x |= (x << 8) & d4;
    x
}

/// domain ビットマスク内のみで左方向へ Kogge-Stone フラッドフィルする
#[inline(always)]
fn flood_left_in_domain(start: u16, domain: u16) -> u16 {
    let mut x = start & domain;
    if x == 0 {
        return 0;
    }
    let d1 = domain & (domain >> 1);
    let d2 = d1 & (d1 >> 2);
    let d4 = d2 & (d2 >> 4);
    x |= (x >> 1) & domain;
    x |= (x >> 2) & d1;
    x |= (x >> 4) & d2;
    x |= (x >> 8) & d4;
    x
}

/// State を正規化（side_cols 境界引き上げ/引き下げ・forbidden 列内事前伝播・支配除去・ソート・左右反転正規化）して CanonicalKey を作る
#[inline(always)]
fn build_canonical_key(tables: &Tables, state: &State) -> CanonicalKey {
    let all_mask = tables.all_mask;
    let allowed = all_mask & !state.forbidden;
    let forbidden = all_mask & state.forbidden;
    let col1 = state.col1 & allowed;

    let mut r_buf = [(0u16, 0u16); MAX_ACTIVE];
    let mut r_len = 0usize;
    for i in 0..state.r_len as usize {
        let (right_cols, mut r_mask) = unsafe { *state.r_list.get_unchecked(i) };
        let eff = right_cols & allowed;
        if eff != 0 {
            let min_c = eff.trailing_zeros();
            let max_c = 15 - eff.leading_zeros();
            // 1. side_cols の境界を eff の最小列 min_c まで引き上げる
            let norm_right = all_mask & !((1u16 << min_c) - 1);
            // 2. forbidden 列内での右方向事前伝播（起点が forbidden のビットのみ安全に伝播可能）
            r_mask |= flood_right_in_domain(r_mask, forbidden);
            // 3. max_c より右の参照されないビットを切り詰め
            r_mask &= (1u16 << (max_c + 1)) - 1;
            // 4. min_c - 1 が forbidden かつ到達可能なら、それより左のビットは完全に冗長
            if min_c > 0 && ((1u16 << (min_c - 1)) & forbidden & r_mask) != 0 {
                r_mask &= !((1u16 << (min_c - 1)) - 1);
            }
            r_buf[r_len] = (norm_right, r_mask);
            r_len += 1;
        }
    }
    r_len = normalize_side_list(&mut r_buf, r_len);

    let mut l_buf = [(0u16, 0u16); MAX_ACTIVE];
    let mut l_len = 0usize;
    for i in 0..state.l_len as usize {
        let (left_cols, mut l_mask) = unsafe { *state.l_list.get_unchecked(i) };
        let eff = left_cols & allowed;
        if eff != 0 {
            let min_c = eff.trailing_zeros();
            let max_c = 15 - eff.leading_zeros();
            // 1. side_cols の境界を eff の最大列 max_c まで引き下げる
            let norm_left = (1u16 << (max_c + 1)) - 1;
            // 2. forbidden 列内での左方向事前伝播
            l_mask |= flood_left_in_domain(l_mask, forbidden);
            // 3. min_c より左の参照されないビットを切り詰め
            l_mask &= !((1u16 << min_c) - 1);
            // 4. max_c + 1 が forbidden かつ到達可能なら、それより右のビットは完全に冗長
            if ((1u16 << (max_c + 1)) & forbidden & l_mask) != 0 {
                l_mask &= (1u16 << (max_c + 2)) - 1;
            }
            l_buf[l_len] = (norm_left, l_mask);
            l_len += 1;
        }
    }
    l_len = normalize_side_list(&mut l_buf, l_len);

    debug_assert!(
        r_len + l_len <= KEY_MAX_ENTRIES,
        "exceeded KEY_MAX_ENTRIES: {}",
        r_len + l_len
    );

    let rev_tbl = &tables.rev_mask;
    let rev_allowed = unsafe { *rev_tbl.get_unchecked(allowed as usize) };
    let rev_col1 = unsafe { *rev_tbl.get_unchecked(col1 as usize) };

    let use_rev = if rev_allowed != allowed {
        rev_allowed < allowed
    } else if rev_col1 != col1 {
        rev_col1 < col1
    } else if l_len != r_len {
        l_len < r_len
    } else {
        let mut rr_buf = [(0u16, 0u16); KEY_MAX_ENTRIES];
        for i in 0..l_len {
            let (s, m) = l_buf[i];
            rr_buf[i] = (
                unsafe { *rev_tbl.get_unchecked(s as usize) },
                unsafe { *rev_tbl.get_unchecked(m as usize) },
            );
        }
        let mut rl_buf = [(0u16, 0u16); KEY_MAX_ENTRIES];
        for i in 0..r_len {
            let (s, m) = r_buf[i];
            rl_buf[i] = (
                unsafe { *rev_tbl.get_unchecked(s as usize) },
                unsafe { *rev_tbl.get_unchecked(m as usize) },
            );
        }
        normalize_side_list(&mut rr_buf, l_len);
        normalize_side_list(&mut rl_buf, r_len);

        let mut cmp = 0i32;
        for i in 0..r_len {
            if rr_buf[i] != r_buf[i] {
                cmp = if rr_buf[i] < r_buf[i] { -1 } else { 1 };
                break;
            }
        }
        if cmp == 0 {
            for i in 0..l_len {
                if rl_buf[i] != l_buf[i] {
                    cmp = if rl_buf[i] < l_buf[i] { -1 } else { 1 };
                    break;
                }
            }
        }
        cmp < 0
    };

    let mut entries16 = [0u16; KEY_MAX_ENTRIES];
    let (final_col1, final_allowed, final_r_len, final_l_len) = if !use_rev {
        for i in 0..r_len {
            entries16[i] = pack_r_entry(r_buf[i].0, r_buf[i].1);
        }
        for i in 0..l_len {
            entries16[r_len + i] = pack_l_entry(l_buf[i].0, l_buf[i].1);
        }
        (col1, allowed, r_len, l_len)
    } else {
        let mut rr_buf = [(0u16, 0u16); KEY_MAX_ENTRIES];
        for i in 0..l_len {
            let (s, m) = l_buf[i];
            rr_buf[i] = (
                unsafe { *rev_tbl.get_unchecked(s as usize) },
                unsafe { *rev_tbl.get_unchecked(m as usize) },
            );
        }
        let mut rl_buf = [(0u16, 0u16); KEY_MAX_ENTRIES];
        for i in 0..r_len {
            let (s, m) = r_buf[i];
            rl_buf[i] = (
                unsafe { *rev_tbl.get_unchecked(s as usize) },
                unsafe { *rev_tbl.get_unchecked(m as usize) },
            );
        }
        let new_r_len = normalize_side_list(&mut rr_buf, l_len);
        let new_l_len = normalize_side_list(&mut rl_buf, r_len);
        for i in 0..new_r_len {
            entries16[i] = pack_r_entry(rr_buf[i].0, rr_buf[i].1);
        }
        for i in 0..new_l_len {
            entries16[new_r_len + i] = pack_l_entry(rl_buf[i].0, rl_buf[i].1);
        }
        (rev_col1, rev_allowed, new_r_len, new_l_len)
    };

    let total_len = final_r_len + final_l_len;
    let words = (total_len + 3) >> 2;
    let mut data = [0u64; 6];
    for w in 0..words {
        let b = w * 4;
        data[w] = (entries16[b] as u64)
            | ((entries16[b + 1] as u64) << 16)
            | ((entries16[b + 2] as u64) << 32)
            | ((entries16[b + 3] as u64) << 48);
    }

    let meta = pack_dp_meta(final_col1, final_allowed, final_r_len, final_l_len);
    let hash = hash_entry(meta, &data, words);

    CanonicalKey {
        meta,
        words,
        data,
        hash,
    }
}

/// 1行進める遷移（Kogge-Stone ビット演算フラッドフィル版）
#[inline(always)]
fn advance_state(tables: &Tables, state: &State, pat_idx: usize, out: &mut State) -> bool {
    let pat = unsafe { tables.patterns.get_unchecked(pat_idx) };
    let p_mask = pat.mask;

    if (p_mask & state.forbidden) != 0 {
        return false;
    }

    let mut next_forbidden = state.forbidden | (state.col1 & p_mask);
    let next_col1 = state.col1 | p_mask;

    let mut r_len = 0usize;
    for i in 0..state.r_len as usize {
        let (right_cols, r_mask) = unsafe { *state.r_list.get_unchecked(i) };
        let r_next = pat.propagate_right(r_mask);
        let r_reach = r_mask | (r_next << 1);
        if (p_mask & right_cols & !r_reach) != 0 {
            return false;
        }
        if r_next == 0 {
            next_forbidden |= right_cols;
        } else {
            unsafe { *out.r_list.get_unchecked_mut(r_len) = (right_cols, r_next) };
            r_len += 1;
        }
    }

    let mut l_len = 0usize;
    for i in 0..state.l_len as usize {
        let (left_cols, l_mask) = unsafe { *state.l_list.get_unchecked(i) };
        let l_next = pat.propagate_left(l_mask);
        let l_reach = l_mask | (l_next >> 1);
        if (p_mask & left_cols & !l_reach) != 0 {
            return false;
        }
        if l_next == 0 {
            next_forbidden |= left_cols;
        } else {
            unsafe { *out.l_list.get_unchecked_mut(l_len) = (left_cols, l_next) };
            l_len += 1;
        }
    }

    let allowed = tables.all_mask & !next_forbidden;

    if next_forbidden != state.forbidden {
        let mut w = 0usize;
        for i in 0..r_len {
            let entry = unsafe { *out.r_list.get_unchecked(i) };
            if (entry.0 & allowed) != 0 {
                unsafe { *out.r_list.get_unchecked_mut(w) = entry };
                w += 1;
            }
        }
        r_len = w;

        let mut w = 0usize;
        for i in 0..l_len {
            let entry = unsafe { *out.l_list.get_unchecked(i) };
            if (entry.0 & allowed) != 0 {
                unsafe { *out.l_list.get_unchecked_mut(w) = entry };
                w += 1;
            }
        }
        l_len = w;
    }

    for i in 0..pat.add_r_len {
        let entry = pat.add_r[i];
        if (entry.0 & allowed) != 0 {
            unsafe { *out.r_list.get_unchecked_mut(r_len) = entry };
            r_len += 1;
        }
    }
    for i in 0..pat.add_l_len {
        let entry = pat.add_l[i];
        if (entry.0 & allowed) != 0 {
            unsafe { *out.l_list.get_unchecked_mut(l_len) = entry };
            l_len += 1;
        }
    }

    out.col1 = next_col1;
    out.forbidden = next_forbidden;
    out.r_len = r_len as u8;
    out.l_len = l_len as u8;
    true
}

/// 最終行の高速ビットカウント
#[inline(always)]
fn count_last_row_slice(allowed: u16, r_list: &[(u16, u16)], l_list: &[(u16, u16)]) -> u64 {
    if r_list.is_empty() && l_list.is_empty() {
        let k = allowed.count_ones() as u64;
        return 1 + ((k * (k + 1)) >> 1);
    }

    let mut valid1 = allowed;
    for &(right_cols, r_mask) in r_list {
        let min_r = r_mask.trailing_zeros();
        valid1 &= !(right_cols & ((1u16 << min_r) - 1));
    }
    for &(left_cols, l_mask) in l_list {
        let max_l = 15 - l_mask.leading_zeros();
        valid1 &= !(left_cols & !((1u16 << (max_l + 1)) - 1));
    }

    let mut total = 1u64 + valid1.count_ones() as u64;

    let mut rem = valid1;
    while rem != 0 {
        let c1 = rem.trailing_zeros();
        rem &= rem - 1;
        if rem == 0 {
            break;
        }

        let mut valid2 = rem;
        let c1_bit = 1u16 << c1;
        let above_c1_mask = !((1u16 << (c1 + 1)) - 1);

        // 右下制約（境界引き上げ後の right_cols でも 100% 厳密）:
        // c2 ∈ right_cols に対して c1 が壁になるため r_mask に c1 < x <= c2 が必要
        // （c1 < c_u のときは r_above == r_mask かつ valid1 で c2 >= min_r 保証済みのため影響なし）
        for &(right_cols, r_mask) in r_list {
            if (right_cols & valid2) != 0 {
                let r_above = r_mask & above_c1_mask;
                if r_above == 0 {
                    valid2 &= !right_cols;
                } else {
                    let min_c2 = r_above.trailing_zeros();
                    valid2 &= !(right_cols & ((1u16 << min_c2) - 1));
                }
                if valid2 == 0 {
                    break;
                }
            }
        }
        if valid2 == 0 {
            continue;
        }

        // 左下制約（境界引き下げ後の left_cols でも 100% 厳密）:
        // c1 ∈ left_cols なら c1 <= max_l <= c_u より l_ge_c1 != 0 かつ min_l <= c_u
        // よって c2 <= min_l なる c2 のみを削れば c2 > c_u には影響しない
        let ge_c1_mask = !((1u16 << c1) - 1);
        for &(left_cols, l_mask) in l_list {
            if (left_cols & c1_bit) != 0 {
                let l_ge_c1 = l_mask & ge_c1_mask;
                if l_ge_c1 == 0 {
                    valid2 = 0;
                } else {
                    let min_l = l_ge_c1.trailing_zeros();
                    valid2 &= !((1u16 << (min_l + 1)) - 1);
                }
                if valid2 == 0 {
                    break;
                }
            }
        }

        total += valid2.count_ones() as u64;
    }

    total
}

/// 残り 2 行（最後から 2 行目 + 最終行）の直接カウント（Kogge-Stone 版）
#[inline(always)]
fn eval_penultimate_row(tables: &Tables, state: &State) -> u64 {
    let mut total = 0u64;
    let all_mask = tables.all_mask;
    let state_forbidden = state.forbidden;
    let state_col1 = state.col1;
    let state_r_len = state.r_len as usize;
    let state_l_len = state.l_len as usize;

    let mut out_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut out_l = [(0u16, 0u16); MAX_ACTIVE];

    'pat_loop: for pat in &tables.patterns {
        let p_mask = pat.mask;
        if (p_mask & state_forbidden) != 0 {
            continue;
        }

        let mut next_forbidden = state_forbidden | (state_col1 & p_mask);

        let mut r_len = 0usize;
        for i in 0..state_r_len {
            let (right_cols, r_mask) = unsafe { *state.r_list.get_unchecked(i) };
            let r_next = pat.propagate_right(r_mask);
            let r_reach = r_mask | (r_next << 1);
            if (p_mask & right_cols & !r_reach) != 0 {
                continue 'pat_loop;
            }
            if r_next == 0 {
                next_forbidden |= right_cols;
            } else if (right_cols & !r_next) != 0 {
                unsafe { *out_r.get_unchecked_mut(r_len) = (right_cols, r_next) };
                r_len += 1;
            }
        }

        let mut l_len = 0usize;
        for i in 0..state_l_len {
            let (left_cols, l_mask) = unsafe { *state.l_list.get_unchecked(i) };
            let l_next = pat.propagate_left(l_mask);
            let l_reach = l_mask | (l_next >> 1);
            if (p_mask & left_cols & !l_reach) != 0 {
                continue 'pat_loop;
            }
            if l_next == 0 {
                next_forbidden |= left_cols;
            } else if (left_cols & !l_next) != 0 {
                unsafe { *out_l.get_unchecked_mut(l_len) = (left_cols, l_next) };
                l_len += 1;
            }
        }

        let allowed = all_mask & !next_forbidden;

        let mut w_r = 0usize;
        for i in 0..r_len {
            let entry = unsafe { *out_r.get_unchecked(i) };
            if (entry.0 & allowed & !entry.1) != 0 {
                unsafe { *out_r.get_unchecked_mut(w_r) = entry };
                w_r += 1;
            }
        }
        for i in 0..pat.add_r_len {
            let entry = pat.add_r[i];
            if (entry.0 & allowed & !entry.1) != 0 {
                unsafe { *out_r.get_unchecked_mut(w_r) = entry };
                w_r += 1;
            }
        }

        let mut w_l = 0usize;
        for i in 0..l_len {
            let entry = unsafe { *out_l.get_unchecked(i) };
            if (entry.0 & allowed & !entry.1) != 0 {
                unsafe { *out_l.get_unchecked_mut(w_l) = entry };
                w_l += 1;
            }
        }
        for i in 0..pat.add_l_len {
            let entry = pat.add_l[i];
            if (entry.0 & allowed & !entry.1) != 0 {
                unsafe { *out_l.get_unchecked_mut(w_l) = entry };
                w_l += 1;
            }
        }

        total += count_last_row_slice(allowed, &out_r[..w_r], &out_l[..w_l]);
    }

    total
}

/// 残り rem_rows 行を共有キャッシュ付き DFS でカウントする
fn eval_rem_cached(
    tables: &Tables,
    rem_rows: usize,
    state: &State,
    cache_rem_mask: u32,
    cache: &SharedCache,
    stats: &mut LocalCacheStats,
) -> u64 {
    if cache.len > 0 && ((cache_rem_mask & (1u32 << rem_rows)) != 0) {
        let key = build_canonical_key(tables, state);
        let cache_meta = pack_cache_meta(key.meta, rem_rows);
        // rem_rows をハッシュに混ぜて異なる層同士の衝突を防止
        let hash = key.hash ^ (rem_rows as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        if let Some(val) = cache.lookup(cache_meta, &key, hash) {
            stats.hits += 1;
            return val;
        }
        stats.misses += 1;
        let val = eval_rem_body(tables, rem_rows, state, cache_rem_mask, cache, stats);
        cache.store(cache_meta, rem_rows, &key, hash, val);
        return val;
    }

    eval_rem_body(tables, rem_rows, state, cache_rem_mask, cache, stats)
}

#[inline(always)]
fn eval_rem_body(
    tables: &Tables,
    rem_rows: usize,
    state: &State,
    cache_rem_mask: u32,
    cache: &SharedCache,
    stats: &mut LocalCacheStats,
) -> u64 {
    if rem_rows == 1 {
        let allowed = tables.all_mask & !state.forbidden;
        return count_last_row_slice(
            allowed,
            &state.r_list[..state.r_len as usize],
            &state.l_list[..state.l_len as usize],
        );
    }
    if rem_rows == 2 {
        return eval_penultimate_row(tables, state);
    }

    let mut total = 0u64;
    let mut ns = State::empty();
    for pat_idx in 0..tables.patterns.len() {
        if advance_state(tables, state, pat_idx, &mut ns) {
            total += eval_rem_cached(tables, rem_rows - 1, &ns, cache_rem_mask, cache, stats);
        }
    }
    total
}

struct DpResult {
    count: u64,
    peak_bytes: usize,
    peak_states: usize,
    stop_row: usize,
    rem_rows: usize,
    cache_hits: u64,
    cache_misses: u64,
}

/// row 1 の正規化済み状態一覧（n=10 で 31 状態、n=12 で 43 状態）を生成する
fn build_row1_entries(tables: &Tables) -> Vec<MapEntry> {
    let init = State::empty();
    let mut ns = State::empty();
    let mut map = CompactMap::new(128);
    for pat_idx in 0..tables.patterns.len() {
        if advance_state(tables, &init, pat_idx, &mut ns) {
            let key = build_canonical_key(tables, &ns);
            map.add_ways(&key, 1);
        }
    }
    let mut list: Vec<MapEntry> = map.entries.into_iter().filter(|e| e.ways != 0).collect();
    // 1行目の配置点数（col1.count_ones）昇順（重い順：空行 → 1点 → 2点）に並べる
    list.sort_by_key(|e| {
        let col1 = (e.meta & 0x0FFF) as u16;
        (col1.count_ones(), col1)
    });
    list
}

/// 1 行分の正規化済み状態群から 1 ステップだけ進めて次行の正規化済み状態一覧を生成する（row 1 -> row 2 分割用）
fn advance_entries_one_row(tables: &Tables, entries: &[MapEntry]) -> Vec<MapEntry> {
    let mut map = CompactMap::new((entries.len() * 64).max(128));
    let mut st = State::empty();
    let mut ns = State::empty();
    for entry in entries {
        entry.unpack_to_state(tables.all_mask, &mut st);
        let ways = entry.ways;
        for pat_idx in 0..tables.patterns.len() {
            if advance_state(tables, &st, pat_idx, &mut ns) {
                let key = build_canonical_key(tables, &ns);
                map.add_ways(&key, ways);
            }
        }
    }
    let mut list: Vec<MapEntry> = map.entries.into_iter().filter(|e| e.ways != 0).collect();
    // 配置点数（col1.count_ones）昇順（重い順）にソート
    list.sort_by_key(|e| {
        let col1 = (e.meta & 0x0FFF) as u16;
        let allowed = ((e.meta >> 12) & 0x0FFF) as u16;
        (col1.count_ones(), std::cmp::Reverse(allowed.count_ones()), col1)
    });
    list
}

/// 指定した開始行 `start_row` の状態群（1 グループ）から DP 展開 → フラット圧縮・ソート → 共有キャッシュ付き並列 DFS 回収を実行
/// `external_cache` が Some の場合はバッチ／サブバッチ間で共有キャッシュを使い回す（解放しない）
fn solve_group_from_row(
    tables: &Tables,
    n: usize,
    start_row: usize,
    group_entries: &[MapEntry],
    max_dp_states: usize,
    cache_gb: usize,
    external_cache: Option<&SharedCache>,
    verbose: bool,
    dp_only: bool,
) -> DpResult {
    let ext_cache_bytes = external_cache.map_or(0, |c| c.bytes());
    let mut current_shards: Vec<CompactMap> = (0..NUM_SHARDS).map(|_| CompactMap::new(0)).collect();
    for entry in group_entries {
        let r_len = ((entry.meta >> 24) & 0x1F) as usize;
        let l_len = ((entry.meta >> 29) & 0x1F) as usize;
        let words = (r_len + l_len + 3) >> 2;
        let h = hash_entry(entry.meta, &entry.data, words);
        let key = CanonicalKey {
            meta: entry.meta,
            words,
            data: entry.data,
            hash: h,
        };
        let dst = (h >> SHARD_SHIFT) as usize;
        current_shards[dst].add_ways(&key, entry.ways);
    }

    let mut cur_states = group_entries.len();
    let mut peak_states = cur_states;
    let mut peak_bytes = ext_cache_bytes;

    let mut row = start_row;
    while row + 2 < n && cur_states <= max_dp_states {
        let step_start = Instant::now();

        let est_per_shard = ((cur_states * 4) / NUM_SHARDS).clamp(64, 1 << 20);
        let next_shards: Vec<Mutex<CompactMap>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(CompactMap::new(est_per_shard)))
            .collect();

        let input_slots: Vec<Mutex<Option<CompactMap>>> = current_shards
            .into_iter()
            .map(|m| Mutex::new(Some(m)))
            .collect();
        let next_in_shard = AtomicUsize::new(0);
        let num_pats = tables.patterns.len();

        rayon::broadcast(|_| {
            let mut st = State::empty();
            let mut ns = State::empty();
            const BATCH_FLUSH: usize = 32;
            let mut local_batches: Vec<Vec<(CanonicalKey, u64)>> =
                (0..NUM_SHARDS).map(|_| Vec::with_capacity(BATCH_FLUSH)).collect();

            loop {
                let s_idx = next_in_shard.fetch_add(1, Ordering::Relaxed);
                if s_idx >= NUM_SHARDS {
                    break;
                }
                let map_opt = input_slots[s_idx].lock().unwrap().take();
                let Some(in_map) = map_opt else { continue };

                for entry in &in_map.entries {
                    if entry.ways == 0 {
                        continue;
                    }
                    entry.unpack_to_state(tables.all_mask, &mut st);
                    let ways = entry.ways;

                    for pat_idx in 0..num_pats {
                        if advance_state(tables, &st, pat_idx, &mut ns) {
                            let key = build_canonical_key(tables, &ns);
                            let dst = (key.hash >> SHARD_SHIFT) as usize;
                            let batch = unsafe { local_batches.get_unchecked_mut(dst) };
                            batch.push((key, ways));
                            if batch.len() == BATCH_FLUSH {
                                let mut guard = next_shards[dst].lock().unwrap();
                                for (k, w) in batch.drain(..) {
                                    guard.add_ways(&k, w);
                                }
                            }
                        }
                    }
                }
            }

            for dst in 0..NUM_SHARDS {
                let batch = &mut local_batches[dst];
                if !batch.is_empty() {
                    let mut guard = next_shards[dst].lock().unwrap();
                    for (k, w) in batch.drain(..) {
                        guard.add_ways(&k, w);
                    }
                }
            }
        });

        current_shards = next_shards
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();

        cur_states = current_shards.iter().map(|m| m.len).sum();
        let cur_bytes: usize = current_shards.iter().map(|m| m.bytes()).sum();
        if cur_states > peak_states {
            peak_states = cur_states;
        }
        if cur_bytes + ext_cache_bytes > peak_bytes {
            peak_bytes = cur_bytes + ext_cache_bytes;
        }

        let sec = step_start.elapsed().as_secs_f64();
        let mem_mb = (cur_bytes as f64) / (1024.0 * 1024.0);
        if verbose {
            eprintln!(
                "  [DP row {:>2}/{:>2}] states: {:>11} | map_mem: {:>8.1} MB | step: {:>6.2}s",
                row + 1,
                n,
                cur_states,
                mem_mb,
                sec
            );
            let _ = std::io::stderr().flush();
        }

        row += 1;
    }

    let rem_rows = n - row;

    if dp_only {
        return DpResult {
            count: 0,
            peak_bytes,
            peak_states,
            stop_row: row,
            rem_rows,
            cache_hits: 0,
            cache_misses: 0,
        };
    }

    // ハッシュテーブルを1シャードずつ解放しながら allowed 上位ビット別の 256 バケットへ圧縮
    let sort_start = Instant::now();
    let mut flat_shards: Vec<Vec<MapEntry>> = (0..NUM_SHARDS).map(|_| Vec::new()).collect();
    for m in current_shards {
        m.drain_into_sorted_buckets(&mut flat_shards, n);
    }

    if rem_rows >= 3 {
        let next_b = AtomicUsize::new(0);
        let bucket_ptrs: Vec<usize> = flat_shards
            .iter_mut()
            .map(|v| v as *mut Vec<MapEntry> as usize)
            .collect();
        rayon::broadcast(|_| loop {
            let b = next_b.fetch_add(1, Ordering::Relaxed);
            if b >= NUM_SHARDS {
                break;
            }
            let vec_ref = unsafe { &mut *(bucket_ptrs[b] as *mut Vec<MapEntry>) };
            vec_ref.shrink_to_fit();
            vec_ref.sort_unstable_by_key(entry_sort_key);
        });
    }

    let flat_bytes: usize = flat_shards
        .iter()
        .map(|v| v.capacity() * std::mem::size_of::<MapEntry>())
        .sum();

    // 残り行数に応じたキャッシュ対象 k マスクを決定
    let cache_rem_mask: u32 = if rem_rows <= 2 {
        0
    } else if rem_rows == 3 {
        1u32 << 2
    } else if rem_rows <= 5 {
        (1u32 << 2) | (1u32 << 3) | (1u32 << 4)
    } else {
        let mut mask = 0u32;
        for k in 3..rem_rows {
            mask |= 1u32 << k;
        }
        mask
    };

    // 外部共有キャッシュがあればそれを再利用し、なければ --cache-gb 指定サイズでローカル確保
    let owned_cache: Option<SharedCache> = if external_cache.is_some() || rem_rows <= 2 || cache_gb == 0 {
        None
    } else {
        const SLOTS_PER_GB: usize = (1024 * 1024 * 1024) / 64;
        Some(SharedCache::new(cache_gb * SLOTS_PER_GB))
    };

    let empty_cache = SharedCache::new(0);
    let shared_cache: &SharedCache = match (external_cache, &owned_cache) {
        (Some(c), _) => c,
        (None, Some(c)) => c,
        (None, None) => &empty_cache,
    };

    let eval_bytes = flat_bytes + shared_cache.bytes();
    if eval_bytes > peak_bytes {
        peak_bytes = eval_bytes;
    }

    if verbose {
        eprintln!(
            "  [Hybrid Eval] flat_mem: {:>7.1} MB | sort: {:>5.2}s | cache: {:>5.1} GB ({}) | rem_rows: {} | states: {}",
            (flat_bytes as f64) / (1024.0 * 1024.0),
            sort_start.elapsed().as_secs_f64(),
            (shared_cache.bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
            if external_cache.is_some() { "shared" } else { "local" },
            rem_rows,
            cur_states
        );
        let _ = std::io::stderr().flush();
    }

    const CHUNK_SIZE: usize = 4096;
    let mut work_chunks: Vec<(usize, usize, usize)> = Vec::new();
    for (s_idx, shard) in flat_shards.iter().enumerate() {
        let mut off = 0usize;
        while off < shard.len() {
            let end = (off + CHUNK_SIZE).min(shard.len());
            work_chunks.push((s_idx, off, end));
            off = end;
        }
    }

    let total_chunks = work_chunks.len();
    let next_chunk = AtomicUsize::new(0);
    let done_states = AtomicUsize::new(0);
    let total_count = AtomicU64::new(0);
    let total_hits = AtomicU64::new(0);
    let total_misses = AtomicU64::new(0);

    let eval_start = Instant::now();
    let last_report = Mutex::new(eval_start);

    rayon::broadcast(|_| {
        let mut st = State::empty();
        let mut local_sum = 0u64;
        let mut local_stats = LocalCacheStats::default();

        loop {
            let c_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
            if c_idx >= total_chunks {
                break;
            }
            let (s_idx, start_i, end_i) = work_chunks[c_idx];
            let slice = &flat_shards[s_idx][start_i..end_i];

            if rem_rows == 2 {
                for entry in slice {
                    entry.unpack_to_state(tables.all_mask, &mut st);
                    local_sum += entry.ways * eval_penultimate_row(tables, &st);
                }
            } else {
                for entry in slice {
                    entry.unpack_to_state(tables.all_mask, &mut st);
                    let cnt = eval_rem_cached(
                        tables,
                        rem_rows,
                        &st,
                        cache_rem_mask,
                        shared_cache,
                        &mut local_stats,
                    );
                    local_sum += entry.ways * cnt;
                }
            }

            if verbose {
                let done = done_states.fetch_add(slice.len(), Ordering::Relaxed) + slice.len();
                if done == cur_states || (c_idx & 7) == 0 {
                    if let Ok(mut last) = last_report.try_lock() {
                        let now = Instant::now();
                        if done == cur_states || now.duration_since(*last).as_secs() >= 5 {
                            *last = now;
                            let elapsed = now.duration_since(eval_start).as_secs_f64();
                            let pct = (done as f64) * 100.0 / (cur_states as f64);
                            let eta = if done > 0 && done < cur_states {
                                elapsed * ((cur_states - done) as f64) / (done as f64)
                            } else {
                                0.0
                            };
                            eprintln!(
                                "  [Progress rem={}] {:5.1}% ({:>10} / {}) | elapsed: {:7.1}s | ETA: {:7.1}s ({:.1}m)",
                                rem_rows,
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

        total_count.fetch_add(local_sum, Ordering::Relaxed);
        total_hits.fetch_add(local_stats.hits, Ordering::Relaxed);
        total_misses.fetch_add(local_stats.misses, Ordering::Relaxed);
    });

    let hits = total_hits.load(Ordering::Relaxed);
    let misses = total_misses.load(Ordering::Relaxed);
    if verbose && (hits + misses) > 0 {
        let hit_rate = (hits as f64) * 100.0 / ((hits + misses) as f64);
        eprintln!(
            "  [Cache stats] hit: {:.1}% ({} / {}) | eval_time: {:.2}s",
            hit_rate,
            hits,
            hits + misses,
            eval_start.elapsed().as_secs_f64()
        );
        let _ = std::io::stderr().flush();
    }

    DpResult {
        count: total_count.load(Ordering::Relaxed),
        peak_bytes,
        peak_states,
        stop_row: row,
        rem_rows,
        cache_hits: hits,
        cache_misses: misses,
    }
}

/// ハイブリッド版フロンティア DP
/// - `batches > 1`: row 1 の正規化状態を分割してバッチ実行
/// - `split_row2`: さらに各バッチの row 2 正規化状態を 1 状態ずつサブバッチ実行し、常駐キャッシュを使い回しながら row 7/8 まで押し切る
fn solve_frontier_dp(
    n: usize,
    batches: usize,
    only_batch: Option<usize>,
    split_row2: bool,
    sub_batch_size: usize,
    cache_gb: usize,
    dp_only: bool,
    verbose: bool,
) -> DpResult {
    let tables = Tables::new(n);
    let init = State::empty();

    if n == 1 {
        return DpResult {
            count: count_last_row_slice(tables.all_mask, &[], &[]),
            peak_bytes: 0,
            peak_states: 1,
            stop_row: 0,
            rem_rows: 1,
            cache_hits: 0,
            cache_misses: 0,
        };
    }
    if n == 2 {
        return DpResult {
            count: eval_penultimate_row(&tables, &init),
            peak_bytes: 0,
            peak_states: 1,
            stop_row: 0,
            rem_rows: 2,
            cache_hits: 0,
            cache_misses: 0,
        };
    }

    let row1_entries = build_row1_entries(&tables);
    let num_groups = batches.clamp(1, row1_entries.len());

    if num_groups == 1 && !split_row2 {
        if verbose {
            eprintln!("  [DP row  1/{:>2}] states: {:>11}", n, row1_entries.len());
        }
        return solve_group_from_row(
            &tables,
            n,
            1,
            &row1_entries,
            MAX_DP_STATES_SINGLE,
            cache_gb,
            None,
            verbose,
            dp_only,
        );
    }

    // ラウンドロビンで均等にグループ分割（batches == row1_entries.len() なら 1 状態 = 1 グループ）
    let mut groups: Vec<Vec<MapEntry>> = (0..num_groups).map(|_| Vec::new()).collect();
    for (idx, entry) in row1_entries.into_iter().enumerate() {
        groups[idx % num_groups].push(entry);
    }

    // バッチ／サブバッチループの外側で共有キャッシュを 1 回だけ確保し、全体を通して使い回す
    const SLOTS_PER_GB: usize = (1024 * 1024 * 1024) / 64;
    let persistent_cache = if dp_only || n < 9 || cache_gb == 0 {
        None
    } else {
        Some(SharedCache::new(cache_gb * SLOTS_PER_GB))
    };

    let mut total_count = 0u64;
    let mut max_peak_bytes = persistent_cache.as_ref().map_or(0, |c| c.bytes());
    let mut max_peak_states = 0usize;
    let mut min_stop_row = n;
    let mut max_rem_rows = 0usize;
    let mut total_hits = 0u64;
    let mut total_misses = 0u64;

    let overall_start = Instant::now();
    for (g_idx, group) in groups.iter().enumerate() {
        if let Some(target) = only_batch {
            if g_idx != target {
                continue;
            }
        }
        let g_start = Instant::now();
        if !split_row2 {
            if verbose {
                eprintln!(
                    "\n=== [Batch {:>2}/{:>2}] row1_states: {} ===",
                    g_idx + 1,
                    num_groups,
                    group.len()
                );
            }
            let res = solve_group_from_row(
                &tables,
                n,
                1,
                group,
                MAX_DP_STATES_BATCHED,
                cache_gb,
                persistent_cache.as_ref(),
                verbose,
                dp_only,
            );
            total_count += res.count;
            if res.peak_bytes > max_peak_bytes {
                max_peak_bytes = res.peak_bytes;
            }
            if res.peak_states > max_peak_states {
                max_peak_states = res.peak_states;
            }
            if res.stop_row < min_stop_row {
                min_stop_row = res.stop_row;
            }
            if res.rem_rows > max_rem_rows {
                max_rem_rows = res.rem_rows;
            }
            total_hits += res.cache_hits;
            total_misses += res.cache_misses;

            if verbose {
                let g_sec = g_start.elapsed().as_secs_f64();
                let all_sec = overall_start.elapsed().as_secs_f64();
                eprintln!(
                    "=== [Batch {:>2}/{:>2} Done] stop_row: {}, rem: {}, batch_time: {:.2}s, total_elapsed: {:.1}s, subtotal: {} ===",
                    g_idx + 1,
                    num_groups,
                    res.stop_row,
                    res.rem_rows,
                    g_sec,
                    all_sec,
                    total_count
                );
            }
        } else {
            // --split-row2: row 2 の正規化済み状態を展開し、sub_batch_size 状態ずつサブバッチ処理
            let row2_entries = advance_entries_one_row(&tables, group);
            let step = sub_batch_size.max(1);
            let num_subs = (row2_entries.len() + step - 1) / step;
            if verbose {
                eprintln!(
                    "\n=== [Batch {:>2}/{:>2} (split-row2)] row1_states: {} -> row2_states: {} ({} subbatches, size={}) (cache: {} GB) ===",
                    g_idx + 1,
                    num_groups,
                    group.len(),
                    row2_entries.len(),
                    num_subs,
                    step,
                    if persistent_cache.is_some() { cache_gb } else { 0 }
                );
            }
            let mut batch_count = 0u64;
            let mut stop_row_hist = [0usize; 16];
            for (s_idx, sub_chunk) in row2_entries.chunks(step).enumerate() {
                let s_start = Instant::now();
                if verbose {
                    eprintln!(
                        "\n--- [Sub {:>4}/{:>4}] starting (row2_states: {}) ---",
                        s_idx + 1,
                        num_subs,
                        sub_chunk.len()
                    );
                    let _ = std::io::stderr().flush();
                }
                let res = solve_group_from_row(
                    &tables,
                    n,
                    2,
                    sub_chunk,
                    MAX_DP_STATES_ROW2,
                    cache_gb,
                    persistent_cache.as_ref(),
                    verbose,
                    dp_only,
                );
                batch_count += res.count;
                total_count += res.count;
                if res.peak_bytes > max_peak_bytes {
                    max_peak_bytes = res.peak_bytes;
                }
                if res.peak_states > max_peak_states {
                    max_peak_states = res.peak_states;
                }
                if res.stop_row < min_stop_row {
                    min_stop_row = res.stop_row;
                }
                if res.rem_rows > max_rem_rows {
                    max_rem_rows = res.rem_rows;
                }
                if res.stop_row < stop_row_hist.len() {
                    stop_row_hist[res.stop_row] += 1;
                }
                total_hits += res.cache_hits;
                total_misses += res.cache_misses;

                if verbose {
                    let s_sec = s_start.elapsed().as_secs_f64();
                    let g_elap = g_start.elapsed().as_secs_f64();
                    let done_subs = s_idx + 1;
                    let eta = if done_subs < num_subs {
                        g_elap * ((num_subs - done_subs) as f64) / (done_subs as f64)
                    } else {
                        0.0
                    };
                    let tot_c = res.cache_hits + res.cache_misses;
                    let hr = if tot_c > 0 {
                        (res.cache_hits as f64) * 100.0 / (tot_c as f64)
                    } else {
                        0.0
                    };
                    eprintln!(
                        "  [Sub {:>4}/{:>4} Done] stop_row: {:>2} (rem={}) | states: {:>10} | peak: {:>5.2} GB | hit: {:>5.1}% | {:>6.2}s | batch_ETA: {:>6.1}s",
                        done_subs,
                        num_subs,
                        res.stop_row,
                        res.rem_rows,
                        res.peak_states,
                        (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                        hr,
                        s_sec,
                        eta
                    );
                    let _ = std::io::stderr().flush();
                }
            }
            if verbose {
                let mut hist_str = String::new();
                for (r, &cnt) in stop_row_hist.iter().enumerate() {
                    if cnt > 0 {
                        if !hist_str.is_empty() {
                            hist_str.push_str(", ");
                        }
                        hist_str.push_str(&format!("row{}={}", r, cnt));
                    }
                }
                eprintln!(
                    "=== [Batch {:>2}/{:>2} Done] stop_rows: [{}] | max_states: {} | peak_mem: {:.2} GB | batch_time: {:.2}s | batch_sum: {} ===",
                    g_idx + 1,
                    num_groups,
                    hist_str,
                    max_peak_states,
                    (max_peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    g_start.elapsed().as_secs_f64(),
                    batch_count
                );
            }
        }
    }

    DpResult {
        count: total_count,
        peak_bytes: max_peak_bytes,
        peak_states: max_peak_states,
        stop_row: min_stop_row,
        rem_rows: max_rem_rows,
        cache_hits: total_hits,
        cache_misses: total_misses,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() >= 2 {
        let n: usize = args[1]
            .parse()
            .expect("第1引数には 1〜12 の整数を指定してください");
        let mut batches = 1usize;
        let mut only_batch: Option<usize> = None;
        let mut split_row2 = false;
        let mut sub_batch_size = 1usize;
        let mut cache_gb = DEFAULT_CACHE_GB;
        let mut dp_only = false;

        let mut i = 2;
        while i < args.len() {
            match args[i].as_str() {
                "--batches" => {
                    i += 1;
                    batches = args[i].parse().expect("--batches には正の整数を指定してください");
                }
                "--only-batch" => {
                    i += 1;
                    only_batch = Some(args[i].parse().expect("--only-batch には 0 始まりの整数を指定してください"));
                }
                "--split-row2" => {
                    split_row2 = true;
                }
                "--sub-batch-size" => {
                    i += 1;
                    sub_batch_size = args[i].parse().expect("--sub-batch-size には正の整数を指定してください");
                }
                "--cache-gb" => {
                    i += 1;
                    cache_gb = args[i].parse().expect("--cache-gb には 0 以上の整数を指定してください");
                }
                "--dp-only" => {
                    dp_only = true;
                }
                other => {
                    panic!("不明な引数: {}", other);
                }
            }
            i += 1;
        }

        let start = Instant::now();
        let res = solve_frontier_dp(
            n,
            batches,
            only_batch,
            split_row2,
            sub_batch_size,
            cache_gb,
            dp_only,
            true,
        );
        let elapsed = start.elapsed();
        let tot = res.cache_hits + res.cache_misses;
        let hr = if tot > 0 {
            (res.cache_hits as f64) * 100.0 / (tot as f64)
        } else {
            0.0
        };
        println!(
            "n = {} (batches={}, split_row2={}, cache={}GB): {} (elapsed: {:.4}s, stop_row: {}, rem: {}, peak_states: {}, peak_mem: {:.2} GB, cache_hit: {:.1}%)",
            n,
            batches,
            split_row2,
            cache_gb,
            res.count,
            elapsed.as_secs_f64(),
            res.stop_row,
            res.rem_rows,
            res.peak_states,
            (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            hr
        );
        return;
    }

    let known: [(usize, u64); 10] = [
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
    ];

    println!(
        "OEIS A392418 Hybrid Frontier DP Verification (threads: {}, entry={}B, cache={}GB)",
        rayon::current_num_threads(),
        std::mem::size_of::<MapEntry>(),
        DEFAULT_CACHE_GB
    );
    println!("{:-<92}", "");
    println!(
        "{:<4} | {:>16} | {:<4} | {:>9} | {:>12} | {:>10} | {:>7}",
        "n", "Computed", "OK?", "Time", "PeakStates", "PeakMem", "Hit%"
    );
    println!("{:-<92}", "");

    let mut all_ok = true;
    for &(n, expected) in &known {
        let verbose = n >= 8;
        let start = Instant::now();
        let res = solve_frontier_dp(n, 1, None, false, 1, DEFAULT_CACHE_GB, false, verbose);
        let elapsed = start.elapsed();
        let ok = res.count == expected;
        if !ok {
            all_ok = false;
        }
        let tot = res.cache_hits + res.cache_misses;
        let hr = if tot > 0 {
            (res.cache_hits as f64) * 100.0 / (tot as f64)
        } else {
            0.0
        };
        println!(
            "{:<4} | {:>16} | {:<4} | {:>8.4}s | {:>12} | {:>7.1} MB | {:>6.1}%",
            n,
            res.count,
            if ok { "OK" } else { "NG" },
            elapsed.as_secs_f64(),
            res.peak_states,
            (res.peak_bytes as f64) / (1024.0 * 1024.0),
            hr
        );
    }
    println!("{:-<92}", "");

    if !all_ok {
        eprintln!("Verification FAILED!");
        std::process::exit(1);
    }
    println!("All values (n=1..10) matched 100%!");
}
