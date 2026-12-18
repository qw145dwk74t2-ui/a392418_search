use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::env;
use std::io::Write;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// アクティブな追跡点の最大数（n <= 13 での一時バッファ用: KEY_MAX_ENTRIES + add 最大 2）
const MAX_ACTIVE: usize = 24;

/// 17-bit 圧縮エントリの最大数（22個 = 374 bit <= 384 bit、全体 64B に収まる）
const KEY_MAX_ENTRIES: usize = 22;

/// 並列集約用のシャード数（2 のべき乗）
const NUM_SHARDS: usize = 256;
const SHARD_SHIFT: u32 = 56; // 上位 8 bit をシャード番号に使用

/// 単一バッチ時の DP 停止閾値（親状態数ベース。親 5,000 万状態 ≒ 子 2 億状態 ≒ 約 10GB）
const MAX_DP_PARENTS_SINGLE: usize = 50_000_000;

/// 分割バッチ時の DP 停止閾値（親状態数ベース）
const MAX_DP_PARENTS_BATCHED: usize = 15_000_000;

/// --split-row2 時の DP 停止閾値（親状態数ベース）
const MAX_DP_PARENTS_ROW2: usize = 12_000_000;

/// デフォルトの共有キャッシュサイズ（GB）
const DEFAULT_CACHE_GB: usize = 8;

/// 31-bit 素数 CRT 用の法（積は約 9.9e27 > a(13)）
const CRT_MODS: [u32; 3] = [2_147_483_647, 2_147_483_629, 2_147_483_587];

#[inline(always)]
fn add_mod(a: u32, b: u32, m: u32) -> u32 {
    let mut s = a + b;
    if s >= m {
        s -= m;
    }
    s
}

fn mod_pow(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64;
    base %= m;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = ((res as u128 * base as u128) % (m as u128)) as u64;
        }
        base = ((base as u128 * base as u128) % (m as u128)) as u64;
        exp >>= 1;
    }
    res
}

/// 3 つの 31-bit 素数 CRT_MODS に対する余り (r0, r1, r2) から厳密な u128 を復元（Garner 法）
fn crt_reconstruct(r0: u32, r1: u32, r2: u32) -> u128 {
    let m0 = CRT_MODS[0] as u64;
    let m1 = CRT_MODS[1] as u64;
    let m2 = CRT_MODS[2] as u64;
    let r0 = (r0 as u64) % m0;
    let r1 = (r1 as u64) % m1;
    let r2 = (r2 as u64) % m2;

    let t0 = r0;
    let inv_m0_mod_m1 = mod_pow(m0 % m1, m1 - 2, m1);
    let diff1 = (r1 + m1 - (t0 % m1)) % m1;
    let t1 = (diff1 * inv_m0_mod_m1) % m1;

    let m01_mod_m2 = ((m0 % m2) * (m1 % m2)) % m2;
    let inv_m01_mod_m2 = mod_pow(m01_mod_m2, m2 - 2, m2);
    let x01_mod_m2 = (t0 % m2 + ((t1 % m2) * (m0 % m2)) % m2) % m2;
    let diff2 = (r2 + m2 - x01_mod_m2) % m2;
    let t2 = (diff2 * inv_m01_mod_m2) % m2;

    (t0 as u128)
        + (t1 as u128) * (m0 as u128)
        + (t2 as u128) * (m0 as u128) * (m1 as u128)
}

/// 親エントリ使用中フラグ（meta の bit 63）
const PARENT_USED_BIT: u64 = 1u64 << 63;

/// 共有キャッシュ用 meta_seq ビットレイアウト（n <= 13 対応）:
///   bit  0..13 : col1 (13 bits)
///   bit 13..26 : allowed (13 bits)
///   bit 26..31 : r_len (5 bits, 0..=22)
///   bit 31..36 : l_len (5 bits, 0..=22)
///   bit 36..40 : rem_rows (4 bits, 0..=13)
///   bit 40     : SEQ_LOCK_BIT (1 = 書き込み中, 0 = 確定)
///   bit 41..64 : 世代カウンタ上位 (23 bits)
const CACHE_META_MASK: u64 = (1u64 << 40) - 1;
const SEQ_LOCK_BIT: u64 = 1u64 << 40;
const SEQ_INC: u64 = 1u64 << 40;
const SEQ_MASK: u64 = !CACHE_META_MASK;

/// 親メタ情報のビットレイアウト（col1 を含まない）:
///   bit  0..13 : allowed (13 bits, mask 0x1FFF)
///   bit 13..18 : r_len (5 bits, 0..=22)
///   bit 18..23 : l_len (5 bits, 0..=22)
///   bit 63     : PARENT_USED_BIT (TwoLayerMap 内で使用中フラグ)
#[inline(always)]
fn pack_parent_meta(allowed: u16, r_len: usize, l_len: usize) -> u64 {
    (allowed as u64) | ((r_len as u64) << 13) | ((l_len as u64) << 18)
}

#[inline(always)]
fn unpack_parent_meta(meta: u64) -> (u16, usize, usize) {
    let allowed = (meta & 0x1FFF) as u16;
    let r_len = ((meta >> 13) & 0x1F) as usize;
    let l_len = ((meta >> 18) & 0x1F) as usize;
    (allowed, r_len, l_len)
}

#[inline(always)]
fn pack_full_cache_meta(col1: u16, allowed: u16, r_len: usize, l_len: usize, rem_rows: usize) -> u64 {
    (col1 as u64)
        | ((allowed as u64) << 13)
        | ((r_len as u64) << 26)
        | ((l_len as u64) << 31)
        | ((rem_rows as u64) << 36)
}

#[inline(always)]
fn unpack_cache_rem_rows(meta_seq: u64) -> usize {
    ((meta_seq >> 36) & 0xF) as usize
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

    #[inline(always)]
    fn propagate_right(&self, mask: u16) -> u16 {
        let mut x = mask & self.er0;
        x |= (x << 1) & self.er0;
        x |= (x << 2) & self.er1;
        x |= (x << 4) & self.er2;
        x |= (x << 8) & self.er4;
        x
    }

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

/// 探索用の事前計算テーブル（u16 ビットマスク、n <= 13 対応）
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
        assert!((1..=13).contains(&n), "n must be between 1 and 13");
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

/// 展開用の作業状態（親状態用: col1 は含まない）
#[derive(Clone, Copy)]
struct ParentState {
    forbidden: u16,
    r_len: u8,
    l_len: u8,
    r_list: [(u16, u16); MAX_ACTIVE],
    l_list: [(u16, u16); MAX_ACTIVE],
}

impl ParentState {
    #[inline(always)]
    fn empty() -> Self {
        Self {
            forbidden: 0,
            r_len: 0,
            l_len: 0,
            r_list: [(0, 0); MAX_ACTIVE],
            l_list: [(0, 0); MAX_ACTIVE],
        }
    }
}

/// DFS 回収用の完全状態（col1 含む）
#[derive(Clone, Copy)]
struct FullState {
    col1: u16,
    forbidden: u16,
    r_len: u8,
    l_len: u8,
    r_list: [(u16, u16); MAX_ACTIVE],
    l_list: [(u16, u16); MAX_ACTIVE],
}

impl FullState {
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

/// 17-bit 圧縮: 上位 4 bit に side_cols の境界位置 (1..=12)、下位 13 bit に到達マスク (0x1FFF)
#[inline(always)]
fn pack_r_entry(right_cols: u16, r_mask: u16) -> u32 {
    (right_cols.trailing_zeros() << 13) | (r_mask as u32)
}

#[inline(always)]
fn pack_l_entry(left_cols: u16, l_mask: u16) -> u32 {
    ((16 - left_cols.leading_zeros()) << 13) | (l_mask as u32)
}

#[inline(always)]
fn unpack_r_entry(packed: u32, all_mask: u16) -> (u16, u16) {
    let shift = packed >> 13;
    let right_cols = all_mask & !((1u16 << shift) - 1);
    let r_mask = (packed & 0x1FFF) as u16;
    (right_cols, r_mask)
}

#[inline(always)]
fn unpack_l_entry(packed: u32) -> (u16, u16) {
    let shift = packed >> 13;
    let left_cols = (1u16 << shift) - 1;
    let l_mask = (packed & 0x1FFF) as u16;
    (left_cols, l_mask)
}

#[inline(always)]
fn packed_words17(total_len: usize) -> usize {
    (total_len * 17 + 63) / 64
}

#[inline(always)]
fn write_entry17(data: &mut [u64; 6], idx: usize, val: u32) {
    let bit_pos = idx * 17;
    let w = bit_pos >> 6;
    let off = bit_pos & 63;
    let v = val as u64;
    data[w] |= v << off;
    if off > 47 {
        data[w + 1] |= v >> (64 - off);
    }
}

#[inline(always)]
fn read_entry17(data: &[u64; 6], idx: usize) -> u32 {
    let bit_pos = idx * 17;
    let w = bit_pos >> 6;
    let off = bit_pos & 63;
    let mut v = data[w] >> off;
    if off > 47 {
        v |= data[w + 1] << (64 - off);
    }
    (v & 0x1FFFF) as u32
}

/// 正規化済み親キー（col1 を含まない）
#[derive(Clone, Copy)]
struct ParentKey {
    meta: u64, // PARENT_USED_BIT なし
    words: usize,
    data: [u64; 6],
    hash: u64,
}

#[inline(always)]
fn hash_parent(meta: u64, data: &[u64; 6], words: usize) -> u64 {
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

/// 64 バイトの親エントリ（TwoLayerMap 用）
#[repr(C)]
#[derive(Clone, Copy)]
struct ParentEntry {
    /// bit 63 = 1 が使用中、0 が空きスロット
    meta: u64,
    /// 子アリーナの先頭インデックス（u32::MAX が終端）
    child_head: u32,
    _pad: u32,
    data: [u64; 6],
}

impl ParentEntry {
    #[inline(always)]
    fn is_used(&self) -> bool {
        (self.meta & PARENT_USED_BIT) != 0
    }

    #[inline(always)]
    fn raw_meta(&self) -> u64 {
        self.meta & !PARENT_USED_BIT
    }

    #[inline(always)]
    fn unpack_to_parent_state(&self, all_mask: u16, out: &mut ParentState) {
        let (allowed, r_len, l_len) = unpack_parent_meta(self.meta);
        out.forbidden = all_mask & !allowed;
        out.r_len = r_len as u8;
        out.l_len = l_len as u8;

        for i in 0..r_len {
            let packed = read_entry17(&self.data, i);
            out.r_list[i] = unpack_r_entry(packed, all_mask);
        }
        for i in 0..l_len {
            let packed = read_entry17(&self.data, r_len + i);
            out.l_list[i] = unpack_l_entry(packed);
        }
    }
}

/// 2 層構造マップ: 親キー (allowed, r_list, l_list) -> 子リスト [(col1, ways)]
/// ハッシュテーブル本体は 4B のインデックス配列 `buckets` に分離し、
/// 64B の `ParentEntry` は密な配列 `parents` に格納、子アリーナは 10B/要素の SoA 配列で保持する
struct TwoLayerMap {
    buckets: Vec<u32>,
    mask: usize,
    parent_len: usize,
    grow_at: usize,
    parents: Vec<ParentEntry>,
    child_ways: Vec<u32>,
    child_next: Vec<u32>,
    child_col1: Vec<u16>,
}

impl TwoLayerMap {
    fn new(initial_parent_cap: usize, initial_child_cap: usize) -> Self {
        if initial_parent_cap == 0 {
            return Self {
                buckets: Vec::new(),
                mask: 0,
                parent_len: 0,
                grow_at: 0,
                parents: Vec::new(),
                child_ways: Vec::new(),
                child_next: Vec::new(),
                child_col1: Vec::new(),
            };
        }
        let bucket_cap = (initial_parent_cap * 2).next_power_of_two().max(16);
        Self {
            buckets: vec![u32::MAX; bucket_cap],
            mask: bucket_cap - 1,
            parent_len: 0,
            grow_at: (bucket_cap * 7) / 10,
            parents: Vec::with_capacity(initial_parent_cap),
            child_ways: Vec::with_capacity(initial_child_cap),
            child_next: Vec::with_capacity(initial_child_cap),
            child_col1: Vec::with_capacity(initial_child_cap),
        }
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        self.buckets.capacity() * std::mem::size_of::<u32>()
            + self.parents.capacity() * std::mem::size_of::<ParentEntry>()
            + self.child_ways.capacity() * std::mem::size_of::<u32>()
            + self.child_next.capacity() * std::mem::size_of::<u32>()
            + self.child_col1.capacity() * std::mem::size_of::<u16>()
    }

    fn grow(&mut self) {
        let new_cap = if self.buckets.is_empty() {
            64
        } else {
            self.buckets.len() * 2
        };
        let mut new_buckets = vec![u32::MAX; new_cap];
        let new_mask = new_cap - 1;

        for (p_idx, e) in self.parents.iter().enumerate() {
            let raw = e.raw_meta();
            let (_, r_len, l_len) = unpack_parent_meta(raw);
            let words = packed_words17(r_len + l_len);
            let h = hash_parent(raw, &e.data, words);
            let mut idx = (h as usize) & new_mask;
            loop {
                if new_buckets[idx] == u32::MAX {
                    new_buckets[idx] = p_idx as u32;
                    break;
                }
                idx = (idx + 1) & new_mask;
            }
        }

        self.buckets = new_buckets;
        self.mask = new_mask;
        self.grow_at = (new_cap * 7) / 10;
    }

    /// 親キーを検索または作成し、子 (col1, ways) を mod `modulus` で合算する
    #[inline(always)]
    fn add_child(&mut self, key: &ParentKey, col1: u16, ways: u32, modulus: u32) {
        if self.parent_len >= self.grow_at {
            self.grow();
        }
        let mut idx = (key.hash as usize) & self.mask;
        let words = key.words;
        let used_meta = key.meta | PARENT_USED_BIT;

        loop {
            let b = unsafe { *self.buckets.get_unchecked(idx) };
            if b == u32::MAX {
                let c_idx = self.child_ways.len() as u32;
                self.child_ways.push(ways);
                self.child_next.push(u32::MAX);
                self.child_col1.push(col1);
                let mut data = [0u64; 6];
                for w in 0..words {
                    data[w] = key.data[w];
                }
                let p_idx = self.parents.len() as u32;
                self.parents.push(ParentEntry {
                    meta: used_meta,
                    child_head: c_idx,
                    _pad: 0,
                    data,
                });
                unsafe { *self.buckets.get_unchecked_mut(idx) = p_idx };
                self.parent_len += 1;
                return;
            }
            let slot = unsafe { self.parents.get_unchecked_mut(b as usize) };
            if slot.meta == used_meta {
                let mut eq = true;
                for w in 0..words {
                    if slot.data[w] != key.data[w] {
                        eq = false;
                        break;
                    }
                }
                if eq {
                    let mut cur = slot.child_head;
                    while cur != u32::MAX {
                        let ci = cur as usize;
                        if unsafe { *self.child_col1.get_unchecked(ci) } == col1 {
                            let w = unsafe { self.child_ways.get_unchecked_mut(ci) };
                            *w = add_mod(*w, ways, modulus);
                            return;
                        }
                        cur = unsafe { *self.child_next.get_unchecked(ci) };
                    }
                    let c_idx = self.child_ways.len() as u32;
                    let old_head = slot.child_head;
                    self.child_ways.push(ways);
                    self.child_next.push(old_head);
                    self.child_col1.push(col1);
                    slot.child_head = c_idx;
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// 親キーを検索または作成し、複数の子 (col1, ways) を 1 回の親ルックアップでまとめて合算する
    #[inline(always)]
    fn add_children_batch(&mut self, key: &ParentKey, items: &[(u16, u32)], modulus: u32) {
        if items.is_empty() {
            return;
        }
        if self.parent_len >= self.grow_at {
            self.grow();
        }
        let mut idx = (key.hash as usize) & self.mask;
        let words = key.words;
        let used_meta = key.meta | PARENT_USED_BIT;

        loop {
            let b = unsafe { *self.buckets.get_unchecked(idx) };
            if b == u32::MAX {
                let mut data = [0u64; 6];
                for w in 0..words {
                    data[w] = key.data[w];
                }
                let mut head = u32::MAX;
                for &(col1, ways) in items {
                    let mut cur = head;
                    let mut found = false;
                    while cur != u32::MAX {
                        let ci = cur as usize;
                        if unsafe { *self.child_col1.get_unchecked(ci) } == col1 {
                            let w = unsafe { self.child_ways.get_unchecked_mut(ci) };
                            *w = add_mod(*w, ways, modulus);
                            found = true;
                            break;
                        }
                        cur = unsafe { *self.child_next.get_unchecked(ci) };
                    }
                    if !found {
                        let c_idx = self.child_ways.len() as u32;
                        self.child_ways.push(ways);
                        self.child_next.push(head);
                        self.child_col1.push(col1);
                        head = c_idx;
                    }
                }
                let p_idx = self.parents.len() as u32;
                self.parents.push(ParentEntry {
                    meta: used_meta,
                    child_head: head,
                    _pad: 0,
                    data,
                });
                unsafe { *self.buckets.get_unchecked_mut(idx) = p_idx };
                self.parent_len += 1;
                return;
            }
            let slot = unsafe { self.parents.get_unchecked_mut(b as usize) };
            if slot.meta == used_meta {
                let mut eq = true;
                for w in 0..words {
                    if slot.data[w] != key.data[w] {
                        eq = false;
                        break;
                    }
                }
                if eq {
                    let mut head = slot.child_head;
                    for &(col1, ways) in items {
                        let mut cur = head;
                        let mut found = false;
                        while cur != u32::MAX {
                            let ci = cur as usize;
                            if unsafe { *self.child_col1.get_unchecked(ci) } == col1 {
                                let w = unsafe { self.child_ways.get_unchecked_mut(ci) };
                                *w = add_mod(*w, ways, modulus);
                                found = true;
                                break;
                            }
                            cur = unsafe { *self.child_next.get_unchecked(ci) };
                        }
                        if !found {
                            let c_idx = self.child_ways.len() as u32;
                            self.child_ways.push(ways);
                            self.child_next.push(head);
                            self.child_col1.push(col1);
                            head = c_idx;
                        }
                    }
                    slot.child_head = head;
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// 64バイト（キャッシュライン1本）のロックフリー共有キャッシュスロット（SeqLock方式、rem >= 3 回収用）
#[repr(C, align(64))]
struct SharedEntry {
    meta_seq: AtomicU64,
    value: AtomicU64,
    data: [AtomicU64; 6],
}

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

    #[inline(always)]
    fn slot_index(&self, hash: u64) -> usize {
        (((hash as u128) * (self.len as u128)) >> 64) as usize
    }

    #[inline(always)]
    fn lookup(&self, cache_meta: u64, data: &[u64; 6], words: usize, hash: u64) -> Option<u32> {
        let idx = self.slot_index(hash);
        let slot = unsafe { &*self.ptr.add(idx) };

        let s1 = slot.meta_seq.load(Ordering::Acquire);
        if s1 == 0 || (s1 & SEQ_LOCK_BIT) != 0 || (s1 & CACHE_META_MASK) != cache_meta {
            return None;
        }

        let val = slot.value.load(Ordering::Relaxed);
        for i in 0..words {
            if slot.data[i].load(Ordering::Relaxed) != data[i] {
                return None;
            }
        }

        fence(Ordering::Acquire);
        if s1 == slot.meta_seq.load(Ordering::Relaxed) {
            Some(val as u32)
        } else {
            None
        }
    }

    #[inline(always)]
    fn store(&self, cache_meta: u64, rem_rows: usize, data: &[u64; 6], words: usize, hash: u64, val: u32) {
        let idx = self.slot_index(hash);
        let slot = unsafe { &*self.ptr.add(idx) };

        let s = slot.meta_seq.load(Ordering::Relaxed);
        if (s & SEQ_LOCK_BIT) != 0 {
            return;
        }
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
        slot.value.store(val as u64, Ordering::Relaxed);
        for i in 0..words {
            slot.data[i].store(data[i], Ordering::Relaxed);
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

/// 親状態 (allowed, r_list, l_list) を正規化し、(ParentKey, use_rev, is_self_sym) を返す
/// - use_rev == true のとき、子 col1 も rev_mask[col1] に反転して揃える必要がある
/// - is_self_sym == true のとき、子 col1 は min(col1, rev_mask[col1]) に正規化できる
#[inline(always)]
fn build_parent_key(
    tables: &Tables,
    forbidden_in: u16,
    r_slice: &[(u16, u16)],
    l_slice: &[(u16, u16)],
    add_r: &[(u16, u16)],
    add_l: &[(u16, u16)],
) -> (ParentKey, bool, bool) {
    let all_mask = tables.all_mask;
    let allowed = all_mask & !forbidden_in;
    let forbidden = all_mask & forbidden_in;

    let mut r_buf = [(0u16, 0u16); MAX_ACTIVE];
    let mut r_len = 0usize;
    for &(right_cols, mut r_mask) in r_slice.iter().chain(add_r.iter()) {
        let eff = right_cols & allowed;
        if eff != 0 {
            let min_c = eff.trailing_zeros();
            let max_c = 15 - eff.leading_zeros();
            let norm_right = all_mask & !((1u16 << min_c) - 1);
            r_mask |= flood_right_in_domain(r_mask, forbidden);
            r_mask &= (1u16 << (max_c + 1)) - 1;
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
    for &(left_cols, mut l_mask) in l_slice.iter().chain(add_l.iter()) {
        let eff = left_cols & allowed;
        if eff != 0 {
            let min_c = eff.trailing_zeros();
            let max_c = 15 - eff.leading_zeros();
            let norm_left = (1u16 << (max_c + 1)) - 1;
            l_mask |= flood_left_in_domain(l_mask, forbidden);
            l_mask &= !((1u16 << min_c) - 1);
            if ((1u16 << (max_c + 1)) & forbidden & l_mask) != 0 {
                l_mask &= (1u16 << (max_c + 2)) - 1;
            }
            l_buf[l_len] = (norm_left, l_mask);
            l_len += 1;
        }
    }
    l_len = normalize_side_list(&mut l_buf, l_len);

    assert!(r_len + l_len <= KEY_MAX_ENTRIES);

    let rev_tbl = &tables.rev_mask;
    let rev_allowed = unsafe { *rev_tbl.get_unchecked(allowed as usize) };

    let mut is_self_sym = false;
    let use_rev = if rev_allowed != allowed {
        rev_allowed < allowed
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
        if cmp == 0 {
            is_self_sym = true;
        }
        cmp < 0
    };

    let mut data = [0u64; 6];
    let (final_allowed, final_r_len, final_l_len) = if !use_rev {
        for i in 0..r_len {
            write_entry17(&mut data, i, pack_r_entry(r_buf[i].0, r_buf[i].1));
        }
        for i in 0..l_len {
            write_entry17(&mut data, r_len + i, pack_l_entry(l_buf[i].0, l_buf[i].1));
        }
        (allowed, r_len, l_len)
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
            write_entry17(&mut data, i, pack_r_entry(rr_buf[i].0, rr_buf[i].1));
        }
        for i in 0..new_l_len {
            write_entry17(&mut data, new_r_len + i, pack_l_entry(rl_buf[i].0, rl_buf[i].1));
        }
        (rev_allowed, new_r_len, new_l_len)
    };

    let total_len = final_r_len + final_l_len;
    let words = packed_words17(total_len);

    let meta = pack_parent_meta(final_allowed, final_r_len, final_l_len);
    let hash = hash_parent(meta, &data, words);

    (
        ParentKey {
            meta,
            words,
            data,
            hash,
        },
        use_rev,
        is_self_sym,
    )
}

/// 親状態の 1 行遷移（col1 に依存しない可視性チェック + Kogge-Stone 伝播 + 部分的 forbidden 確定を 1 回だけ実行）
#[inline(always)]
fn advance_parent_common(
    state: &ParentState,
    pat: &RowPattern,
    out_r: &mut [(u16, u16); MAX_ACTIVE],
    out_l: &mut [(u16, u16); MAX_ACTIVE],
) -> Option<(u16, usize, usize)> {
    let p_mask = pat.mask;
    if (p_mask & state.forbidden) != 0 {
        return None;
    }

    let mut base_forbidden = state.forbidden;
    let mut r_len = 0usize;
    for i in 0..state.r_len as usize {
        let (right_cols, r_mask) = unsafe { *state.r_list.get_unchecked(i) };
        let r_next = pat.propagate_right(r_mask);
        let r_reach = r_mask | (r_next << 1);
        if (p_mask & right_cols & !r_reach) != 0 {
            return None;
        }
        if r_next == 0 {
            base_forbidden |= right_cols;
        } else {
            base_forbidden |= right_cols & ((1u16 << r_next.trailing_zeros()) - 1);
            unsafe { *out_r.get_unchecked_mut(r_len) = (right_cols, r_next) };
            r_len += 1;
        }
    }

    let mut l_len = 0usize;
    for i in 0..state.l_len as usize {
        let (left_cols, l_mask) = unsafe { *state.l_list.get_unchecked(i) };
        let l_next = pat.propagate_left(l_mask);
        let l_reach = l_mask | (l_next >> 1);
        if (p_mask & left_cols & !l_reach) != 0 {
            return None;
        }
        if l_next == 0 {
            base_forbidden |= left_cols;
        } else {
            let max_l = 15 - l_next.leading_zeros();
            base_forbidden |= left_cols & !(((1u32 << (max_l + 1)) - 1) as u16);
            unsafe { *out_l.get_unchecked_mut(l_len) = (left_cols, l_next) };
            l_len += 1;
        }
    }

    Some((base_forbidden, r_len, l_len))
}

/// DFS 回収用の 1 行遷移（FullState 版）
#[inline(always)]
fn advance_full_state(tables: &Tables, state: &FullState, pat_idx: usize, out: &mut FullState) -> bool {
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
            next_forbidden |= right_cols & ((1u16 << r_next.trailing_zeros()) - 1);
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
            let max_l = 15 - l_next.leading_zeros();
            next_forbidden |= left_cols & !(((1u32 << (max_l + 1)) - 1) as u16);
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

/// 最終行の高速ビットカウント（境界正規化後の right_cols / left_cols で 100% 厳密）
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

/// 2 層構造専用の残り 2 行一括回収:
/// 親状態ごとに Kogge-Stone 伝播を 1 回だけ実行し、extra_forb = col1 & p_mask（最大 4 グループ）ごとに
/// count_last_row_slice を 1 回だけ呼んで重み合計を掛ける
#[inline(always)]
fn eval_penultimate_two_layer(
    tables: &Tables,
    parent: &ParentState,
    children: &[(u16, u32)],
    modulus: u32,
) -> u32 {
    let mut total = 0u32;
    let mod64 = modulus as u64;
    let all_mask = tables.all_mask;
    let mut base_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut base_l = [(0u16, 0u16); MAX_ACTIVE];
    let mut filt_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut filt_l = [(0u16, 0u16); MAX_ACTIVE];

    for pat in &tables.patterns {
        let Some((base_forbidden, r_len, l_len)) =
            advance_parent_common(parent, pat, &mut base_r, &mut base_l)
        else {
            continue;
        };

        let p_mask = pat.mask;

        // col1 & p_mask は最大 4 通り（p_mask は高々 2 ビット）なので、同じ extra_forb の ways を合算
        let mut grp_forb = [0u16; 4];
        let mut grp_ways = [0u32; 4];
        let mut grp_len = 0usize;

        for &(col1, ways) in children {
            let ef = col1 & p_mask;
            let mut found = false;
            for g in 0..grp_len {
                if grp_forb[g] == ef {
                    grp_ways[g] = add_mod(grp_ways[g], ways, modulus);
                    found = true;
                    break;
                }
            }
            if !found {
                grp_forb[grp_len] = ef;
                grp_ways[grp_len] = ways;
                grp_len += 1;
            }
        }

        for g in 0..grp_len {
            let allowed = all_mask & !(base_forbidden | grp_forb[g]);

            let mut w_r = 0usize;
            for i in 0..r_len {
                let entry = unsafe { *base_r.get_unchecked(i) };
                if (entry.0 & allowed & !entry.1) != 0 {
                    unsafe { *filt_r.get_unchecked_mut(w_r) = entry };
                    w_r += 1;
                }
            }
            for i in 0..pat.add_r_len {
                let entry = pat.add_r[i];
                if (entry.0 & allowed & !entry.1) != 0 {
                    unsafe { *filt_r.get_unchecked_mut(w_r) = entry };
                    w_r += 1;
                }
            }

            let mut w_l = 0usize;
            for i in 0..l_len {
                let entry = unsafe { *base_l.get_unchecked(i) };
                if (entry.0 & allowed & !entry.1) != 0 {
                    unsafe { *filt_l.get_unchecked_mut(w_l) = entry };
                    w_l += 1;
                }
            }
            for i in 0..pat.add_l_len {
                let entry = pat.add_l[i];
                if (entry.0 & allowed & !entry.1) != 0 {
                    unsafe { *filt_l.get_unchecked_mut(w_l) = entry };
                    w_l += 1;
                }
            }

            let cnt = count_last_row_slice(allowed, &filt_r[..w_r], &filt_l[..w_l]);
            let prod = ((grp_ways[g] as u64) * cnt) % mod64;
            total = add_mod(total, prod as u32, modulus);
        }
    }

    total
}

/// 単一 FullState 用の残り 2 行評価（rem >= 3 回収の末端用）
#[inline(always)]
fn eval_penultimate_full(tables: &Tables, state: &FullState, modulus: u32) -> u32 {
    let parent = ParentState {
        forbidden: state.forbidden,
        r_len: state.r_len,
        l_len: state.l_len,
        r_list: state.r_list,
        l_list: state.l_list,
    };
    let one = [(state.col1, 1u32)];
    eval_penultimate_two_layer(tables, &parent, &one, modulus)
}

/// 残り rem_rows 行を共有キャッシュ付き DFS でカウントする（rem >= 3 回収用）
fn eval_rem_cached(
    tables: &Tables,
    rem_rows: usize,
    state: &FullState,
    cache_rem_mask: u32,
    cache: &SharedCache,
    stats: &mut LocalCacheStats,
    modulus: u32,
) -> u32 {
    if cache.len > 0 && ((cache_rem_mask & (1u32 << rem_rows)) != 0) {
        let (pkey, use_rev, is_self_sym) = build_parent_key(
            tables,
            state.forbidden,
            &state.r_list[..state.r_len as usize],
            &state.l_list[..state.l_len as usize],
            &[],
            &[],
        );
        let (allowed, r_len, l_len) = unpack_parent_meta(pkey.meta);
        let mut c1 = state.col1 & (tables.all_mask & !state.forbidden);
        if use_rev {
            c1 = unsafe { *tables.rev_mask.get_unchecked(c1 as usize) };
        } else if is_self_sym {
            let rc = unsafe { *tables.rev_mask.get_unchecked(c1 as usize) };
            if rc < c1 {
                c1 = rc;
            }
        }
        let cache_meta = pack_full_cache_meta(c1, allowed, r_len, l_len, rem_rows);
        let hash = pkey.hash
            ^ (c1 as u64).wrapping_mul(0x517cc1b727220a95)
            ^ (rem_rows as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        if let Some(val) = cache.lookup(cache_meta, &pkey.data, pkey.words, hash) {
            stats.hits += 1;
            return val;
        }
        stats.misses += 1;
        let val = eval_rem_body(tables, rem_rows, state, cache_rem_mask, cache, stats, modulus);
        cache.store(cache_meta, rem_rows, &pkey.data, pkey.words, hash, val);
        return val;
    }

    eval_rem_body(tables, rem_rows, state, cache_rem_mask, cache, stats, modulus)
}

#[inline(always)]
fn eval_rem_body(
    tables: &Tables,
    rem_rows: usize,
    state: &FullState,
    cache_rem_mask: u32,
    cache: &SharedCache,
    stats: &mut LocalCacheStats,
    modulus: u32,
) -> u32 {
    if rem_rows == 1 {
        let allowed = tables.all_mask & !state.forbidden;
        let cnt = count_last_row_slice(
            allowed,
            &state.r_list[..state.r_len as usize],
            &state.l_list[..state.l_len as usize],
        );
        return (cnt % (modulus as u64)) as u32;
    }
    if rem_rows == 2 {
        return eval_penultimate_full(tables, state, modulus);
    }

    let mut total = 0u32;
    let mut ns = FullState::empty();
    for pat_idx in 0..tables.patterns.len() {
        if advance_full_state(tables, state, pat_idx, &mut ns) {
            let sub = eval_rem_cached(tables, rem_rows - 1, &ns, cache_rem_mask, cache, stats, modulus);
            total = add_mod(total, sub, modulus);
        }
    }
    total
}

/// 1 親状態 + その子リスト（row 1 / row 2 分割用）
#[derive(Clone)]
struct ParentWithChildren {
    key: ParentKey,
    children: Vec<(u16, u32)>,
}

/// 初期行（row 1）の正規化済み親状態一覧を生成
fn build_row1_parents(tables: &Tables, modulus: u32) -> Vec<ParentWithChildren> {
    let init = ParentState::empty();
    let mut map = TwoLayerMap::new(128, 128 * 2);
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];

    for pat in &tables.patterns {
        if let Some((base_forb, r_len, l_len)) =
            advance_parent_common(&init, pat, &mut tmp_r, &mut tmp_l)
        {
            let (pkey, use_rev, is_self_sym) = build_parent_key(
                tables,
                base_forb,
                &tmp_r[..r_len],
                &tmp_l[..l_len],
                &pat.add_r[..pat.add_r_len],
                &pat.add_l[..pat.add_l_len],
            );
            let allowed = tables.all_mask & !base_forb;
            let mut c1 = pat.mask & allowed;
            if use_rev {
                c1 = tables.rev_mask[c1 as usize];
            } else if is_self_sym {
                c1 = c1.min(tables.rev_mask[c1 as usize]);
            }
            map.add_child(&pkey, c1, 1, modulus);
        }
    }

    extract_parents_from_map(&map)
}

fn extract_parents_from_map(map: &TwoLayerMap) -> Vec<ParentWithChildren> {
    let mut list = Vec::with_capacity(map.parent_len);
    for p in &map.parents {
        if !p.is_used() {
            continue;
        }
        let raw = p.raw_meta();
        let (_, r_len, l_len) = unpack_parent_meta(raw);
        let words = packed_words17(r_len + l_len);
        let hash = hash_parent(raw, &p.data, words);
        let mut children = Vec::new();
        let mut cur = p.child_head;
        while cur != u32::MAX {
            let ci = cur as usize;
            children.push((map.child_col1[ci], map.child_ways[ci]));
            cur = map.child_next[ci];
        }
        list.push(ParentWithChildren {
            key: ParentKey {
                meta: raw,
                words,
                data: p.data,
                hash,
            },
            children,
        });
    }
    list.sort_by_key(|p| {
        let min_pop = p
            .children
            .iter()
            .map(|&(c, _)| c.count_ones())
            .min()
            .unwrap_or(0);
        let (allowed, _, _) = unpack_parent_meta(p.key.meta);
        (min_pop, std::cmp::Reverse(allowed.count_ones()), p.key.meta)
    });
    list
}

/// 親状態群から 1 行進めて次行の親状態一覧を生成（--split-row2 用）
fn advance_parents_one_row(
    tables: &Tables,
    parents: &[ParentWithChildren],
    modulus: u32,
) -> Vec<ParentWithChildren> {
    let init_cap = (parents.len() * 64).max(128);
    let mut map = TwoLayerMap::new(init_cap, init_cap * 2);
    let mut st = ParentState::empty();
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];

    for p in parents {
        let dummy = ParentEntry {
            meta: p.key.meta | PARENT_USED_BIT,
            child_head: u32::MAX,
            _pad: 0,
            data: p.key.data,
        };
        dummy.unpack_to_parent_state(tables.all_mask, &mut st);

        for pat in &tables.patterns {
            let Some((base_forb, r_len, l_len)) =
                advance_parent_common(&st, pat, &mut tmp_r, &mut tmp_l)
            else {
                continue;
            };
            let p_mask = pat.mask;
            let mut grp_forb = [0u16; 4];
            let mut grp_len = 0usize;
            for &(col1, _) in &p.children {
                let ef = col1 & p_mask;
                if !grp_forb[..grp_len].contains(&ef) {
                    grp_forb[grp_len] = ef;
                    grp_len += 1;
                }
            }
            for g in 0..grp_len {
                let ef = grp_forb[g];
                let nf = base_forb | ef;
                let allowed = tables.all_mask & !nf;
                let (pkey, use_rev, is_self_sym) = build_parent_key(
                    tables,
                    nf,
                    &tmp_r[..r_len],
                    &tmp_l[..l_len],
                    &pat.add_r[..pat.add_r_len],
                    &pat.add_l[..pat.add_l_len],
                );
                for &(col1, ways) in &p.children {
                    if (col1 & p_mask) == ef {
                        let mut nc1 = (col1 | p_mask) & allowed;
                        if use_rev {
                            nc1 = tables.rev_mask[nc1 as usize];
                        } else if is_self_sym {
                            nc1 = nc1.min(tables.rev_mask[nc1 as usize]);
                        }
                        map.add_child(&pkey, nc1, ways, modulus);
                    }
                }
            }
        }
    }
    extract_parents_from_map(&map)
}

struct DpResult {
    count: u128,
    peak_bytes: usize,
    peak_parents: usize,
    peak_children: usize,
    stop_row: usize,
    rem_rows: usize,
    cache_hits: u64,
    cache_misses: u64,
}

/// 2 層フロンティア DP 本体（親キー＋子アリーナ SoA、rows 行 × cols 列、mod `modulus`）
fn solve_group_from_row(
    tables: &Tables,
    rows: usize,
    start_row: usize,
    group_parents: &[ParentWithChildren],
    max_dp_parents: usize,
    cache_gb: usize,
    external_cache: Option<&SharedCache>,
    verbose: bool,
    dp_only: bool,
    modulus: u32,
) -> DpResult {
    let ext_cache_bytes = external_cache.map_or(0, |c| c.bytes());
    let mut current_shards: Vec<TwoLayerMap> =
        (0..NUM_SHARDS).map(|_| TwoLayerMap::new(0, 0)).collect();

    let mut cur_parents = 0usize;
    let mut cur_children = 0usize;
    for p in group_parents {
        let dst = (p.key.hash >> SHARD_SHIFT) as usize;
        current_shards[dst].add_children_batch(&p.key, &p.children, modulus);
        cur_parents += 1;
        cur_children += p.children.len();
    }

    let mut peak_parents = cur_parents;
    let mut peak_children = cur_children;
    let mut peak_bytes = ext_cache_bytes;

    let mut row = start_row;
    while row + 2 < rows && cur_parents <= max_dp_parents {
        let step_start = Instant::now();

        let est_parents = ((cur_parents * 3) / 2 / NUM_SHARDS).clamp(64, 1 << 20);
        let est_children = ((cur_children * 3) / 2 / NUM_SHARDS).clamp(128, 1 << 22);
        let next_shards: Vec<Mutex<TwoLayerMap>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(TwoLayerMap::new(est_parents, est_children)))
            .collect();

        let input_slots: Vec<Mutex<Option<TwoLayerMap>>> = current_shards
            .into_iter()
            .map(|m| Mutex::new(Some(m)))
            .collect();
        let next_in_shard = AtomicUsize::new(0);

        rayon::broadcast(|_| {
            struct ShardBatch {
                parents: Vec<(ParentKey, u32, u32)>,
                children: Vec<(u16, u32)>,
            }

            let mut st = ParentState::empty();
            let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
            let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
            let mut child_buf: Vec<(u16, u32)> = Vec::with_capacity(64);

            // 親単位のフラットバッチバッファ（1 回の親ルックアップで複数子を一括合算）
            const BATCH_PARENT_FLUSH: usize = 32;
            let mut local_batches: Vec<ShardBatch> = (0..NUM_SHARDS)
                .map(|_| ShardBatch {
                    parents: Vec::with_capacity(BATCH_PARENT_FLUSH),
                    children: Vec::with_capacity(BATCH_PARENT_FLUSH * 6),
                })
                .collect();

            loop {
                let s_idx = next_in_shard.fetch_add(1, Ordering::Relaxed);
                if s_idx >= NUM_SHARDS {
                    break;
                }
                let map_opt = input_slots[s_idx].lock().unwrap().take();
                let Some(in_map) = map_opt else { continue };

                for p_entry in &in_map.parents {
                    if !p_entry.is_used() {
                        continue;
                    }
                    p_entry.unpack_to_parent_state(tables.all_mask, &mut st);

                    // この親に属する子リストをローカルバッファへ展開
                    child_buf.clear();
                    let mut cur = p_entry.child_head;
                    while cur != u32::MAX {
                        let ci = cur as usize;
                        let col1 = unsafe { *in_map.child_col1.get_unchecked(ci) };
                        let ways = unsafe { *in_map.child_ways.get_unchecked(ci) };
                        child_buf.push((col1, ways));
                        cur = unsafe { *in_map.child_next.get_unchecked(ci) };
                    }

                    for pat in &tables.patterns {
                        // 1. 親共通の可視性チェック + Kogge-Stone 伝播（全子で 1 回だけ！）
                        let Some((base_forb, r_len, l_len)) =
                            advance_parent_common(&st, pat, &mut tmp_r, &mut tmp_l)
                        else {
                            continue;
                        };

                        let p_mask = pat.mask;

                        // 2. extra_forb = col1 & p_mask（最大 4 グループ）に分類
                        let mut grp_forb = [0u16; 4];
                        let mut grp_len = 0usize;
                        for &(col1, _) in &child_buf {
                            let ef = col1 & p_mask;
                            let mut found = false;
                            for g in 0..grp_len {
                                if grp_forb[g] == ef {
                                    found = true;
                                    break;
                                }
                            }
                            if !found {
                                grp_forb[grp_len] = ef;
                                grp_len += 1;
                            }
                        }

                        // 3. 同じ next_forbidden の子同士で build_parent_key を 1 回だけ計算し、親単位でバッチ投入
                        for g in 0..grp_len {
                            let ef = grp_forb[g];
                            let nf = base_forb | ef;
                            let allowed = tables.all_mask & !nf;
                            let (pkey, use_rev, is_self_sym) = build_parent_key(
                                tables,
                                nf,
                                &tmp_r[..r_len],
                                &tmp_l[..l_len],
                                &pat.add_r[..pat.add_r_len],
                                &pat.add_l[..pat.add_l_len],
                            );
                            let dst = (pkey.hash >> SHARD_SHIFT) as usize;
                            let batch = unsafe { local_batches.get_unchecked_mut(dst) };

                            let c_start = batch.children.len() as u32;
                            for &(col1, ways) in &child_buf {
                                if (col1 & p_mask) == ef {
                                    let mut nc1 = (col1 | p_mask) & allowed;
                                    if use_rev {
                                        nc1 = unsafe { *tables.rev_mask.get_unchecked(nc1 as usize) };
                                    } else if is_self_sym {
                                        let rc = unsafe { *tables.rev_mask.get_unchecked(nc1 as usize) };
                                        if rc < nc1 {
                                            nc1 = rc;
                                        }
                                    }
                                    batch.children.push((nc1, ways));
                                }
                            }
                            let c_len = (batch.children.len() as u32) - c_start;
                            batch.parents.push((pkey, c_start, c_len));

                            if batch.parents.len() == BATCH_PARENT_FLUSH {
                                let mut guard = next_shards[dst].lock().unwrap();
                                for &(ref k, cs, cl) in &batch.parents {
                                    let slice = &batch.children[cs as usize..(cs + cl) as usize];
                                    guard.add_children_batch(k, slice, modulus);
                                }
                                batch.parents.clear();
                                batch.children.clear();
                            }
                        }
                    }
                }
            }

            for dst in 0..NUM_SHARDS {
                let batch = &mut local_batches[dst];
                if !batch.parents.is_empty() {
                    let mut guard = next_shards[dst].lock().unwrap();
                    for &(ref k, cs, cl) in &batch.parents {
                        let slice = &batch.children[cs as usize..(cs + cl) as usize];
                        guard.add_children_batch(k, slice, modulus);
                    }
                    batch.parents.clear();
                    batch.children.clear();
                }
            }
        });

        current_shards = next_shards
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        for m in &mut current_shards {
            m.buckets = Vec::new();
            m.buckets.shrink_to_fit();
        }

        cur_parents = current_shards.iter().map(|m| m.parent_len).sum();
        cur_children = current_shards.iter().map(|m| m.child_ways.len()).sum();
        let cur_bytes: usize = current_shards.iter().map(|m| m.bytes()).sum();
        if cur_parents > peak_parents {
            peak_parents = cur_parents;
        }
        if cur_children > peak_children {
            peak_children = cur_children;
        }
        if cur_bytes + ext_cache_bytes > peak_bytes {
            peak_bytes = cur_bytes + ext_cache_bytes;
        }

        let sec = step_start.elapsed().as_secs_f64();
        let mem_mb = (cur_bytes as f64) / (1024.0 * 1024.0);
        if verbose {
            eprintln!(
                "  [DP row {:>2}/{:>2}] parents: {:>10} | children: {:>11} ({:.2}x) | mem: {:>8.1} MB | step: {:>6.2}s",
                row + 1,
                rows,
                cur_parents,
                cur_children,
                (cur_children as f64) / (cur_parents.max(1) as f64),
                mem_mb,
                sec
            );
            let _ = std::io::stderr().flush();
        }

        row += 1;
    }

    let rem_rows = rows - row;
    if dp_only {
        return DpResult {
            count: 0,
            peak_bytes,
            peak_parents,
            peak_children,
            stop_row: row,
            rem_rows,
            cache_hits: 0,
            cache_misses: 0,
        };
    }

    // 残りの行を 16 スレッド並列で回収
    let eval_start = Instant::now();
    let total_hits = AtomicU64::new(0);
    let total_misses = AtomicU64::new(0);

    let count_mod: u32 = if rem_rows == 2 {
        // フル DP 最終回収: 2 層構造のまま各親の 2 行先を一括評価（メモリ追加ほぼゼロ！）
        let next_shard = AtomicUsize::new(0);
        let done_parents = AtomicUsize::new(0);
        let total_sum = Mutex::new(0u32);
        let last_report = Mutex::new(eval_start);

        rayon::broadcast(|_| {
            let mut st = ParentState::empty();
            let mut child_buf: Vec<(u16, u32)> = Vec::with_capacity(64);
            let mut local_sum = 0u32;

            loop {
                let s_idx = next_shard.fetch_add(1, Ordering::Relaxed);
                if s_idx >= NUM_SHARDS {
                    break;
                }
                let shard = &current_shards[s_idx];
                let mut processed_in_shard = 0usize;

                for p_entry in &shard.parents {
                    if !p_entry.is_used() {
                        continue;
                    }
                    p_entry.unpack_to_parent_state(tables.all_mask, &mut st);
                    child_buf.clear();
                    let mut cur = p_entry.child_head;
                    while cur != u32::MAX {
                        let ci = cur as usize;
                        let col1 = unsafe { *shard.child_col1.get_unchecked(ci) };
                        let ways = unsafe { *shard.child_ways.get_unchecked(ci) };
                        child_buf.push((col1, ways));
                        cur = unsafe { *shard.child_next.get_unchecked(ci) };
                    }
                    let sub = eval_penultimate_two_layer(tables, &st, &child_buf, modulus);
                    local_sum = add_mod(local_sum, sub, modulus);
                    processed_in_shard += 1;
                }

                if verbose && processed_in_shard > 0 {
                    let done =
                        done_parents.fetch_add(processed_in_shard, Ordering::Relaxed) + processed_in_shard;
                    if done == cur_parents || (s_idx & 7) == 0 {
                        if let Ok(mut last) = last_report.try_lock() {
                            let now = Instant::now();
                            if done == cur_parents || now.duration_since(*last).as_secs() >= 5 {
                                *last = now;
                                let elapsed = now.duration_since(eval_start).as_secs_f64();
                                let pct = (done as f64) * 100.0 / (cur_parents.max(1) as f64);
                                let eta = if done > 0 && done < cur_parents {
                                    elapsed * ((cur_parents - done) as f64) / (done as f64)
                                } else {
                                    0.0
                                };
                                eprintln!(
                                    "  [Progress rem=2] {:5.1}% ({:>10} / {} parents) | elapsed: {:7.1}s | ETA: {:7.1}s ({:.1}m)",
                                    pct,
                                    done,
                                    cur_parents,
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
            *guard = add_mod(*guard, local_sum, modulus);
        });

        *total_sum.lock().unwrap()
    } else {
        // rem_rows >= 3 のハイブリッド回収（共有キャッシュ付き並列 DFS）
        let cache_rem_mask: u32 = if rem_rows == 3 {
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

        let owned_cache: Option<SharedCache> = if external_cache.is_some() || cache_gb == 0 {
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

        let cur_map_bytes: usize = current_shards.iter().map(|m| m.bytes()).sum();
        if cur_map_bytes + shared_cache.bytes() > peak_bytes {
            peak_bytes = cur_map_bytes + shared_cache.bytes();
        }

        let next_shard = AtomicUsize::new(0);
        let done_parents = AtomicUsize::new(0);
        let total_sum = Mutex::new(0u32);
        let last_report = Mutex::new(eval_start);

        rayon::broadcast(|_| {
            let mut pst = ParentState::empty();
            let mut fst = FullState::empty();
            let mut local_sum = 0u32;
            let mut local_stats = LocalCacheStats::default();
            let mod64 = modulus as u64;

            loop {
                let s_idx = next_shard.fetch_add(1, Ordering::Relaxed);
                if s_idx >= NUM_SHARDS {
                    break;
                }
                let shard = &current_shards[s_idx];
                let mut processed = 0usize;

                for p_entry in &shard.parents {
                    if !p_entry.is_used() {
                        continue;
                    }
                    p_entry.unpack_to_parent_state(tables.all_mask, &mut pst);
                    fst.forbidden = pst.forbidden;
                    fst.r_len = pst.r_len;
                    fst.l_len = pst.l_len;
                    fst.r_list = pst.r_list;
                    fst.l_list = pst.l_list;

                    let mut cur = p_entry.child_head;
                    while cur != u32::MAX {
                        let ci = cur as usize;
                        let col1 = unsafe { *shard.child_col1.get_unchecked(ci) };
                        let ways = unsafe { *shard.child_ways.get_unchecked(ci) };
                        fst.col1 = col1;
                        let cnt = eval_rem_cached(
                            tables,
                            rem_rows,
                            &fst,
                            cache_rem_mask,
                            shared_cache,
                            &mut local_stats,
                            modulus,
                        );
                        let prod = ((ways as u64) * (cnt as u64)) % mod64;
                        local_sum = add_mod(local_sum, prod as u32, modulus);
                        cur = unsafe { *shard.child_next.get_unchecked(ci) };
                    }
                    processed += 1;
                }

                if verbose && processed > 0 {
                    let done = done_parents.fetch_add(processed, Ordering::Relaxed) + processed;
                    if done == cur_parents || (s_idx & 7) == 0 {
                        if let Ok(mut last) = last_report.try_lock() {
                            let now = Instant::now();
                            if done == cur_parents || now.duration_since(*last).as_secs() >= 5 {
                                *last = now;
                                let elapsed = now.duration_since(eval_start).as_secs_f64();
                                let pct = (done as f64) * 100.0 / (cur_parents.max(1) as f64);
                                let eta = if done > 0 && done < cur_parents {
                                    elapsed * ((cur_parents - done) as f64) / (done as f64)
                                } else {
                                    0.0
                                };
                                eprintln!(
                                    "  [Progress rem={}] {:5.1}% ({:>10} / {} parents) | elapsed: {:7.1}s | ETA: {:7.1}s ({:.1}m)",
                                    rem_rows,
                                    pct,
                                    done,
                                    cur_parents,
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
            *guard = add_mod(*guard, local_sum, modulus);
            total_hits.fetch_add(local_stats.hits, Ordering::Relaxed);
            total_misses.fetch_add(local_stats.misses, Ordering::Relaxed);
        });

        *total_sum.lock().unwrap()
    };

    let hits = total_hits.load(Ordering::Relaxed);
    let misses = total_misses.load(Ordering::Relaxed);
    if verbose {
        if hits + misses > 0 {
            let hr = (hits as f64) * 100.0 / ((hits + misses) as f64);
            eprintln!(
                "  [Cache stats] hit: {:.1}% ({} / {}) | eval_time: {:.2}s",
                hr,
                hits,
                hits + misses,
                eval_start.elapsed().as_secs_f64()
            );
        } else {
            eprintln!("  [Eval rem={}] time: {:.2}s", rem_rows, eval_start.elapsed().as_secs_f64());
        }
        let _ = std::io::stderr().flush();
    }

    DpResult {
        count: count_mod as u128,
        peak_bytes,
        peak_parents,
        peak_children,
        stop_row: row,
        rem_rows,
        cache_hits: hits,
        cache_misses: misses,
    }
}

fn solve_frontier_dp(
    rows: usize,
    cols: usize,
    batches: usize,
    only_batch: Option<usize>,
    split_row2: bool,
    sub_batch_size: usize,
    cache_gb: usize,
    dp_only: bool,
    verbose: bool,
    modulus: u32,
) -> DpResult {
    assert!(rows >= 1, "rows must be >= 1");
    let tables = Tables::new(cols);

    if rows == 1 {
        let cnt = count_last_row_slice(tables.all_mask, &[], &[]) % (modulus as u64);
        return DpResult {
            count: cnt as u128,
            peak_bytes: 0,
            peak_parents: 1,
            peak_children: 1,
            stop_row: 0,
            rem_rows: 1,
            cache_hits: 0,
            cache_misses: 0,
        };
    }
    if rows == 2 {
        let init = ParentState::empty();
        return DpResult {
            count: eval_penultimate_two_layer(&tables, &init, &[(0, 1)], modulus) as u128,
            peak_bytes: 0,
            peak_parents: 1,
            peak_children: 1,
            stop_row: 0,
            rem_rows: 2,
            cache_hits: 0,
            cache_misses: 0,
        };
    }

    let row1_parents = build_row1_parents(&tables, modulus);
    let num_groups = batches.clamp(1, row1_parents.len());

    if num_groups == 1 && !split_row2 {
        if verbose {
            let c_cnt: usize = row1_parents.iter().map(|p| p.children.len()).sum();
            eprintln!(
                "  [DP row  1/{:>2}] parents: {:>10} | children: {:>11}",
                rows,
                row1_parents.len(),
                c_cnt
            );
            let _ = std::io::stderr().flush();
        }
        return solve_group_from_row(
            &tables,
            rows,
            1,
            &row1_parents,
            MAX_DP_PARENTS_SINGLE,
            cache_gb,
            None,
            verbose,
            dp_only,
            modulus,
        );
    }

    let mut groups: Vec<Vec<ParentWithChildren>> = (0..num_groups).map(|_| Vec::new()).collect();
    for (idx, p) in row1_parents.into_iter().enumerate() {
        groups[idx % num_groups].push(p);
    }

    const SLOTS_PER_GB: usize = (1024 * 1024 * 1024) / 64;
    let persistent_cache = if dp_only || rows < 11 || cache_gb == 0 {
        None
    } else {
        Some(SharedCache::new(cache_gb * SLOTS_PER_GB))
    };

    let mut total_count = 0u32;
    let mut max_peak_bytes = persistent_cache.as_ref().map_or(0, |c| c.bytes());
    let mut max_peak_parents = 0usize;
    let mut max_peak_children = 0usize;
    let mut min_stop_row = rows;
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
                    "\n=== [Batch {:>2}/{:>2}] row1_parents: {} ===",
                    g_idx + 1,
                    num_groups,
                    group.len()
                );
                let _ = std::io::stderr().flush();
            }
            let res = solve_group_from_row(
                &tables,
                rows,
                1,
                group,
                MAX_DP_PARENTS_BATCHED,
                cache_gb,
                persistent_cache.as_ref(),
                verbose,
                dp_only,
                modulus,
            );
            total_count = add_mod(total_count, res.count as u32, modulus);
            max_peak_bytes = max_peak_bytes.max(res.peak_bytes);
            max_peak_parents = max_peak_parents.max(res.peak_parents);
            max_peak_children = max_peak_children.max(res.peak_children);
            min_stop_row = min_stop_row.min(res.stop_row);
            max_rem_rows = max_rem_rows.max(res.rem_rows);
            total_hits += res.cache_hits;
            total_misses += res.cache_misses;

            if verbose {
                eprintln!(
                    "=== [Batch {:>2}/{:>2} Done] stop_row: {}, rem: {}, batch_time: {:.2}s, total_elapsed: {:.1}s, subtotal(mod {}): {} ===",
                    g_idx + 1,
                    num_groups,
                    res.stop_row,
                    res.rem_rows,
                    g_start.elapsed().as_secs_f64(),
                    overall_start.elapsed().as_secs_f64(),
                    modulus,
                    total_count
                );
                let _ = std::io::stderr().flush();
            }
        } else {
            let row2_parents = advance_parents_one_row(&tables, group, modulus);
            let step = sub_batch_size.max(1);
            let num_subs = (row2_parents.len() + step - 1) / step;
            if verbose {
                eprintln!(
                    "\n=== [Batch {:>2}/{:>2} (split-row2)] row1_parents: {} -> row2_parents: {} ({} subbatches, size={}) ===",
                    g_idx + 1,
                    num_groups,
                    group.len(),
                    row2_parents.len(),
                    num_subs,
                    step
                );
                let _ = std::io::stderr().flush();
            }
            let mut batch_count = 0u32;
            for (s_idx, sub_chunk) in row2_parents.chunks(step).enumerate() {
                let s_start = Instant::now();
                if verbose {
                    eprintln!(
                        "\n--- [Sub {:>4}/{:>4}] starting (row2_parents: {}) ---",
                        s_idx + 1,
                        num_subs,
                        sub_chunk.len()
                    );
                    let _ = std::io::stderr().flush();
                }
                let res = solve_group_from_row(
                    &tables,
                    rows,
                    2,
                    sub_chunk,
                    MAX_DP_PARENTS_ROW2,
                    cache_gb,
                    persistent_cache.as_ref(),
                    verbose,
                    dp_only,
                    modulus,
                );
                batch_count = add_mod(batch_count, res.count as u32, modulus);
                total_count = add_mod(total_count, res.count as u32, modulus);
                max_peak_bytes = max_peak_bytes.max(res.peak_bytes);
                max_peak_parents = max_peak_parents.max(res.peak_parents);
                max_peak_children = max_peak_children.max(res.peak_children);
                min_stop_row = min_stop_row.min(res.stop_row);
                max_rem_rows = max_rem_rows.max(res.rem_rows);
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
                    eprintln!(
                        "  [Sub {:>4}/{:>4} Done] stop_row: {:>2} (rem={}) | parents: {:>9} | peak: {:>5.2} GB | {:>6.2}s | batch_ETA: {:>6.1}s",
                        done_subs,
                        num_subs,
                        res.stop_row,
                        res.rem_rows,
                        res.peak_parents,
                        (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                        s_sec,
                        eta
                    );
                    let _ = std::io::stderr().flush();
                }
            }
            if verbose {
                eprintln!(
                    "=== [Batch {:>2}/{:>2} Done] batch_time: {:.2}s | batch_sum(mod {}): {} ===",
                    g_idx + 1,
                    num_groups,
                    g_start.elapsed().as_secs_f64(),
                    modulus,
                    batch_count
                );
                let _ = std::io::stderr().flush();
            }
        }
    }

    DpResult {
        count: total_count as u128,
        peak_bytes: max_peak_bytes,
        peak_parents: max_peak_parents,
        peak_children: max_peak_children,
        stop_row: min_stop_row,
        rem_rows: max_rem_rows,
        cache_hits: total_hits,
        cache_misses: total_misses,
    }
}

/// 3 つの 31-bit 素数で順に計算し、CRT で厳密な u128 を復元する
fn solve_frontier_dp_crt(
    rows: usize,
    cols: usize,
    batches: usize,
    only_batch: Option<usize>,
    split_row2: bool,
    sub_batch_size: usize,
    cache_gb: usize,
    dp_only: bool,
    verbose: bool,
) -> DpResult {
    if dp_only {
        return solve_frontier_dp(
            rows,
            cols,
            batches,
            only_batch,
            split_row2,
            sub_batch_size,
            cache_gb,
            true,
            verbose,
            CRT_MODS[0],
        );
    }

    let mut rems = [0u32; 3];
    let mut peak_bytes = 0usize;
    let mut peak_parents = 0usize;
    let mut peak_children = 0usize;
    let mut stop_row = rows;
    let mut rem_rows = 0usize;
    let mut cache_hits = 0u64;
    let mut cache_misses = 0u64;

    for (idx, &m) in CRT_MODS.iter().enumerate() {
        if verbose {
            eprintln!("\n>>> [CRT {}/3] mod = {}", idx + 1, m);
            let _ = std::io::stderr().flush();
        }
        let res = solve_frontier_dp(
            rows,
            cols,
            batches,
            only_batch,
            split_row2,
            sub_batch_size,
            cache_gb,
            false,
            verbose,
            m,
        );
        rems[idx] = res.count as u32;
        peak_bytes = peak_bytes.max(res.peak_bytes);
        peak_parents = peak_parents.max(res.peak_parents);
        peak_children = peak_children.max(res.peak_children);
        stop_row = stop_row.min(res.stop_row);
        rem_rows = rem_rows.max(res.rem_rows);
        cache_hits += res.cache_hits;
        cache_misses += res.cache_misses;
    }

    let exact = crt_reconstruct(rems[0], rems[1], rems[2]);
    DpResult {
        count: exact,
        peak_bytes,
        peak_parents,
        peak_children,
        stop_row,
        rem_rows,
        cache_hits,
        cache_misses,
    }
}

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
                .expect("第2引数には 1〜13 の整数（列数）を指定してください");
            i += 1;
        }

        let mut batches = 1usize;
        let mut only_batch: Option<usize> = None;
        let mut split_row2 = false;
        let mut sub_batch_size = 1usize;
        let mut cache_gb = DEFAULT_CACHE_GB;
        let mut dp_only = false;
        let mut single_mod: Option<u32> = None;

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
                "--mod" => {
                    i += 1;
                    let m: u32 = args[i].parse().expect("--mod には 31-bit 正整数を指定してください");
                    assert!(m >= 2 && m <= 2_147_483_647, "--mod は 2..=2147483647 の範囲で指定してください");
                    single_mod = Some(m);
                }
                other => {
                    panic!("不明な引数: {}", other);
                }
            }
            i += 1;
        }

        let start = Instant::now();
        if let Some(m) = single_mod {
            let res = solve_frontier_dp(
                rows,
                cols,
                batches,
                only_batch,
                split_row2,
                sub_batch_size,
                cache_gb,
                dp_only,
                true,
                m,
            );
            let elapsed = start.elapsed();
            println!(
                "{} x {} (batches={}, mod={}): {} (elapsed: {:.4}s, stop_row: {}, rem: {}, peak_parents: {}, peak_children: {}, peak_mem: {:.2} GB)",
                rows,
                cols,
                batches,
                m,
                res.count,
                elapsed.as_secs_f64(),
                res.stop_row,
                res.rem_rows,
                res.peak_parents,
                res.peak_children,
                (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            );
        } else {
            let res = solve_frontier_dp_crt(
                rows,
                cols,
                batches,
                only_batch,
                split_row2,
                sub_batch_size,
                cache_gb,
                dp_only,
                true,
            );
            let elapsed = start.elapsed();
            println!(
                "{} x {} (batches={}, CRT): {} (elapsed: {:.4}s, stop_row: {}, rem: {}, peak_parents: {}, peak_children: {}, peak_mem: {:.2} GB)",
                rows,
                cols,
                batches,
                res.count,
                elapsed.as_secs_f64(),
                res.stop_row,
                res.rem_rows,
                res.peak_parents,
                res.peak_children,
                (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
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
        "OEIS A392418 Two-Layer Frontier DP Verification (threads: {}, parent={}B, child=10B (SoA, CRT))",
        rayon::current_num_threads(),
        std::mem::size_of::<ParentEntry>(),
    );
    println!("{:-<104}", "");
    println!(
        "{:<4} | {:>18} | {:<4} | {:>9} | {:>11} | {:>12} | {:>10}",
        "n", "Computed", "OK?", "Time", "PeakParents", "PeakChildren", "PeakMem"
    );
    println!("{:-<104}", "");

    let mut all_ok = true;
    for &(n, expected) in &known {
        let verbose = n >= 10;
        let start = Instant::now();
        let res = solve_frontier_dp_crt(n, n, 1, None, false, 1, DEFAULT_CACHE_GB, false, verbose);
        let elapsed = start.elapsed();
        let ok = res.count == expected;
        if !ok {
            all_ok = false;
        }
        println!(
            "{:<4} | {:>18} | {:<4} | {:>8.4}s | {:>11} | {:>12} | {:>7.1} MB",
            n,
            res.count,
            if ok { "OK" } else { "NG" },
            elapsed.as_secs_f64(),
            res.peak_parents,
            res.peak_children,
            (res.peak_bytes as f64) / (1024.0 * 1024.0),
        );
    }
    println!("{:-<104}", "");

    if !all_ok {
        eprintln!("Verification FAILED!");
        std::process::exit(1);
    }
    println!("All values (n=1..11) matched 100%!");
}
