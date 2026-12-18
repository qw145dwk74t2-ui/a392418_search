use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::env;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// アクティブな追跡点の最大数（n <= 11 で最大 2*(n-1) <= 20）
const MAX_ACTIVE: usize = 20;

/// キャッシュキーに格納する最大エントリ数（1エントリ=16bit圧縮、24個=48B → 全体ちょうど 64 バイト）
const CACHE_MAX_ENTRIES: usize = 24;

/// meta_seq のビットレイアウト:
///   bit  0..11 : col1 (11 bits)
///   bit 11..22 : allowed (11 bits)
///   bit 22..27 : r_len (5 bits, 0..=24)
///   bit 27..32 : l_len (5 bits, 0..=24)
///   bit 32..36 : rem_rows (4 bits, 0..=11)
///   bit 36     : SEQ_LOCK_BIT (1 = 書き込み中, 0 = 確定)
///   bit 37..64 : 世代カウンタ上位 (27 bits)
const META_MASK: u64 = (1u64 << 36) - 1;
const SEQ_LOCK_BIT: u64 = 1u64 << 36;
const SEQ_INC: u64 = 1u64 << 36;
const SEQ_MASK: u64 = !META_MASK;

#[inline(always)]
fn pack_meta(col1: u16, allowed: u16, r_len: usize, l_len: usize, rem_rows: usize) -> u64 {
    (col1 as u64)
        | ((allowed as u64) << 11)
        | ((r_len as u64) << 22)
        | ((l_len as u64) << 27)
        | ((rem_rows as u64) << 32)
}

#[inline(always)]
fn unpack_rem_rows(meta_seq: u64) -> usize {
    ((meta_seq >> 32) & 0xF) as usize
}

/// r_list エントリ (right_cols, r_mask) を 16bit に可逆圧縮
/// right_cols は連続上位ビット（非ゼロ）なので trailing_zeros() ∈ [1..n-1] (4bit) で一意
#[inline(always)]
fn pack_r_entry(right_cols: u16, r_mask: u16) -> u16 {
    ((right_cols.trailing_zeros() as u16) << 12) | r_mask
}

/// l_list エントリ (left_cols, l_mask) を 16bit に可逆圧縮
/// left_cols は連続下位ビット（非ゼロ）なので (16 - leading_zeros()) ∈ [1..n-1] (4bit) で一意
#[inline(always)]
fn pack_l_entry(left_cols: u16, l_mask: u16) -> u16 {
    (((16 - left_cols.leading_zeros()) as u16) << 12) | l_mask
}

/// 1行に配置できる点のパターン（0個、1個、または2個）
#[derive(Clone, Copy)]
struct RowPattern {
    mask: u16,
    /// 左右対称状態における倍率:
    /// 0 = mask > rev_mask (スキップ), 1 = 自己対称 (sym維持), 2 = mask < rev_mask (2倍して非対称へ)
    sym_mult: u8,
    add_r: [(u16, u16); 2],
    add_r_len: usize,
    add_l: [(u16, u16); 2],
    add_l_len: usize,
}

/// 探索用の事前計算テーブル（u16 ビットマスク、n <= 11 対応）
struct Tables {
    n: usize,
    all_mask: u16,
    mask_stride: usize,
    patterns: Vec<RowPattern>,
    next_r: Vec<u16>,
    next_l: Vec<u16>,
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
        assert!((1..=11).contains(&n), "n must be between 1 and 11");
        let mask_stride = 1usize << n;
        let all_mask: u16 = ((1u32 << n) - 1) as u16;

        let mut rev_mask = vec![0u16; mask_stride];
        for m in 0..mask_stride {
            rev_mask[m] = reverse_mask(m as u16, n);
        }

        let mut patterns = Vec::new();

        // 0個配置
        patterns.push(RowPattern {
            mask: 0,
            sym_mult: 1,
            add_r: [(0, 0); 2],
            add_r_len: 0,
            add_l: [(0, 0); 2],
            add_l_len: 0,
        });

        // 1個配置
        for c in 0..n {
            let mask = 1u16 << c;
            let rev = rev_mask[mask as usize];
            let sym_mult = if mask < rev {
                2
            } else if mask == rev {
                1
            } else {
                0
            };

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

            patterns.push(RowPattern {
                mask,
                sym_mult,
                add_r,
                add_r_len,
                add_l,
                add_l_len,
            });
        }

        // 2個配置 (c1 < c2)
        for c1 in 0..n {
            for c2 in (c1 + 1)..n {
                let mask = (1u16 << c1) | (1u16 << c2);
                let rev = rev_mask[mask as usize];
                let sym_mult = if mask < rev {
                    2
                } else if mask == rev {
                    1
                } else {
                    0
                };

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

                patterns.push(RowPattern {
                    mask,
                    sym_mult,
                    add_r,
                    add_r_len,
                    add_l,
                    add_l_len,
                });
            }
        }

        let num_pats = patterns.len();
        let mut next_r = vec![0u16; num_pats * mask_stride];
        let mut next_l = vec![0u16; num_pats * mask_stride];

        for (p_idx, pat) in patterns.iter().enumerate() {
            let obs = pat.mask;
            let base = p_idx * mask_stride;
            for m_usize in 0..mask_stride {
                let m = m_usize as u16;
                let start = m & !obs;

                let mut nr = 0u16;
                let mut active = false;
                for c in 0..n {
                    let bit = 1u16 << c;
                    if (obs & bit) != 0 {
                        active = false;
                    } else {
                        if (start & bit) != 0 {
                            active = true;
                        }
                        if active {
                            nr |= bit;
                        }
                    }
                }
                next_r[base + m_usize] = nr;

                let mut nl = 0u16;
                let mut active = false;
                for c in (0..n).rev() {
                    let bit = 1u16 << c;
                    if (obs & bit) != 0 {
                        active = false;
                    } else {
                        if (start & bit) != 0 {
                            active = true;
                        }
                        if active {
                            nl |= bit;
                        }
                    }
                }
                next_l[base + m_usize] = nl;
            }
        }

        Self {
            n,
            all_mask,
            mask_stride,
            patterns,
            next_r,
            next_l,
            rev_mask,
        }
    }
}

/// DFS の各行の状態（スタック上に配置、ヒープ確保なし）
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

/// ローカルで構築する正規化済みキャッシュキー
#[derive(Clone, Copy)]
struct CanonicalKey {
    meta: u64,
    rem_rows: usize,
    words: usize,
    data: [u64; 6],
    hash: u64,
}

/// 64バイト（キャッシュライン1本）に収まるロックフリー共有キャッシュスロット（SeqLock方式）
#[repr(C, align(64))]
struct SharedEntry {
    meta_seq: AtomicU64,
    value: AtomicU64,
    data: [AtomicU64; 6],
}

/// 全スレッド共有のロックフリー Direct-Mapped キャッシュ（alloc_zeroed による高速確保）
struct SharedCache {
    ptr: *mut SharedEntry,
    len: usize,
    mask: usize,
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
                mask: 0,
                layout: Layout::new::<SharedEntry>(),
            };
        }
        assert!(slots.is_power_of_two());
        assert_eq!(std::mem::size_of::<SharedEntry>(), 64);
        assert_eq!(std::mem::align_of::<SharedEntry>(), 64);

        let layout = Layout::array::<SharedEntry>(slots).expect("invalid cache layout");
        let ptr = unsafe { alloc_zeroed(layout) as *mut SharedEntry };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self {
            ptr,
            len: slots,
            mask: slots - 1,
            layout,
        }
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<SharedEntry>()
    }

    /// ロックフリー読み込み（Acquire + SeqLock 検証により torn read を 100% 防止）
    #[inline(always)]
    fn lookup(&self, key: &CanonicalKey) -> Option<u64> {
        let idx = (key.hash as usize) & self.mask;
        let slot = unsafe { &*self.ptr.add(idx) };

        let s1 = slot.meta_seq.load(Ordering::Acquire);
        if s1 == 0 || (s1 & SEQ_LOCK_BIT) != 0 || (s1 & META_MASK) != key.meta {
            return None;
        }

        let val = slot.value.load(Ordering::Relaxed);
        let words = key.words;
        for i in 0..words {
            if slot.data[i].load(Ordering::Relaxed) != key.data[i] {
                return None;
            }
        }

        fence(Ordering::Acquire);
        let s2 = slot.meta_seq.load(Ordering::Relaxed);
        if s1 == s2 {
            Some(val)
        } else {
            None
        }
    }

    /// ロックフリー書き込み（CAS 競合時・書き込み中はスピンせず即スキップ、上位層優先置換）
    #[inline(always)]
    fn store(&self, key: &CanonicalKey, val: u64) {
        let idx = (key.hash as usize) & self.mask;
        let slot = unsafe { &*self.ptr.add(idx) };

        let s = slot.meta_seq.load(Ordering::Relaxed);
        if (s & SEQ_LOCK_BIT) != 0 {
            return;
        }
        // Depth-Preferred Replacement: 既存エントリがより上位層（重い計算結果）なら上書きしない
        if s != 0 && unpack_rem_rows(s) > key.rem_rows {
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
        let words = key.words;
        for i in 0..words {
            slot.data[i].store(key.data[i], Ordering::Relaxed);
        }

        let mut next_seq = locked.wrapping_add(SEQ_INC) & SEQ_MASK;
        if next_seq == 0 {
            next_seq = SEQ_INC * 2;
        }
        slot.meta_seq.store(next_seq | key.meta, Ordering::Release);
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

/// キャッシュ設定
#[derive(Clone, Copy)]
struct CacheConfig {
    rem_rows_mask: u32,
    total_slots: usize,
}

impl CacheConfig {
    #[inline(always)]
    fn enabled_for(&self, rem_rows: usize) -> bool {
        self.total_slots > 0 && rem_rows < 32 && ((self.rem_rows_mask & (1u32 << rem_rows)) != 0)
    }
}

#[derive(Default)]
struct LocalStats {
    hits: u64,
    misses: u64,
    overflows: u64,
}

#[derive(Default)]
struct CacheStats {
    hits: AtomicU64,
    misses: AtomicU64,
    overflows: AtomicU64,
}

impl CacheStats {
    fn add(&self, local: &LocalStats) {
        self.hits.fetch_add(local.hits, Ordering::Relaxed);
        self.misses.fetch_add(local.misses, Ordering::Relaxed);
        self.overflows.fetch_add(local.overflows, Ordering::Relaxed);
    }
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
            let (_s1, m1) = arr[j];
            if (m1 & !m2) == 0 {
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

/// State を正規化（不要ビット切り詰め・支配除去・ソート・左右反転の正規化）して CanonicalKey を作る
#[inline(always)]
fn build_canonical_key(tables: &Tables, state: &State, rem_rows: usize) -> Option<CanonicalKey> {
    let allowed = tables.all_mask & !state.forbidden;
    let col1 = state.col1 & allowed;

    let mut r_buf = [(0u16, 0u16); MAX_ACTIVE];
    let mut r_len = 0usize;
    for i in 0..state.r_len as usize {
        let (right_cols, mut r_mask) = unsafe { *state.r_list.get_unchecked(i) };
        let eff = right_cols & allowed;
        if eff != 0 {
            let max_c = 15 - eff.leading_zeros();
            r_mask &= (1u16 << (max_c + 1)) - 1;
            r_buf[r_len] = (right_cols, r_mask);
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
            l_mask &= !((1u16 << min_c) - 1);
            l_buf[l_len] = (left_cols, l_mask);
            l_len += 1;
        }
    }
    l_len = normalize_side_list(&mut l_buf, l_len);

    if r_len + l_len > CACHE_MAX_ENTRIES {
        return None;
    }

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
        let mut rr_buf = [(0u16, 0u16); CACHE_MAX_ENTRIES];
        for i in 0..l_len {
            let (s, m) = l_buf[i];
            rr_buf[i] = (
                unsafe { *rev_tbl.get_unchecked(s as usize) },
                unsafe { *rev_tbl.get_unchecked(m as usize) },
            );
        }
        let mut rl_buf = [(0u16, 0u16); CACHE_MAX_ENTRIES];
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

    let mut entries16 = [0u16; CACHE_MAX_ENTRIES];
    let (final_col1, final_allowed, final_r_len, final_l_len) = if !use_rev {
        for i in 0..r_len {
            entries16[i] = pack_r_entry(r_buf[i].0, r_buf[i].1);
        }
        for i in 0..l_len {
            entries16[r_len + i] = pack_l_entry(l_buf[i].0, l_buf[i].1);
        }
        (col1, allowed, r_len, l_len)
    } else {
        let mut rr_buf = [(0u16, 0u16); CACHE_MAX_ENTRIES];
        for i in 0..l_len {
            let (s, m) = l_buf[i];
            rr_buf[i] = (
                unsafe { *rev_tbl.get_unchecked(s as usize) },
                unsafe { *rev_tbl.get_unchecked(m as usize) },
            );
        }
        let mut rl_buf = [(0u16, 0u16); CACHE_MAX_ENTRIES];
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

    let meta = pack_meta(final_col1, final_allowed, final_r_len, final_l_len, rem_rows);

    const K: u64 = 0x517cc1b727220a95;
    let mut h = meta.wrapping_mul(K);
    for w in 0..words {
        h = (h.rotate_left(5) ^ data[w]).wrapping_mul(K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;

    Some(CanonicalKey {
        meta,
        rem_rows,
        words,
        data,
        hash: h,
    })
}

/// 現在の state に対して行パターン pat_idx を1行進める（呼び出し側の out バッファを使い回す）
#[inline(always)]
fn advance_state(tables: &Tables, state: &State, pat_idx: usize, out: &mut State) -> bool {
    let pat = unsafe { tables.patterns.get_unchecked(pat_idx) };
    let p_mask = pat.mask;

    if (p_mask & state.forbidden) != 0 {
        return false;
    }

    let stride = tables.mask_stride;
    let base = pat_idx * stride;
    let next_r_ptr = unsafe { tables.next_r.as_ptr().add(base) };
    let next_l_ptr = unsafe { tables.next_l.as_ptr().add(base) };

    let mut next_forbidden = state.forbidden | (state.col1 & p_mask);
    let next_col1 = state.col1 | p_mask;

    let mut r_len = 0usize;
    for i in 0..state.r_len as usize {
        let (right_cols, r_mask) = unsafe { *state.r_list.get_unchecked(i) };
        let r_next = unsafe { *next_r_ptr.add(r_mask as usize) };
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
        let l_next = unsafe { *next_l_ptr.add(l_mask as usize) };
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

/// 最終行（row == n - 1）で配置可能なパターン数をビット演算で直接カウントする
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
            let right_inc = right_cols | (right_cols >> 1);
            if (right_inc & c1_bit) != 0 {
                let r_above = r_mask & above_c1_mask;
                if r_above == 0 {
                    valid2 = 0;
                    break;
                }
                let min_c2 = r_above.trailing_zeros();
                valid2 &= !((1u16 << min_c2) - 1);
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
                let left_inc = left_cols | (left_cols << 1);
                let l_ge_c1 = l_mask & ge_c1_mask;
                if l_ge_c1 == 0 {
                    valid2 &= !left_inc;
                } else {
                    let min_l = l_ge_c1.trailing_zeros();
                    valid2 &= !(left_inc & ((1u16 << (min_l + 1)) - 1));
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

/// 最後から2行目（row == n - 2）専用の高速評価関数
#[inline(always)]
fn eval_penultimate_row(tables: &Tables, state: &State) -> u64 {
    let mut total = 0u64;
    let all_mask = tables.all_mask;
    let stride = tables.mask_stride;
    let state_forbidden = state.forbidden;
    let state_col1 = state.col1;
    let state_r_len = state.r_len as usize;
    let state_l_len = state.l_len as usize;

    let mut out_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut out_l = [(0u16, 0u16); MAX_ACTIVE];

    'pat_loop: for (pat_idx, pat) in tables.patterns.iter().enumerate() {
        let p_mask = pat.mask;
        if (p_mask & state_forbidden) != 0 {
            continue;
        }

        let base = pat_idx * stride;
        let next_r_ptr = unsafe { tables.next_r.as_ptr().add(base) };
        let next_l_ptr = unsafe { tables.next_l.as_ptr().add(base) };

        let mut next_forbidden = state_forbidden | (state_col1 & p_mask);

        let mut r_len = 0usize;
        for i in 0..state_r_len {
            let (right_cols, r_mask) = unsafe { *state.r_list.get_unchecked(i) };
            let r_next = unsafe { *next_r_ptr.add(r_mask as usize) };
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
            let l_next = unsafe { *next_l_ptr.add(l_mask as usize) };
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

/// 最終行（row == n - 1）で配置可能なパターン数をカウントする（左右対称状態用）
#[inline(always)]
fn count_last_row_sym(tables: &Tables, state: &State) -> u64 {
    let mut total = 0u64;
    let forbidden = state.forbidden;
    let r_len = state.r_len as usize;
    let l_len = state.l_len as usize;
    let stride = tables.mask_stride;

    'pat_loop: for (pat_idx, pat) in tables.patterns.iter().enumerate() {
        let mult = pat.sym_mult as u64;
        if mult == 0 {
            continue;
        }
        let p_mask = pat.mask;
        if (p_mask & forbidden) != 0 {
            continue;
        }
        if p_mask == 0 {
            total += mult;
            continue;
        }

        let base = pat_idx * stride;
        let next_r_tbl = &tables.next_r[base..base + stride];
        for i in 0..r_len {
            let (right_cols, r_mask) = state.r_list[i];
            let m_right = p_mask & right_cols;
            if m_right != 0 {
                let r_next = next_r_tbl[r_mask as usize];
                let r_reach = r_mask | (r_next << 1);
                if (m_right & !r_reach) != 0 {
                    continue 'pat_loop;
                }
            }
        }

        let next_l_tbl = &tables.next_l[base..base + stride];
        for i in 0..l_len {
            let (left_cols, l_mask) = state.l_list[i];
            let m_left = p_mask & left_cols;
            if m_left != 0 {
                let l_next = next_l_tbl[l_mask as usize];
                let l_reach = l_mask | (l_next >> 1);
                if (m_left & !l_reach) != 0 {
                    continue 'pat_loop;
                }
            }
        }

        total += mult;
    }

    total
}

/// 通常の再帰 DFS（ロックフリー共有キャッシュ対応）
fn dfs(
    tables: &Tables,
    row: usize,
    state: &State,
    cfg: &CacheConfig,
    cache: &SharedCache,
    stats: &mut LocalStats,
) -> u64 {
    let rem_rows = tables.n - row;

    if cfg.enabled_for(rem_rows) {
        if let Some(key) = build_canonical_key(tables, state, rem_rows) {
            if let Some(val) = cache.lookup(&key) {
                stats.hits += 1;
                return val;
            }
            stats.misses += 1;

            let val = dfs_body(tables, row, rem_rows, state, cfg, cache, stats);
            cache.store(&key, val);
            return val;
        } else {
            stats.overflows += 1;
        }
    }

    dfs_body(tables, row, rem_rows, state, cfg, cache, stats)
}

#[inline(always)]
fn dfs_body(
    tables: &Tables,
    row: usize,
    rem_rows: usize,
    state: &State,
    cfg: &CacheConfig,
    cache: &SharedCache,
    stats: &mut LocalStats,
) -> u64 {
    if rem_rows == 2 {
        return eval_penultimate_row(tables, state);
    }
    if rem_rows == 1 {
        let allowed = tables.all_mask & !state.forbidden;
        return count_last_row_slice(
            allowed,
            &state.r_list[..state.r_len as usize],
            &state.l_list[..state.l_len as usize],
        );
    }

    let mut total = 0u64;
    let num_pats = tables.patterns.len();
    let mut next_state = State::empty();
    for pat_idx in 0..num_pats {
        if advance_state(tables, state, pat_idx, &mut next_state) {
            total += dfs(tables, row + 1, &next_state, cfg, cache, stats);
        }
    }
    total
}

/// 左右対称状態からの再帰 DFS
fn dfs_sym(
    tables: &Tables,
    row: usize,
    state: &State,
    cfg: &CacheConfig,
    cache: &SharedCache,
    stats: &mut LocalStats,
) -> u64 {
    if row + 1 == tables.n {
        return count_last_row_sym(tables, state);
    }

    let mut total = 0u64;
    let mut next_state = State::empty();
    for (pat_idx, pat) in tables.patterns.iter().enumerate() {
        let mult = pat.sym_mult;
        if mult == 0 {
            continue;
        }
        if advance_state(tables, state, pat_idx, &mut next_state) {
            if mult == 1 {
                total += dfs_sym(tables, row + 1, &next_state, cfg, cache, stats);
            } else {
                total += 2 * dfs(tables, row + 1, &next_state, cfg, cache, stats);
            }
        }
    }
    total
}

struct SolveResult {
    count: u64,
    hits: u64,
    misses: u64,
    overflows: u64,
    cache_bytes: usize,
}

/// n x n グリッドグラフにおける相互可視集合の総数（OEIS A392418）を計算する
fn solve(n: usize, cfg: CacheConfig, show_progress: bool) -> SolveResult {
    let tables = Tables::new(n);
    let init = State::empty();

    if n == 1 {
        return SolveResult {
            count: count_last_row_sym(&tables, &init),
            hits: 0,
            misses: 0,
            overflows: 0,
            cache_bytes: 0,
        };
    }
    if n == 2 {
        let empty_cache = SharedCache::new(0);
        let mut stats = LocalStats::default();
        return SolveResult {
            count: dfs_sym(
                &tables,
                0,
                &init,
                &CacheConfig {
                    rem_rows_mask: 0,
                    total_slots: 0,
                },
                &empty_cache,
                &mut stats,
            ),
            hits: 0,
            misses: 0,
            overflows: 0,
            cache_bytes: 0,
        };
    }

    let split_depth = 2;
    let mut frontier: Vec<(State, bool, u64)> = vec![(init, true, 1)];
    for _ in 0..split_depth {
        let mut next_frontier = Vec::new();
        let mut ns = State::empty();
        for &(st, is_sym, weight) in &frontier {
            for (pat_idx, pat) in tables.patterns.iter().enumerate() {
                if is_sym {
                    let mult = pat.sym_mult;
                    if mult == 0 {
                        continue;
                    }
                    if advance_state(&tables, &st, pat_idx, &mut ns) {
                        if mult == 1 {
                            next_frontier.push((ns, true, weight));
                        } else {
                            next_frontier.push((ns, false, weight * 2));
                        }
                    }
                } else if advance_state(&tables, &st, pat_idx, &mut ns) {
                    next_frontier.push((ns, false, weight));
                }
            }
        }
        frontier = next_frontier;
    }

    // 進捗 ETA の極端な偏りを防ぐため、決定論的シャッフル（xorshift64）でタスク順を均等化
    // （最重タスクによる終盤の tail latency を避けるため、先頭数個を除いてシャッフル）
    frontier.sort_unstable_by_key(|(st, _, _)| st.col1.count_ones());
    if frontier.len() > 16 {
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in (1..frontier.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = 1 + (rng as usize % i);
            frontier.swap(i, j);
        }
    }

    let eff_cfg = if n < 6 {
        CacheConfig {
            rem_rows_mask: 0,
            total_slots: 0,
        }
    } else {
        cfg
    };

    let shared_cache = SharedCache::new(eff_cfg.total_slots);
    let cache_bytes = shared_cache.bytes();

    let total_tasks = frontier.len();
    let completed = AtomicUsize::new(0);
    let start_time = Instant::now();
    let last_report = Mutex::new(start_time);
    let stats = CacheStats::default();

    if show_progress {
        eprintln!(
            "[n={}] Starting search: {} tasks on {} threads (shared cache: {:.1} GB)",
            n,
            total_tasks,
            rayon::current_num_threads(),
            (cache_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
    }

    let next_idx = AtomicUsize::new(0);
    let total_count = AtomicU64::new(0);

    rayon::broadcast(|_| {
        let mut local_stats = LocalStats::default();
        let mut local_sum = 0u64;

        loop {
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= total_tasks {
                break;
            }
            let (st, is_sym, weight) = frontier[idx];
            let cnt = if is_sym {
                dfs_sym(&tables, split_depth, &st, &eff_cfg, &shared_cache, &mut local_stats)
            } else {
                dfs(&tables, split_depth, &st, &eff_cfg, &shared_cache, &mut local_stats)
            };
            local_sum += cnt * weight;

            if show_progress {
                let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if done == total_tasks || done % 4 == 0 {
                    if let Ok(mut last) = last_report.try_lock() {
                        let now = Instant::now();
                        if done == total_tasks || now.duration_since(*last).as_secs() >= 5 {
                            *last = now;
                            let elapsed = now.duration_since(start_time).as_secs_f64();
                            let pct = (done as f64) * 100.0 / (total_tasks as f64);
                            let eta = if done > 0 && done < total_tasks {
                                elapsed * ((total_tasks - done) as f64) / (done as f64)
                            } else {
                                0.0
                            };
                            eprintln!(
                                "[Progress] {:>4} / {} ({:5.1}%) | elapsed: {:7.1}s | ETA: {:7.1}s ({:.1}m)",
                                done,
                                total_tasks,
                                pct,
                                elapsed,
                                eta,
                                eta / 60.0
                            );
                        }
                    }
                }
            }
        }

        total_count.fetch_add(local_sum, Ordering::Relaxed);
        stats.add(&local_stats);
    });

    SolveResult {
        count: total_count.load(Ordering::Relaxed),
        hits: stats.hits.load(Ordering::Relaxed),
        misses: stats.misses.load(Ordering::Relaxed),
        overflows: stats.overflows.load(Ordering::Relaxed),
        cache_bytes,
    }
}

fn default_config_for(n: usize) -> CacheConfig {
    let rem_rows_mask = (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7);
    let total_slots = if n <= 7 {
        1usize << 20 // 64 MB
    } else if n == 8 {
        1usize << 26 // 4 GB
    } else if n == 9 {
        1usize << 27 // 8 GB
    } else {
        1usize << 28 // 16 GB (268,435,456 slots * 64B)
    };
    CacheConfig {
        rem_rows_mask,
        total_slots,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() >= 2 && args[1] == "--bench-shared" {
        let expected_n8: u64 = 15185299528;
        let expected_n9: u64 = 1237368692173;

        println!(
            "=== Lock-Free Shared Cache Benchmark (threads: {}, entry={}B) ===",
            rayon::current_num_threads(),
            std::mem::size_of::<SharedEntry>()
        );

        let tests: [(usize, u64, &str, CacheConfig); 4] = [
            (
                8,
                expected_n8,
                "n=8  k=2..5 (4GB shared)",
                CacheConfig {
                    rem_rows_mask: (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5),
                    total_slots: 1usize << 26,
                },
            ),
            (
                9,
                expected_n9,
                "n=9  k=2..5 (8GB shared)",
                CacheConfig {
                    rem_rows_mask: (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5),
                    total_slots: 1usize << 27,
                },
            ),
            (
                9,
                expected_n9,
                "n=9  k=2..5 (16GB shared)",
                CacheConfig {
                    rem_rows_mask: (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5),
                    total_slots: 1usize << 28,
                },
            ),
            (
                9,
                expected_n9,
                "n=9  k=2..6 (16GB shared)",
                CacheConfig {
                    rem_rows_mask: (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6),
                    total_slots: 1usize << 28,
                },
            ),
        ];

        for &(n, expected, label, cfg) in &tests {
            let start = Instant::now();
            let res = solve(n, cfg, false);
            let elapsed = start.elapsed();
            let ok = res.count == expected;
            let total = res.hits + res.misses;
            let hit_rate = if total > 0 {
                (res.hits as f64) * 100.0 / (total as f64)
            } else {
                0.0
            };
            println!(
                "{:<26} | {:<4} | {:>7.2}s | hit: {:5.1}% ({:>10} / {:>10}) | ovf: {:>9} | mem: {:>5.1} GB",
                label,
                if ok { "OK" } else { "NG" },
                elapsed.as_secs_f64(),
                hit_rate,
                res.hits,
                total,
                res.overflows,
                (res.cache_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
            );
            if !ok {
                eprintln!("MISMATCH on n={}: got {}, expected {}", n, res.count, expected);
                std::process::exit(1);
            }
        }
        return;
    }

    if args.len() >= 2 {
        let n: usize = args[1]
            .parse()
            .expect("引数には 1〜11 の整数（または --bench-shared）を指定してください");
        let cfg = default_config_for(n);
        let start = Instant::now();
        let res = solve(n, cfg, true);
        let elapsed = start.elapsed();
        let total = res.hits + res.misses;
        let hit_rate = if total > 0 {
            (res.hits as f64) * 100.0 / (total as f64)
        } else {
            0.0
        };
        println!(
            "n = {}: {} (elapsed: {:.4}s, hit: {:.1}% [{}/{}], ovf: {}, mem: {:.2} GB)",
            n,
            res.count,
            elapsed.as_secs_f64(),
            hit_rate,
            res.hits,
            total,
            res.overflows,
            (res.cache_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
        return;
    }

    let known: [(usize, u64); 9] = [
        (1, 2),
        (2, 15),
        (3, 190),
        (4, 3771),
        (5, 109812),
        (6, 4387638),
        (7, 229485587),
        (8, 15185299528),
        (9, 1237368692173),
    ];

    println!(
        "OEIS A392418 verification (Lock-Free Shared Cache, threads: {})",
        rayon::current_num_threads()
    );
    println!("{:-<88}", "");
    println!(
        "{:<4} | {:>14} | {:<4} | {:>9} | {:>7} | {:>11} | {:>9} | {:>7}",
        "n", "Computed", "OK?", "Time", "Hit%", "Hits", "Ovf", "Mem(GB)"
    );
    println!("{:-<88}", "");

    let mut all_ok = true;
    for &(n, expected) in &known {
        let cfg = default_config_for(n);
        let start = Instant::now();
        let res = solve(n, cfg, false);
        let elapsed = start.elapsed();
        let ok = res.count == expected;
        if !ok {
            all_ok = false;
        }
        let total = res.hits + res.misses;
        let hit_rate = if total > 0 {
            (res.hits as f64) * 100.0 / (total as f64)
        } else {
            0.0
        };
        println!(
            "{:<4} | {:>14} | {:<4} | {:>8.4}s | {:>6.1}% | {:>11} | {:>9} | {:>7.2}",
            n,
            res.count,
            if ok { "OK" } else { "NG" },
            elapsed.as_secs_f64(),
            hit_rate,
            res.hits,
            res.overflows,
            (res.cache_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
    }
    println!("{:-<88}", "");

    if !all_ok {
        eprintln!("Verification FAILED!");
        std::process::exit(1);
    }
    println!("All values (n=1..9) matched 100%!");
}
