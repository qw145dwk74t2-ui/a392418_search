use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::env;
use std::io::Write;
use std::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// 対応する最大グリッド幅（u16 ビットマスク + 20-bit エントリパッキングで n <= 16 まで安全）
const MAX_N: usize = 16;

/// アクティブな追跡点の最大数（n <= 16 での一時バッファ用: KEY_MAX_ENTRIES + add 最大 2 + 余裕）
const MAX_ACTIVE: usize = 36;

/// 20-bit 圧縮エントリの最大数（r_list + l_list 最大 33 エントリ）
const KEY_MAX_ENTRIES: usize = 33;

/// 1 リストあたりの 20-bit バイト列最大長（最大 33 エントリ × 2.5B = 83B → 84B アライン）
const LIST_MAX_BYTES: usize = 84;

/// SharedCache（64B スロット）に格納できる最大ワード数（5 words = 40 バイト: 最大 16 エントリ）
const CACHE_MAX_WORDS: usize = 5;
const CACHE_MAX_RAW_BYTES: usize = CACHE_MAX_WORDS * 8;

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

/// 通り数の型抽象化（単一法 `u32` または 1 パス 3 法同時 CRT `[u32; 3]`）
trait Ways: Copy + Send + Sync + 'static {
    type Ctx: Copy + Send + Sync + 'static;

    fn zero() -> Self;
    fn one() -> Self;
    fn add_assign(&mut self, rhs: Self, ctx: Self::Ctx);
    fn mul_u64_add_assign(&mut self, lhs: Self, cnt: u64, ctx: Self::Ctx);
    fn mul_ways_add_assign(&mut self, a: Self, b: Self, ctx: Self::Ctx);
    fn from_count_u64(cnt: u64, ctx: Self::Ctx) -> Self;
    fn to_cache_words(self) -> [u32; 3];
    fn from_cache_words(w: [u32; 3]) -> Self;
    fn finalize_u128(self) -> u128;
}

impl Ways for u32 {
    type Ctx = u32;

    #[inline(always)]
    fn zero() -> Self {
        0
    }

    #[inline(always)]
    fn one() -> Self {
        1
    }

    #[inline(always)]
    fn add_assign(&mut self, rhs: Self, modulus: u32) {
        *self = add_mod(*self, rhs, modulus);
    }

    #[inline(always)]
    fn mul_u64_add_assign(&mut self, lhs: Self, cnt: u64, modulus: u32) {
        let prod = ((lhs as u64) * cnt) % (modulus as u64);
        *self = add_mod(*self, prod as u32, modulus);
    }

    #[inline(always)]
    fn mul_ways_add_assign(&mut self, a: Self, b: Self, modulus: u32) {
        let prod = ((a as u64) * (b as u64)) % (modulus as u64);
        *self = add_mod(*self, prod as u32, modulus);
    }

    #[inline(always)]
    fn from_count_u64(cnt: u64, modulus: u32) -> Self {
        (cnt % (modulus as u64)) as u32
    }

    #[inline(always)]
    fn to_cache_words(self) -> [u32; 3] {
        [self, 0, 0]
    }

    #[inline(always)]
    fn from_cache_words(w: [u32; 3]) -> Self {
        w[0]
    }

    #[inline(always)]
    fn finalize_u128(self) -> u128 {
        self as u128
    }
}

impl Ways for [u32; 3] {
    type Ctx = ();

    #[inline(always)]
    fn zero() -> Self {
        [0, 0, 0]
    }

    #[inline(always)]
    fn one() -> Self {
        [1, 1, 1]
    }

    #[inline(always)]
    fn add_assign(&mut self, rhs: Self, _ctx: ()) {
        self[0] = add_mod(self[0], rhs[0], CRT_MODS[0]);
        self[1] = add_mod(self[1], rhs[1], CRT_MODS[1]);
        self[2] = add_mod(self[2], rhs[2], CRT_MODS[2]);
    }

    #[inline(always)]
    fn mul_u64_add_assign(&mut self, lhs: Self, cnt: u64, _ctx: ()) {
        let p0 = ((lhs[0] as u64) * cnt) % (CRT_MODS[0] as u64);
        let p1 = ((lhs[1] as u64) * cnt) % (CRT_MODS[1] as u64);
        let p2 = ((lhs[2] as u64) * cnt) % (CRT_MODS[2] as u64);
        self[0] = add_mod(self[0], p0 as u32, CRT_MODS[0]);
        self[1] = add_mod(self[1], p1 as u32, CRT_MODS[1]);
        self[2] = add_mod(self[2], p2 as u32, CRT_MODS[2]);
    }

    #[inline(always)]
    fn mul_ways_add_assign(&mut self, a: Self, b: Self, _ctx: ()) {
        let p0 = ((a[0] as u64) * (b[0] as u64)) % (CRT_MODS[0] as u64);
        let p1 = ((a[1] as u64) * (b[1] as u64)) % (CRT_MODS[1] as u64);
        let p2 = ((a[2] as u64) * (b[2] as u64)) % (CRT_MODS[2] as u64);
        self[0] = add_mod(self[0], p0 as u32, CRT_MODS[0]);
        self[1] = add_mod(self[1], p1 as u32, CRT_MODS[1]);
        self[2] = add_mod(self[2], p2 as u32, CRT_MODS[2]);
    }

    #[inline(always)]
    fn from_count_u64(cnt: u64, _ctx: ()) -> Self {
        [
            (cnt % (CRT_MODS[0] as u64)) as u32,
            (cnt % (CRT_MODS[1] as u64)) as u32,
            (cnt % (CRT_MODS[2] as u64)) as u32,
        ]
    }

    #[inline(always)]
    fn to_cache_words(self) -> [u32; 3] {
        self
    }

    #[inline(always)]
    fn from_cache_words(w: [u32; 3]) -> Self {
        w
    }

    #[inline(always)]
    fn finalize_u128(self) -> u128 {
        crt_reconstruct(self[0], self[1], self[2])
    }
}

/// 共有キャッシュ用 meta_seq ビットレイアウト（n <= 16 対応、StateMap の固定長キーとは完全分離）:
///   bit  0..44 : 基本メタ (allowed 16b + r_len 6b + l_len 6b + col1 16b)
///   bit 44..48 : rem_rows (4 bits, 0..=15)
///   bit 48     : SEQ_LOCK_BIT (1 = 書き込み中, 0 = 確定)
///   bit 49..64 : 世代カウンタ上位 (15 bits)
const CACHE_META_MASK: u64 = (1u64 << 48) - 1;
const SEQ_LOCK_BIT: u64 = 1u64 << 48;
const SEQ_INC: u64 = 1u64 << 48;
const SEQ_MASK: u64 = !CACHE_META_MASK;

#[inline(always)]
fn pack_cache_base_meta(allowed: u16, col1: u16, r_len: usize, l_len: usize) -> u64 {
    (allowed as u64)
        | ((r_len as u64) << 16)
        | ((l_len as u64) << 22)
        | ((col1 as u64) << 28)
}

#[inline(always)]
fn unpack_cache_rem_rows(meta_seq: u64) -> usize {
    ((meta_seq >> 44) & 0xF) as usize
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

/// 探索用の事前計算テーブル（u16 ビットマスク、n <= 16 対応）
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
        assert!((1..=MAX_N).contains(&n), "n must be between 1 and {}", MAX_N);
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
                let init_l = ((1u32 << (c + 1)) - 1) as u16;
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
                    let init_l = (((1u32 << (c2 + 1)) - 1) as u16) & !((1u16 << (c1 + 1)) - 1);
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

/// 展開・DFS 回収用の完全状態（col1 含む）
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

/// 20-bit 圧縮: 上位 4 bit に side_cols の境界位置 (1..=15)、下位 16 bit に到達マスク (0xFFFF)
/// u64 1 ワードに 3 エントリ (60 bit) をワード境界跨ぎなしで格納する
#[inline(always)]
fn pack_r_entry(right_cols: u16, r_mask: u16) -> u32 {
    (right_cols.trailing_zeros() << 16) | (r_mask as u32)
}

#[inline(always)]
fn pack_l_entry(left_cols: u16, l_mask: u16) -> u32 {
    ((16 - left_cols.leading_zeros()) << 16) | (l_mask as u32)
}

#[inline(always)]
fn unpack_r_entry(packed: u32, all_mask: u16) -> (u16, u16) {
    let shift = packed >> 16;
    let right_cols = all_mask & !((1u16 << shift) - 1);
    let r_mask = (packed & 0xFFFF) as u16;
    (right_cols, r_mask)
}

/// 20-bit エントリ列（長さ `len`）のバイト長を計算（2 エントリ = 5B、奇数末尾 = 3B、上位 4 bit = 0）
#[inline(always)]
fn packed_list_bytes20(len: usize) -> usize {
    (len * 5 + 1) >> 1
}

/// 20-bit エントリ列 `entries[0..len]` を 2 エントリ = 5B（奇数末尾 3B, 上位 4 bit = 0）へパックする
#[inline(always)]
fn pack_list_entries20(entries: &[u32], dst: &mut [u8]) -> usize {
    let rem = entries.len();
    let mut i = 0usize;
    let mut o = 0usize;
    while i + 1 < rem {
        let a = entries[i];
        let b = entries[i + 1];
        dst[o] = (a & 0xFF) as u8;
        dst[o + 1] = ((a >> 8) & 0xFF) as u8;
        dst[o + 2] = (((a >> 16) & 0x0F) | ((b & 0x0F) << 4)) as u8;
        dst[o + 3] = ((b >> 4) & 0xFF) as u8;
        dst[o + 4] = ((b >> 12) & 0xFF) as u8;
        i += 2;
        o += 5;
    }
    if i < rem {
        let a = entries[i];
        dst[o] = (a & 0xFF) as u8;
        dst[o + 1] = ((a >> 8) & 0xFF) as u8;
        dst[o + 2] = ((a >> 16) & 0x0F) as u8; // 上位 4 bit は厳密に 0
        o += 3;
    }
    o
}

/// バイト列 `src` から `len` 個の 20-bit エントリを `out[0..len]` へ復元する
#[inline(always)]
fn unpack_list_entries20(src: &[u8], len: usize, out: &mut [u32]) {
    let mut i = 0usize;
    let mut o = 0usize;
    while i + 1 < len {
        let b0 = unsafe { *src.get_unchecked(o) } as u32;
        let b1 = unsafe { *src.get_unchecked(o + 1) } as u32;
        let b2 = unsafe { *src.get_unchecked(o + 2) } as u32;
        let b3 = unsafe { *src.get_unchecked(o + 3) } as u32;
        let b4 = unsafe { *src.get_unchecked(o + 4) } as u32;
        out[i] = b0 | (b1 << 8) | ((b2 & 0x0F) << 16);
        out[i + 1] = (b2 >> 4) | (b3 << 4) | (b4 << 12);
        i += 2;
        o += 5;
    }
    if i < len {
        let b0 = unsafe { *src.get_unchecked(o) } as u32;
        let b1 = unsafe { *src.get_unchecked(o + 1) } as u32;
        let b2 = unsafe { *src.get_unchecked(o + 2) } as u32;
        out[i] = b0 | (b1 << 8) | ((b2 & 0x0F) << 16);
    }
}

/// 固定長チャンクアリーナ（`Vec` 倍々成長の余剰容量・realloc コピーを排除）
/// 1 チャンク = `1 << SHIFT` 要素。アクセスは `i >> SHIFT`, `i & MASK` のビット演算のみ。
struct ChunkedVec<T, const SHIFT: usize> {
    chunks: Vec<Vec<T>>,
    len: usize,
}

impl<T: Copy, const SHIFT: usize> ChunkedVec<T, SHIFT> {
    const CHUNK_SIZE: usize = 1usize << SHIFT;
    const CHUNK_MASK: usize = Self::CHUNK_SIZE - 1;

    #[inline(always)]
    fn new() -> Self {
        Self {
            chunks: Vec::new(),
            len: 0,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn push(&mut self, val: T) {
        let in_chunk = self.len & Self::CHUNK_MASK;
        if in_chunk == 0 {
            self.chunks.push(Vec::with_capacity(Self::CHUNK_SIZE));
        }
        unsafe {
            self.chunks.last_mut().unwrap_unchecked().push(val);
        }
        self.len += 1;
    }

    #[inline(always)]
    fn extend_from_slice(&mut self, slice: &[T]) {
        let len = slice.len();
        if len == 0 {
            return;
        }
        let in_chunk = self.len & Self::CHUNK_MASK;
        if in_chunk == 0 {
            self.chunks.push(Vec::with_capacity(Self::CHUNK_SIZE));
        }
        let avail = Self::CHUNK_SIZE - in_chunk;
        if len <= avail {
            unsafe {
                self.chunks
                    .last_mut()
                    .unwrap_unchecked()
                    .extend_from_slice(slice);
            }
        } else {
            unsafe {
                self.chunks
                    .last_mut()
                    .unwrap_unchecked()
                    .extend_from_slice(&slice[..avail]);
            }
            let mut rest = &slice[avail..];
            while !rest.is_empty() {
                let take = rest.len().min(Self::CHUNK_SIZE);
                let mut v = Vec::with_capacity(Self::CHUNK_SIZE);
                v.extend_from_slice(&rest[..take]);
                self.chunks.push(v);
                rest = &rest[take..];
            }
        }
        self.len += len;
    }

    #[inline(always)]
    fn copy_to(&self, off: usize, dst: &mut [T]) {
        let len = dst.len();
        if len == 0 {
            return;
        }
        let c = off >> SHIFT;
        let o = off & Self::CHUNK_MASK;
        if o + len <= Self::CHUNK_SIZE {
            unsafe {
                dst.copy_from_slice(&self.chunks.get_unchecked(c)[o..o + len]);
            }
        } else {
            let first = Self::CHUNK_SIZE - o;
            unsafe {
                dst[..first].copy_from_slice(&self.chunks.get_unchecked(c)[o..Self::CHUNK_SIZE]);
                dst[first..].copy_from_slice(&self.chunks.get_unchecked(c + 1)[..len - first]);
            }
        }
    }

    #[inline(always)]
    fn eq_slice(&self, off: usize, target: &[T]) -> bool
    where
        T: PartialEq,
    {
        let len = target.len();
        if len == 0 {
            return true;
        }
        let c = off >> SHIFT;
        let o = off & Self::CHUNK_MASK;
        if o + len <= Self::CHUNK_SIZE {
            unsafe { &self.chunks.get_unchecked(c)[o..o + len] == target }
        } else {
            let first = Self::CHUNK_SIZE - o;
            unsafe {
                &self.chunks.get_unchecked(c)[o..Self::CHUNK_SIZE] == &target[..first]
                    && &self.chunks.get_unchecked(c + 1)[..len - first] == &target[first..]
            }
        }
    }

    #[inline(always)]
    unsafe fn get_unchecked(&self, idx: usize) -> T {
        let c = idx >> SHIFT;
        let o = idx & Self::CHUNK_MASK;
        unsafe { *self.chunks.get_unchecked(c).get_unchecked(o) }
    }

    #[inline(always)]
    unsafe fn get_unchecked_mut(&mut self, idx: usize) -> &mut T {
        let c = idx >> SHIFT;
        let o = idx & Self::CHUNK_MASK;
        unsafe { self.chunks.get_unchecked_mut(c).get_unchecked_mut(o) }
    }

    /// 最後の 1 チャンクの余剰容量のみを縮小（O(1) チャンク）
    fn shrink_last(&mut self) {
        if let Some(last) = self.chunks.last_mut() {
            last.shrink_to_fit();
        }
        self.chunks.shrink_to_fit();
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        let inner: usize = self
            .chunks
            .iter()
            .map(|c| c.capacity() * std::mem::size_of::<T>())
            .sum();
        inner + self.chunks.capacity() * std::mem::size_of::<Vec<T>>()
    }
}

/// 状態チャンクシフト（1 チャンク = 4096 状態 / シャード）
const STATE_CHUNK_SHIFT: usize = 12;
/// 辞書エントリメタチャンクシフト（1 チャンク = 1024 要素 / シャード）
const DICT_ITEM_CHUNK_SHIFT: usize = 10;
/// 辞書バイトチャンクシフト（1 チャンク = 16 KB / シャード）
const DICT_BYTE_CHUNK_SHIFT: usize = 14;
/// 辞書のシャード数（256 固定、ID 下位 8 bit がシャード番号）
const DICT_SHARDS: usize = 256;

#[inline(always)]
fn hash_list_bytes(len: u8, bytes: &[u8]) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let mut h = (len as u64).wrapping_mul(K);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h
}

/// 左右共有辞書（r_list ∪ rev(l_list)）の 1 シャード
struct ListDictShard {
    buckets: Vec<u32>,
    mask: usize,
    grow_at: usize,
    lens: ChunkedVec<u8, DICT_ITEM_CHUNK_SHIFT>,
    offsets: ChunkedVec<u32, DICT_ITEM_CHUNK_SHIFT>,
    data: ChunkedVec<u8, DICT_BYTE_CHUNK_SHIFT>,
}

impl ListDictShard {
    fn new(initial_cap: usize) -> Self {
        if initial_cap == 0 {
            return Self {
                buckets: Vec::new(),
                mask: 0,
                grow_at: 0,
                lens: ChunkedVec::new(),
                offsets: ChunkedVec::new(),
                data: ChunkedVec::new(),
            };
        }
        let bucket_cap = ((initial_cap * 3) / 2).next_power_of_two().max(16);
        Self {
            buckets: vec![u32::MAX; bucket_cap],
            mask: bucket_cap - 1,
            grow_at: (bucket_cap * 7) / 10,
            lens: ChunkedVec::new(),
            offsets: ChunkedVec::new(),
            data: ChunkedVec::new(),
        }
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        self.buckets.capacity() * std::mem::size_of::<u32>()
            + self.lens.bytes()
            + self.offsets.bytes()
            + self.data.bytes()
    }

    fn freeze(&mut self) {
        self.buckets = Vec::new();
        self.buckets.shrink_to_fit();
        self.lens.shrink_last();
        self.offsets.shrink_last();
        self.data.shrink_last();
    }

    fn grow(&mut self) {
        let new_cap = if self.buckets.is_empty() {
            64
        } else {
            self.buckets.len() * 2
        };
        let mut new_buckets = vec![u32::MAX; new_cap];
        let new_mask = new_cap - 1;
        let n = self.lens.len();
        let mut tmp = [0u8; LIST_MAX_BYTES];
        for i in 0..n {
            let len = unsafe { self.lens.get_unchecked(i) };
            let off = unsafe { self.offsets.get_unchecked(i) } as usize;
            let blen = packed_list_bytes20(len as usize);
            self.data.copy_to(off, &mut tmp[..blen]);
            let h = hash_list_bytes(len, &tmp[..blen]);
            let mut idx = ((h >> 8) as usize) & new_mask;
            loop {
                if new_buckets[idx] == u32::MAX {
                    new_buckets[idx] = i as u32;
                    break;
                }
                idx = (idx + 1) & new_mask;
            }
        }
        self.buckets = new_buckets;
        self.mask = new_mask;
        self.grow_at = (new_cap * 7) / 10;
    }

    /// 非空リストをインターンし、シャード内 local_idx（0..2^24-1）を返す
    #[inline(always)]
    fn intern_local(&mut self, hash: u64, len: u8, bytes: &[u8]) -> u32 {
        if self.lens.len() >= self.grow_at {
            self.grow();
        }
        let mut idx = ((hash >> 8) as usize) & self.mask;
        loop {
            let b = unsafe { *self.buckets.get_unchecked(idx) };
            if b == u32::MAX {
                let local_idx = self.lens.len();
                assert!(
                    local_idx < ((1usize << 24) - 1),
                    "ListDictShard local_idx overflowed 24-bit"
                );
                let off = self.data.len();
                assert!(
                    off + bytes.len() <= u32::MAX as usize,
                    "ListDictShard data overflowed u32 offset"
                );
                self.data.extend_from_slice(bytes);
                self.lens.push(len);
                self.offsets.push(off as u32);
                unsafe { *self.buckets.get_unchecked_mut(idx) = local_idx as u32 };
                return local_idx as u32;
            }
            let si = b as usize;
            if unsafe { self.lens.get_unchecked(si) } == len {
                let off = unsafe { self.offsets.get_unchecked(si) } as usize;
                if self.data.eq_slice(off, bytes) {
                    return b;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// 構築中の 256 シャード並列・左右共有辞書
struct ListDict {
    shards: Vec<Mutex<ListDictShard>>,
    live_bytes: AtomicUsize,
}

impl ListDict {
    fn new(est_items_per_shard: usize) -> Self {
        let mut init_bytes = 0usize;
        let shards: Vec<Mutex<ListDictShard>> = (0..DICT_SHARDS)
            .map(|_| {
                let s = ListDictShard::new(est_items_per_shard);
                init_bytes += s.bytes();
                Mutex::new(s)
            })
            .collect();
        Self {
            shards,
            live_bytes: AtomicUsize::new(init_bytes),
        }
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        self.live_bytes.load(Ordering::Relaxed)
    }

    /// 非空リストをインターンし、グローバル一意 32-bit ID（0 は空リスト予約）を返す
    #[inline(always)]
    fn intern(&self, hash: u64, len: u8, bytes: &[u8]) -> u32 {
        let shard_idx = (hash & 0xFF) as usize;
        let mut guard = self.shards[shard_idx].lock().unwrap();
        let b_before = guard.bytes();
        let local_idx = guard.intern_local(hash, len, bytes);
        let b_after = guard.bytes();
        drop(guard);
        if b_after > b_before {
            self.live_bytes.fetch_add(b_after - b_before, Ordering::Relaxed);
        }
        ((local_idx + 1) << 8) | (shard_idx as u32)
    }

    fn freeze(self) -> FrozenListDict {
        let mut shards: Vec<ListDictShard> = self
            .shards
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        for s in &mut shards {
            s.freeze();
        }
        FrozenListDict { shards }
    }
}

/// 凍結済み・ロックフリー読み取り専用の左右共有辞書（バケット解放済み）
struct FrozenListDict {
    shards: Vec<ListDictShard>,
}

impl FrozenListDict {
    #[inline(always)]
    fn bytes(&self) -> usize {
        self.shards.iter().map(|s| s.bytes()).sum()
    }

    #[inline(always)]
    fn decode_as_r(&self, id: u32, all_mask: u16, out: &mut [(u16, u16); MAX_ACTIVE]) -> usize {
        if id == 0 {
            return 0;
        }
        let shard_idx = (id & 0xFF) as usize;
        let local_idx = ((id >> 8) - 1) as usize;
        let shard = unsafe { self.shards.get_unchecked(shard_idx) };
        let len = unsafe { shard.lens.get_unchecked(local_idx) } as usize;
        let off = unsafe { shard.offsets.get_unchecked(local_idx) } as usize;
        let blen = packed_list_bytes20(len);
        let mut buf = [0u8; LIST_MAX_BYTES];
        shard.data.copy_to(off, &mut buf[..blen]);
        let mut entries = [0u32; KEY_MAX_ENTRIES];
        unpack_list_entries20(&buf[..blen], len, &mut entries[..len]);
        for i in 0..len {
            out[i] = unpack_r_entry(entries[i], all_mask);
        }
        len
    }

    #[inline(always)]
    fn decode_as_l(
        &self,
        id: u32,
        all_mask: u16,
        rev_tbl: &[u16],
        out: &mut [(u16, u16); MAX_ACTIVE],
    ) -> usize {
        if id == 0 {
            return 0;
        }
        let shard_idx = (id & 0xFF) as usize;
        let local_idx = ((id >> 8) - 1) as usize;
        let shard = unsafe { self.shards.get_unchecked(shard_idx) };
        let len = unsafe { shard.lens.get_unchecked(local_idx) } as usize;
        let off = unsafe { shard.offsets.get_unchecked(local_idx) } as usize;
        let blen = packed_list_bytes20(len);
        let mut buf = [0u8; LIST_MAX_BYTES];
        shard.data.copy_to(off, &mut buf[..blen]);
        let mut entries = [0u32; KEY_MAX_ENTRIES];
        unpack_list_entries20(&buf[..blen], len, &mut entries[..len]);
        for i in 0..len {
            let (s, m) = unpack_r_entry(entries[i], all_mask);
            out[i] = (
                unsafe { *rev_tbl.get_unchecked(s as usize) },
                unsafe { *rev_tbl.get_unchecked(m as usize) },
            );
        }
        len
    }
}

/// ダイレクトマップ型スレッドローカル・インターンキャッシュ（4096 スロット × 96B = 384 KB、L2 キャッシュ常駐）
const LOCAL_INTERN_SLOTS: usize = 4096;
const LOCAL_INTERN_MASK: usize = LOCAL_INTERN_SLOTS - 1;

#[derive(Clone, Copy)]
struct LocalInternSlot {
    hash: u64,
    id: u32,
    len: u8,
    byte_len: u8,
    bytes: [u8; LIST_MAX_BYTES],
}

impl LocalInternSlot {
    const EMPTY: Self = Self {
        hash: 0,
        id: 0,
        len: 0,
        byte_len: 0,
        bytes: [0u8; LIST_MAX_BYTES],
    };
}

struct LocalInternCache {
    slots: Vec<LocalInternSlot>,
}

impl LocalInternCache {
    fn new() -> Self {
        Self {
            slots: vec![LocalInternSlot::EMPTY; LOCAL_INTERN_SLOTS],
        }
    }

    #[inline(always)]
    fn byte_size() -> usize {
        LOCAL_INTERN_SLOTS * std::mem::size_of::<LocalInternSlot>()
    }

    #[inline(always)]
    fn intern(&mut self, dict: &ListDict, len: usize, bytes: &[u8]) -> u32 {
        if len == 0 {
            return 0;
        }
        let len_u8 = len as u8;
        let blen = bytes.len();
        let hash = hash_list_bytes(len_u8, bytes);
        let idx = (hash as usize) & LOCAL_INTERN_MASK;
        let slot = unsafe { self.slots.get_unchecked_mut(idx) };
        if slot.id != 0
            && slot.hash == hash
            && slot.len == len_u8
            && slot.byte_len as usize == blen
            && &slot.bytes[..blen] == bytes
        {
            return slot.id;
        }
        let id = dict.intern(hash, len_u8, bytes);
        slot.hash = hash;
        slot.id = id;
        slot.len = len_u8;
        slot.byte_len = blen as u8;
        slot.bytes[..blen].copy_from_slice(bytes);
        id
    }
}

/// 固定長 12 バイト状態キー（[ac, r_id, l_id]、ac = allowed | (col1 << 16)）
#[derive(Clone, Copy)]
struct StateKey {
    key: [u32; 3],
    hash: u64,
}

#[inline(always)]
fn hash_state_key(key: [u32; 3]) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let a = (key[0] as u64) | ((key[1] as u64) << 32);
    let b = key[2] as u64;
    let mut h = a.wrapping_mul(K);
    h = (h.rotate_left(5) ^ b).wrapping_mul(K);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h
}

/// 完全 1 層・固定長 12B キー SoA 状態マップ（固定長チャンクアリーナ使用）
/// - ハッシュテーブル本体 `buckets` は構築中のみ使用し、層完成後 (`freeze`) に即時解放
/// - 凍結後の状態本体はパディングゼロの固定長 SoA（keys 12B + ways 12B/4B = 24B/16B per state）
struct StateMap<W: Ways> {
    buckets: Vec<u32>,
    mask: usize,
    grow_at: usize,
    keys: ChunkedVec<[u32; 3], STATE_CHUNK_SHIFT>,
    ways: ChunkedVec<W, STATE_CHUNK_SHIFT>,
}

impl<W: Ways> StateMap<W> {
    fn new(initial_state_cap: usize) -> Self {
        if initial_state_cap == 0 {
            return Self {
                buckets: Vec::new(),
                mask: 0,
                grow_at: 0,
                keys: ChunkedVec::new(),
                ways: ChunkedVec::new(),
            };
        }
        let bucket_cap = ((initial_state_cap * 3) / 2).next_power_of_two().max(16);
        Self {
            buckets: vec![u32::MAX; bucket_cap],
            mask: bucket_cap - 1,
            grow_at: (bucket_cap * 7) / 10,
            keys: ChunkedVec::new(),
            ways: ChunkedVec::new(),
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        self.buckets.capacity() * std::mem::size_of::<u32>()
            + self.keys.bytes()
            + self.ways.bytes()
    }

    /// 構築完了後に不要なバケットを即時解放し、残りのチャンクアリーナ末尾のみ縮小する
    fn freeze(&mut self) {
        self.buckets = Vec::new();
        self.buckets.shrink_to_fit();
        self.keys.shrink_last();
        self.ways.shrink_last();
    }

    /// 凍結辞書から 1 状態を展開して FullState へ復元する
    #[inline(always)]
    fn unpack_state(
        &self,
        idx: usize,
        dict: &FrozenListDict,
        tables: &Tables,
        out: &mut FullState,
    ) -> W {
        let [ac, r_id, l_id] = unsafe { self.keys.get_unchecked(idx) };
        let w_val = unsafe { self.ways.get_unchecked(idx) };
        let allowed = (ac & 0xFFFF) as u16;
        let col1 = (ac >> 16) as u16;
        out.forbidden = tables.all_mask & !allowed;
        out.col1 = col1;
        out.r_len = dict.decode_as_r(r_id, tables.all_mask, &mut out.r_list) as u8;
        out.l_len =
            dict.decode_as_l(l_id, tables.all_mask, &tables.rev_mask, &mut out.l_list) as u8;
        w_val
    }

    fn grow(&mut self) {
        let new_cap = if self.buckets.is_empty() {
            64
        } else {
            self.buckets.len() * 2
        };
        let mut new_buckets = vec![u32::MAX; new_cap];
        let new_mask = new_cap - 1;

        let n = self.keys.len();
        for s_idx in 0..n {
            let k = unsafe { self.keys.get_unchecked(s_idx) };
            let h = hash_state_key(k);
            let mut idx = (h as usize) & new_mask;
            loop {
                if new_buckets[idx] == u32::MAX {
                    new_buckets[idx] = s_idx as u32;
                    break;
                }
                idx = (idx + 1) & new_mask;
            }
        }

        self.buckets = new_buckets;
        self.mask = new_mask;
        self.grow_at = (new_cap * 7) / 10;
    }

    /// 固定長 12B 状態キーを検索または作成し、ways を直接合算する
    #[inline(always)]
    fn add_state(&mut self, key: &StateKey, ways: W, ctx: W::Ctx) {
        if self.keys.len() >= self.grow_at {
            self.grow();
        }
        let mut idx = (key.hash as usize) & self.mask;
        let target = key.key;

        loop {
            let b = unsafe { *self.buckets.get_unchecked(idx) };
            if b == u32::MAX {
                let s_idx_usize = self.keys.len();
                assert!(
                    s_idx_usize < u32::MAX as usize,
                    "StateMap::keys overflowed u32 index"
                );
                self.keys.push(target);
                self.ways.push(ways);
                unsafe { *self.buckets.get_unchecked_mut(idx) = s_idx_usize as u32 };
                return;
            }
            let si = b as usize;
            if unsafe { self.keys.get_unchecked(si) } == target {
                unsafe { self.ways.get_unchecked_mut(si).add_assign(ways, ctx) };
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// 64バイト（キャッシュライン1本）のロックフリー共有キャッシュスロット（SeqLock方式、rem >= 3 回収用）
/// meta_seq (8B) + value ([AtomicU32; 3] = 12B) + _pad (4B) + data ([AtomicU64; 5] = 40B) = 64B
#[repr(C, align(64))]
struct SharedEntry {
    meta_seq: AtomicU64,
    value: [AtomicU32; 3],
    _pad: u32,
    data: [AtomicU64; CACHE_MAX_WORDS],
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
    fn lookup<W: Ways>(&self, cache_meta: u64, data: &[u64], words: usize, hash: u64) -> Option<W> {
        let idx = self.slot_index(hash);
        let slot = unsafe { &*self.ptr.add(idx) };

        let s1 = slot.meta_seq.load(Ordering::Acquire);
        if s1 == 0 || (s1 & SEQ_LOCK_BIT) != 0 || (s1 & CACHE_META_MASK) != cache_meta {
            return None;
        }

        let v0 = slot.value[0].load(Ordering::Relaxed);
        let v1 = slot.value[1].load(Ordering::Relaxed);
        let v2 = slot.value[2].load(Ordering::Relaxed);
        for i in 0..words {
            if slot.data[i].load(Ordering::Relaxed) != data[i] {
                return None;
            }
        }

        fence(Ordering::Acquire);
        if s1 == slot.meta_seq.load(Ordering::Relaxed) {
            Some(W::from_cache_words([v0, v1, v2]))
        } else {
            None
        }
    }

    #[inline(always)]
    fn store<W: Ways>(
        &self,
        cache_meta: u64,
        rem_rows: usize,
        data: &[u64],
        words: usize,
        hash: u64,
        val: W,
    ) {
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
        let w = val.to_cache_words();
        slot.value[0].store(w[0], Ordering::Relaxed);
        slot.value[1].store(w[1], Ordering::Relaxed);
        slot.value[2].store(w[2], Ordering::Relaxed);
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

/// 配列を (side_cols 降順, mask 昇順) に挿入ソートする
#[inline(always)]
fn sort_side_list(arr: &mut [(u16, u16)], len: usize) {
    if len <= 1 {
        return;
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
}

/// r_list をソートし、永久光源および未完了監視上端 c_star を考慮した支配関係で重複・冗長エントリを除去する
#[inline(always)]
fn normalize_r_list(
    arr: &mut [(u16, u16)],
    len: usize,
    forbidden: u16,
    allowed: u16,
    col1: u16,
) -> usize {
    if len <= 1 {
        return len;
    }
    sort_side_list(arr, len);

    let mut filters = [0u16; MAX_ACTIVE];
    for i in 0..len {
        let (sb, mb) = arr[i];
        let left = sb.trailing_zeros();
        let sources = mb & forbidden & (((1u32 << left) - 1) as u16);
        let lo_mask = if sources != 0 {
            let f_max = 15 - sources.leading_zeros();
            !(((1u32 << f_max) - 1) as u16)
        } else {
            u16::MAX
        };
        let undone_b = (sb & allowed) & !(mb & col1);
        let hi_mask = if undone_b != 0 {
            let c_star = 15 - undone_b.leading_zeros();
            ((1u32 << (c_star + 1)) - 1) as u16
        } else {
            0
        };
        filters[i] = lo_mask & hi_mask;
    }

    let mut out = 0usize;
    for i in 0..len {
        let (sb, mb) = arr[i];
        let filter_b = filters[i];
        let not_mb = !mb;
        let mut dominated = false;
        for j in 0..out {
            let ma = arr[j].1;
            if ((ma & filter_b) & not_mb) == 0 {
                dominated = true;
                break;
            }
        }
        if !dominated && filter_b != u16::MAX {
            let mut k = i + 1;
            while k < len && arr[k].0 == sb {
                let ma = arr[k].1;
                if ((ma & filter_b) & not_mb) == 0 && ((mb & filters[k]) & !ma) != 0 {
                    dominated = true;
                    break;
                }
                k += 1;
            }
        }
        if !dominated {
            arr[out] = (sb, mb);
            out += 1;
        }
    }
    out
}

/// l_list をソートし、永久光源および未完了監視下端 c_star を考慮した支配関係で重複・冗長エントリを除去する
#[inline(always)]
fn normalize_l_list(
    arr: &mut [(u16, u16)],
    len: usize,
    forbidden: u16,
    allowed: u16,
    col1: u16,
    all_mask: u16,
) -> usize {
    if len <= 1 {
        return len;
    }
    sort_side_list(arr, len);

    let mut filters = [0u16; MAX_ACTIVE];
    for i in 0..len {
        let (sb, mb) = arr[i];
        let right = 15 - sb.leading_zeros();
        let above_right = all_mask & !(((1u32 << (right + 1)) - 1) as u16);
        let sources = mb & forbidden & above_right;
        let hi_mask = if sources != 0 {
            let f_min = sources.trailing_zeros();
            ((1u32 << (f_min + 1)) - 1) as u16
        } else {
            u16::MAX
        };
        let undone_b = (sb & allowed) & !(mb & col1);
        let lo_mask = if undone_b != 0 {
            let c_star = undone_b.trailing_zeros();
            !(((1u32 << c_star) - 1) as u16)
        } else {
            0
        };
        filters[i] = lo_mask & hi_mask;
    }

    let mut out = 0usize;
    for i in 0..len {
        let (sb, mb) = arr[i];
        let filter_b = filters[i];
        let not_mb = !mb;
        let mut dominated = false;
        for j in 0..out {
            let ma = arr[j].1;
            if ((ma & filter_b) & not_mb) == 0 {
                dominated = true;
                break;
            }
        }
        if !dominated && filter_b != u16::MAX {
            let mut k = i + 1;
            while k < len && arr[k].0 == sb {
                let ma = arr[k].1;
                if ((ma & filter_b) & not_mb) == 0 && ((mb & filters[k]) & !ma) != 0 {
                    dominated = true;
                    break;
                }
                k += 1;
            }
        }
        if !dominated {
            arr[out] = (sb, mb);
            out += 1;
        }
    }
    out
}

/// 状態 (forbidden, col1, r_list, l_list) を第 1〜第 3 弾の厳密ルールで収束正規化し、
/// 正規化済みの (allowed, col1, r_len, l_len) を返す（r_buf / l_buf に結果を格納）
#[inline(always)]
fn normalize_state_raw(
    tables: &Tables,
    forbidden_in: u16,
    col1_in: u16,
    r_slice: &[(u16, u16)],
    l_slice: &[(u16, u16)],
    add_r: &[(u16, u16)],
    add_l: &[(u16, u16)],
    r_buf: &mut [(u16, u16); MAX_ACTIVE],
    l_buf: &mut [(u16, u16); MAX_ACTIVE],
) -> (u16, u16, usize, usize) {
    let all_mask = tables.all_mask;
    let mut forbidden = all_mask & forbidden_in;
    let mut allowed = all_mask & !forbidden;
    let mut col1 = col1_in & allowed;

    let mut r_len = 0usize;
    for &e in r_slice.iter().chain(add_r.iter()) {
        r_buf[r_len] = e;
        r_len += 1;
    }

    let mut l_len = 0usize;
    for &e in l_slice.iter().chain(add_l.iter()) {
        l_buf[l_len] = e;
        l_len += 1;
    }

    // 厳密正規化（収束ループ）:
    // 個別エントリ正規化は (forbidden, col1) が変化しない限り 1 パスで冪等のため、
    // dirty_r / dirty_l で変化が起きた側のみ再処理し、収束後に 1 回だけ支配除去を行う。
    let mut dirty_r = r_len > 0;
    let mut dirty_l = l_len > 0;
    while dirty_r || dirty_l {
        if dirty_r {
            let before_forb = forbidden;
            let before_col1 = col1;
            let mut w = 0usize;
            for i in 0..r_len {
                let (right_cols, mut r_mask) = r_buf[i];
                let eff = right_cols & allowed;
                if eff == 0 {
                    continue;
                }

                // 連続 forbidden 伝播 + 1 マス先伝播（Kogge-Stone 4 段）
                let mut p = r_mask & forbidden;
                if p != 0 {
                    let mut g = forbidden;
                    p |= (p << 1) & g;
                    g &= g << 1;
                    p |= (p << 2) & g;
                    g &= g << 2;
                    p |= (p << 4) & g;
                    g &= g << 4;
                    p |= (p << 8) & g;
                    r_mask |= p | ((p << 1) & all_mask);
                }

                // 最右非 forbidden 監視列より右を全クリア
                let c_max = 15 - eff.leading_zeros();
                r_mask &= ((1u32 << (c_max + 1)) - 1) as u16;
                if r_mask == 0 {
                    forbidden |= eff;
                    allowed = all_mask & !forbidden;
                    col1 &= allowed;
                    continue;
                }

                // 到達不能列の forbidden 昇格 & 1 回制限列の col1 強制昇格（ブランチレス一括適用）
                let tz = r_mask.trailing_zeros();
                let dead = ((1u32 << tz) - 1) as u16;
                let one = ((1u32 << (tz + 1)) - 1) as u16;
                forbidden |= eff & dead;
                allowed = all_mask & !forbidden;
                col1 = (col1 | (eff & one)) & allowed;

                // 監視範囲引き締め + 監視完了領域の forbidden クリア
                let undone = (right_cols & allowed) & !(r_mask & col1);
                if undone == 0 {
                    continue;
                }
                let new_left = undone.trailing_zeros();
                let c_star = 15 - undone.leading_zeros();
                let norm_right = all_mask & !(((1u32 << new_left) - 1) as u16);

                let above_c_star = all_mask & !(((1u32 << (c_star + 1)) - 1) as u16);
                r_mask &= !(forbidden & above_c_star);

                // 永久光源（forb && mask == 1）より後ろの mask クリア
                let sources = r_mask & forbidden & (((1u32 << new_left) - 1) as u16);
                if sources != 0 {
                    let f_max = 15 - sources.leading_zeros();
                    r_mask &= !(((1u32 << f_max) - 1) as u16);
                }

                r_buf[w] = (norm_right, r_mask);
                w += 1;
            }
            r_len = w;
            if forbidden != before_forb || col1 != before_col1 {
                dirty_r = r_len > 0;
                dirty_l = l_len > 0;
            } else {
                dirty_r = false;
            }
        }

        if dirty_l {
            let before_forb = forbidden;
            let before_col1 = col1;
            let mut w = 0usize;
            for i in 0..l_len {
                let (left_cols, mut l_mask) = l_buf[i];
                let eff = left_cols & allowed;
                if eff == 0 {
                    continue;
                }

                // 連続 forbidden 伝播 + 1 マス先伝播（Kogge-Stone 4 段）
                let mut p = l_mask & forbidden;
                if p != 0 {
                    let mut g = forbidden;
                    p |= (p >> 1) & g;
                    g &= g >> 1;
                    p |= (p >> 2) & g;
                    g &= g >> 2;
                    p |= (p >> 4) & g;
                    g &= g >> 4;
                    p |= (p >> 8) & g;
                    l_mask |= p | (p >> 1);
                }

                // 最左非 forbidden 監視列より左を全クリア
                let c_min = eff.trailing_zeros();
                l_mask &= !(((1u32 << c_min) - 1) as u16);
                if l_mask == 0 {
                    forbidden |= eff;
                    allowed = all_mask & !forbidden;
                    col1 &= allowed;
                    continue;
                }

                // 到達不能列の forbidden 昇格 & 1 回制限列の col1 強制昇格（ブランチレス一括適用）
                let hi = 15 - l_mask.leading_zeros();
                let dead = !(((1u32 << (hi + 1)) - 1) as u16);
                let one = !(((1u32 << hi) - 1) as u16);
                forbidden |= eff & dead;
                allowed = all_mask & !forbidden;
                col1 = (col1 | (eff & one)) & allowed;

                // 監視範囲引き締め + 監視完了領域の forbidden クリア
                let undone = (left_cols & allowed) & !(l_mask & col1);
                if undone == 0 {
                    continue;
                }
                let c_star = undone.trailing_zeros();
                let new_right = 15 - undone.leading_zeros();
                let norm_left = ((1u32 << (new_right + 1)) - 1) as u16;

                let below_c_star = ((1u32 << c_star) - 1) as u16;
                l_mask &= !(forbidden & below_c_star);

                // 永久光源（forb && mask == 1）より後ろの mask クリア
                let above_right = all_mask & !norm_left;
                let sources = l_mask & forbidden & above_right;
                if sources != 0 {
                    let f_min = sources.trailing_zeros();
                    l_mask &= ((1u32 << (f_min + 1)) - 1) as u16;
                }

                l_buf[w] = (norm_left, l_mask);
                w += 1;
            }
            l_len = w;
            if forbidden != before_forb || col1 != before_col1 {
                dirty_r = r_len > 0;
                dirty_l = l_len > 0;
            } else {
                dirty_l = false;
            }
        }
    }

    // 収束後に 1 回だけ支配関係除去を実施
    r_len = normalize_r_list(r_buf, r_len, forbidden, allowed, col1);
    l_len = normalize_l_list(l_buf, l_len, forbidden, allowed, col1, all_mask);

    assert!(r_len + l_len <= KEY_MAX_ENTRIES);
    (allowed, col1, r_len, l_len)
}

/// DP 用：状態を正規化し、左右共有辞書へインターンした固定長 12B `StateKey` を返す
/// 左右反転正規化は (ac, id_r, id_l) vs (rev_ac, id_l, id_r) の辞書順最小で厳密一意に決定する
#[inline(always)]
fn build_interned_key(
    tables: &Tables,
    dict: &ListDict,
    local_cache: &mut LocalInternCache,
    forbidden_in: u16,
    col1_in: u16,
    r_slice: &[(u16, u16)],
    l_slice: &[(u16, u16)],
    add_r: &[(u16, u16)],
    add_l: &[(u16, u16)],
) -> StateKey {
    let mut r_buf = [(0u16, 0u16); MAX_ACTIVE];
    let mut l_buf = [(0u16, 0u16); MAX_ACTIVE];
    let (allowed, col1, r_len, l_len) = normalize_state_raw(
        tables,
        forbidden_in,
        col1_in,
        r_slice,
        l_slice,
        add_r,
        add_l,
        &mut r_buf,
        &mut l_buf,
    );

    let rev_tbl = &tables.rev_mask;

    let id_r = if r_len == 0 {
        0
    } else {
        let mut entries = [0u32; KEY_MAX_ENTRIES];
        for i in 0..r_len {
            entries[i] = pack_r_entry(r_buf[i].0, r_buf[i].1);
        }
        let mut bytes = [0u8; LIST_MAX_BYTES];
        let blen = pack_list_entries20(&entries[..r_len], &mut bytes);
        local_cache.intern(dict, r_len, &bytes[..blen])
    };

    let id_l = if l_len == 0 {
        0
    } else {
        let mut l_rev = [(0u16, 0u16); KEY_MAX_ENTRIES];
        for i in 0..l_len {
            let (s, m) = l_buf[i];
            l_rev[i] = (
                unsafe { *rev_tbl.get_unchecked(s as usize) },
                unsafe { *rev_tbl.get_unchecked(m as usize) },
            );
        }
        sort_side_list(&mut l_rev, l_len);
        let mut entries = [0u32; KEY_MAX_ENTRIES];
        for i in 0..l_len {
            entries[i] = pack_r_entry(l_rev[i].0, l_rev[i].1);
        }
        let mut bytes = [0u8; LIST_MAX_BYTES];
        let blen = pack_list_entries20(&entries[..l_len], &mut bytes);
        local_cache.intern(dict, l_len, &bytes[..blen])
    };

    let ac = (allowed as u32) | ((col1 as u32) << 16);
    let rev_allowed = unsafe { *rev_tbl.get_unchecked(allowed as usize) };
    let rev_col1 = unsafe { *rev_tbl.get_unchecked(col1 as usize) };
    let rev_ac = (rev_allowed as u32) | ((rev_col1 as u32) << 16);

    let k1 = [ac, id_r, id_l];
    let k2 = [rev_ac, id_l, id_r];
    let key = if k1 <= k2 { k1 } else { k2 };
    let hash = hash_state_key(key);

    StateKey { key, hash }
}

/// SharedCache（rem >= 3 回収）専用：リスト実体キーを生成する
#[inline(always)]
fn build_cache_key(
    tables: &Tables,
    rem_rows: usize,
    forbidden_in: u16,
    col1_in: u16,
    r_slice: &[(u16, u16)],
    l_slice: &[(u16, u16)],
) -> Option<(u64, [u64; CACHE_MAX_WORDS], usize, u64)> {
    let mut r_buf = [(0u16, 0u16); MAX_ACTIVE];
    let mut l_buf = [(0u16, 0u16); MAX_ACTIVE];
    let (allowed, col1, r_len, l_len) = normalize_state_raw(
        tables,
        forbidden_in,
        col1_in,
        r_slice,
        l_slice,
        &[],
        &[],
        &mut r_buf,
        &mut l_buf,
    );

    let total_len = r_len + l_len;
    let raw_len = packed_list_bytes20(total_len);
    if raw_len > CACHE_MAX_RAW_BYTES {
        return None;
    }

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
        sort_side_list(&mut rr_buf, l_len);
        sort_side_list(&mut rl_buf, r_len);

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

    let mut entries = [0u32; KEY_MAX_ENTRIES];
    let (final_allowed, final_r_len, final_l_len) = if !use_rev {
        for i in 0..r_len {
            entries[i] = pack_r_entry(r_buf[i].0, r_buf[i].1);
        }
        for i in 0..l_len {
            entries[r_len + i] = pack_l_entry(l_buf[i].0, l_buf[i].1);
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
        sort_side_list(&mut rr_buf, l_len);
        sort_side_list(&mut rl_buf, r_len);
        for i in 0..l_len {
            entries[i] = pack_r_entry(rr_buf[i].0, rr_buf[i].1);
        }
        for i in 0..r_len {
            entries[l_len + i] = pack_l_entry(rl_buf[i].0, rl_buf[i].1);
        }
        (rev_allowed, l_len, r_len)
    };

    let norm_col1 = if use_rev {
        unsafe { *rev_tbl.get_unchecked(col1 as usize) }
    } else if is_self_sym {
        let rc = unsafe { *rev_tbl.get_unchecked(col1 as usize) };
        col1.min(rc)
    } else {
        col1
    };

    let mut raw = [0u8; CACHE_MAX_RAW_BYTES];
    let blen = pack_list_entries20(&entries[..total_len], &mut raw);
    let cache_words = (blen + 7) / 8;
    let mut cdata = [0u64; CACHE_MAX_WORDS];
    for w in 0..cache_words {
        let o = w * 8;
        cdata[w] = u64::from_le_bytes([
            raw[o],
            raw[o + 1],
            raw[o + 2],
            raw[o + 3],
            raw[o + 4],
            raw[o + 5],
            raw[o + 6],
            raw[o + 7],
        ]);
    }
    let cache_meta =
        pack_cache_base_meta(final_allowed, norm_col1, final_r_len, final_l_len)
            | ((rem_rows as u64) << 44);
    const K: u64 = 0x517cc1b727220a95;
    let mut h = cache_meta.wrapping_mul(K);
    for w in 0..cache_words {
        h = (h.rotate_left(5) ^ cdata[w]).wrapping_mul(K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;

    Some((cache_meta, cdata, cache_words, h))
}

/// 1 層状態の 1 行遷移（可視性チェック + Kogge-Stone 伝播 + 部分的 forbidden 確定）
#[inline(always)]
fn advance_state_common(
    state: &FullState,
    pat: &RowPattern,
    out_r: &mut [(u16, u16); MAX_ACTIVE],
    out_l: &mut [(u16, u16); MAX_ACTIVE],
) -> Option<(u16, usize, usize)> {
    let p_mask = pat.mask;
    if (p_mask & state.forbidden) != 0 {
        return None;
    }

    let mut next_forbidden = state.forbidden | (state.col1 & p_mask);
    let mut r_len = 0usize;
    for i in 0..state.r_len as usize {
        let (right_cols, r_mask) = unsafe { *state.r_list.get_unchecked(i) };
        let r_next = pat.propagate_right(r_mask);
        let r_reach = r_mask | (r_next << 1);
        if (p_mask & right_cols & !r_reach) != 0 {
            return None;
        }
        if r_next == 0 {
            next_forbidden |= right_cols;
        } else {
            next_forbidden |= right_cols & ((1u16 << r_next.trailing_zeros()) - 1);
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
            next_forbidden |= left_cols;
        } else {
            let max_l = 15 - l_next.leading_zeros();
            next_forbidden |= left_cols & !(((1u32 << (max_l + 1)) - 1) as u16);
            unsafe { *out_l.get_unchecked_mut(l_len) = (left_cols, l_next) };
            l_len += 1;
        }
    }

    Some((next_forbidden, r_len, l_len))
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
        valid1 &= !(left_cols & !(((1u32 << (max_l + 1)) - 1) as u16));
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
        let above_c1_mask = !(((1u32 << (c1 + 1)) - 1) as u16);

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
                    valid2 &= !(((1u32 << (min_l + 1)) - 1) as u16);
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

/// 1 層構造専用の残り 2 行一括評価（u64 合計を返してから最後に 1 回だけ mod 乗算する）
#[inline(always)]
fn eval_penultimate_u64(tables: &Tables, state: &FullState) -> u64 {
    let mut total = 0u64;
    let all_mask = tables.all_mask;
    let mut base_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut base_l = [(0u16, 0u16); MAX_ACTIVE];
    let mut filt_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut filt_l = [(0u16, 0u16); MAX_ACTIVE];

    for pat in &tables.patterns {
        let Some((next_forbidden, r_len, l_len)) =
            advance_state_common(state, pat, &mut base_r, &mut base_l)
        else {
            continue;
        };

        let allowed = all_mask & !next_forbidden;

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

        total += count_last_row_slice(allowed, &filt_r[..w_r], &filt_l[..w_l]);
    }

    total
}

/// 残り rem_rows 行を共有キャッシュ付き DFS でカウントする（rem >= 3 回収用）
fn eval_rem_cached<W: Ways>(
    tables: &Tables,
    rem_rows: usize,
    state: &FullState,
    cache_rem_mask: u32,
    cache: &SharedCache,
    stats: &mut LocalCacheStats,
    ctx: W::Ctx,
) -> W {
    if cache.len > 0 && ((cache_rem_mask & (1u32 << rem_rows)) != 0) {
        if let Some((cache_meta, cdata, cache_words, hash)) = build_cache_key(
            tables,
            rem_rows,
            state.forbidden,
            state.col1,
            &state.r_list[..state.r_len as usize],
            &state.l_list[..state.l_len as usize],
        ) {
            if let Some(val) = cache.lookup::<W>(cache_meta, &cdata, cache_words, hash) {
                stats.hits += 1;
                return val;
            }
            stats.misses += 1;
            let val = eval_rem_body::<W>(tables, rem_rows, state, cache_rem_mask, cache, stats, ctx);
            cache.store::<W>(cache_meta, rem_rows, &cdata, cache_words, hash, val);
            return val;
        }
    }

    eval_rem_body::<W>(tables, rem_rows, state, cache_rem_mask, cache, stats, ctx)
}

#[inline(always)]
fn eval_rem_body<W: Ways>(
    tables: &Tables,
    rem_rows: usize,
    state: &FullState,
    cache_rem_mask: u32,
    cache: &SharedCache,
    stats: &mut LocalCacheStats,
    ctx: W::Ctx,
) -> W {
    if rem_rows == 1 {
        let allowed = tables.all_mask & !state.forbidden;
        let cnt = count_last_row_slice(
            allowed,
            &state.r_list[..state.r_len as usize],
            &state.l_list[..state.l_len as usize],
        );
        return W::from_count_u64(cnt, ctx);
    }
    if rem_rows == 2 {
        return W::from_count_u64(eval_penultimate_u64(tables, state), ctx);
    }

    let mut total = W::zero();
    let mut ns = FullState::empty();
    for pat_idx in 0..tables.patterns.len() {
        if advance_full_state(tables, state, pat_idx, &mut ns) {
            let sub = eval_rem_cached::<W>(tables, rem_rows - 1, &ns, cache_rem_mask, cache, stats, ctx);
            total.add_assign(sub, ctx);
        }
    }
    total
}

/// 1 層状態 + 重み（row 1 / row 2 の小状態群分割用）
#[derive(Clone, Copy)]
struct StateWithWays<W: Ways> {
    state: FullState,
    ways: W,
}

/// 初期行（row 1）の正規化済み状態一覧を生成
fn build_row1_states<W: Ways>(tables: &Tables, ctx: W::Ctx) -> Vec<StateWithWays<W>> {
    let init = FullState::empty();
    let dict = ListDict::new(4);
    let mut local_cache = LocalInternCache::new();
    let mut map = StateMap::<W>::new(128);
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];

    for pat in &tables.patterns {
        if let Some((nf, r_len, l_len)) =
            advance_state_common(&init, pat, &mut tmp_r, &mut tmp_l)
        {
            let key = build_interned_key(
                tables,
                &dict,
                &mut local_cache,
                nf,
                pat.mask,
                &tmp_r[..r_len],
                &tmp_l[..l_len],
                &pat.add_r[..pat.add_r_len],
                &pat.add_l[..pat.add_l_len],
            );
            map.add_state(&key, W::one(), ctx);
        }
    }

    let frozen_dict = dict.freeze();
    extract_states_from_map(&map, &frozen_dict, tables)
}

fn extract_states_from_map<W: Ways>(
    map: &StateMap<W>,
    dict: &FrozenListDict,
    tables: &Tables,
) -> Vec<StateWithWays<W>> {
    let n = map.len();
    let mut list = Vec::with_capacity(n);
    for i in 0..n {
        let mut st = FullState::empty();
        let ways = map.unpack_state(i, dict, tables, &mut st);
        list.push(StateWithWays { state: st, ways });
    }
    let all_mask = tables.all_mask;
    list.sort_by_key(|s| {
        let allowed = all_mask & !s.state.forbidden;
        (
            s.state.col1.count_ones(),
            std::cmp::Reverse(allowed.count_ones()),
            allowed,
            s.state.col1,
        )
    });
    list
}

/// 状態群から 1 行進めて次行の状態一覧を生成（--split-row2 用）
fn advance_states_one_row<W: Ways>(
    tables: &Tables,
    states: &[StateWithWays<W>],
    ctx: W::Ctx,
) -> Vec<StateWithWays<W>> {
    let init_cap = (states.len() * 64).max(128);
    let dict = ListDict::new(16);
    let mut local_cache = LocalInternCache::new();
    let mut map = StateMap::<W>::new(init_cap);
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];

    for s in states {
        let st = &s.state;
        for pat in &tables.patterns {
            let Some((nf, r_len, l_len)) =
                advance_state_common(st, pat, &mut tmp_r, &mut tmp_l)
            else {
                continue;
            };
            let key = build_interned_key(
                tables,
                &dict,
                &mut local_cache,
                nf,
                st.col1 | pat.mask,
                &tmp_r[..r_len],
                &tmp_l[..l_len],
                &pat.add_r[..pat.add_r_len],
                &pat.add_l[..pat.add_l_len],
            );
            map.add_state(&key, s.ways, ctx);
        }
    }
    let frozen_dict = dict.freeze();
    extract_states_from_map(&map, &frozen_dict, tables)
}

struct DpResult<W: Ways> {
    count: W,
    peak_bytes: usize,
    transient_peak_bytes: usize,
    peak_states: usize,
    stop_row: usize,
    rem_rows: usize,
    cache_hits: u64,
    cache_misses: u64,
}

/// 1 層 SoA フロンティア DP 本体（rows 行 × cols 列）
fn solve_group_from_row<W: Ways>(
    tables: &Tables,
    rows: usize,
    start_row: usize,
    group_states: &[StateWithWays<W>],
    max_dp_states: usize,
    cache_gb: usize,
    external_cache: Option<&SharedCache>,
    split_at_row: Option<usize>,
    split_chunk: usize,
    verbose: bool,
    dp_only: bool,
    ctx: W::Ctx,
) -> DpResult<W> {
    let dict = ListDict::new(4);
    let mut local_cache = LocalInternCache::new();
    let mut current_shards: Vec<StateMap<W>> =
        (0..NUM_SHARDS).map(|_| StateMap::new(0)).collect();

    let mut cur_states = 0usize;
    for s in group_states {
        let st = &s.state;
        let key = build_interned_key(
            tables,
            &dict,
            &mut local_cache,
            st.forbidden,
            st.col1,
            &st.r_list[..st.r_len as usize],
            &st.l_list[..st.l_len as usize],
            &[],
            &[],
        );
        let dst = (key.hash >> SHARD_SHIFT) as usize;
        current_shards[dst].add_state(&key, s.ways, ctx);
        cur_states += 1;
    }
    for m in &mut current_shards {
        m.freeze();
    }
    let current_dict = dict.freeze();

    run_dp_from_shards(
        tables,
        rows,
        start_row,
        current_shards,
        current_dict,
        cur_states,
        max_dp_states,
        cache_gb,
        external_cache,
        split_at_row,
        split_chunk,
        verbose,
        dp_only,
        ctx,
    )
}

/// 任意の `current_shards` + `current_dict` と `start_row` から 1 層 SoA フロンティア DP および回収を実行する
fn run_dp_from_shards<W: Ways>(
    tables: &Tables,
    rows: usize,
    start_row: usize,
    mut current_shards: Vec<StateMap<W>>,
    mut current_dict: FrozenListDict,
    mut cur_states: usize,
    max_dp_states: usize,
    cache_gb: usize,
    external_cache: Option<&SharedCache>,
    split_at_row: Option<usize>,
    split_chunk: usize,
    verbose: bool,
    dp_only: bool,
    ctx: W::Ctx,
) -> DpResult<W> {
    let ext_cache_bytes = external_cache.map_or(0, |c| c.bytes());
    let init_bytes: usize =
        current_shards.iter().map(|m| m.bytes()).sum::<usize>() + current_dict.bytes();
    let mut peak_states = cur_states;
    let mut peak_bytes = init_bytes + ext_cache_bytes;
    let mut max_transient_bytes = peak_bytes;
    let num_threads = rayon::current_num_threads();

    let mut row = start_row;
    while row + 2 < rows && cur_states <= max_dp_states {
        if split_at_row == Some(row) {
            let split_start = Instant::now();
            let base_bytes: usize =
                current_shards.iter().map(|m| m.bytes()).sum::<usize>() + current_dict.bytes();
            let total_pats = tables.patterns.len();
            let chunk_size = split_chunk.max(1);
            let total_chunks = (total_pats + chunk_size - 1) / chunk_size;
            let mut total_count = W::zero();
            let mut sum_chunk_states = 0usize;
            let mut min_stop_row = rows;
            let mut max_rem_rows = 0usize;
            let mut total_hits = 0u64;
            let mut total_misses = 0u64;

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
                ((cur_states * chunk_size) / total_pats / NUM_SHARDS).clamp(64, 1 << 17);
            let est_pat_dict = (est_pat_states / 4).clamp(16, 1 << 15);

            for (chunk_idx, pat_chunk) in tables.patterns.chunks(chunk_size).enumerate() {
                let chunk_start = Instant::now();
                let pat_start_no = chunk_idx * chunk_size + 1;
                let pat_end_no = pat_start_no + pat_chunk.len() - 1;
                let next_shards: Vec<Mutex<StateMap<W>>> = (0..NUM_SHARDS)
                    .map(|_| Mutex::new(StateMap::new(est_pat_states)))
                    .collect();
                let next_dict = ListDict::new(est_pat_dict);
                let next_in_shard = AtomicUsize::new(0);

                rayon::broadcast(|_| {
                    let mut st = FullState::empty();
                    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
                    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
                    let mut local_cache = LocalInternCache::new();

                    const BATCH_FLUSH: usize = 64;
                    let mut local_batches: Vec<Vec<(StateKey, W)>> = (0..NUM_SHARDS)
                        .map(|_| Vec::with_capacity(BATCH_FLUSH))
                        .collect();

                    loop {
                        let s_idx = next_in_shard.fetch_add(1, Ordering::Relaxed);
                        if s_idx >= NUM_SHARDS {
                            break;
                        }
                        let in_map = &current_shards[s_idx];
                        let n_states = in_map.len();

                        for i in 0..n_states {
                            let ways = in_map.unpack_state(i, &current_dict, tables, &mut st);
                            for pat in pat_chunk {
                                let Some((nf, r_len, l_len)) =
                                    advance_state_common(&st, pat, &mut tmp_r, &mut tmp_l)
                                else {
                                    continue;
                                };
                                let key = build_interned_key(
                                    tables,
                                    &next_dict,
                                    &mut local_cache,
                                    nf,
                                    st.col1 | pat.mask,
                                    &tmp_r[..r_len],
                                    &tmp_l[..l_len],
                                    &pat.add_r[..pat.add_r_len],
                                    &pat.add_l[..pat.add_l_len],
                                );
                                let dst = (key.hash >> SHARD_SHIFT) as usize;
                                let batch = unsafe { local_batches.get_unchecked_mut(dst) };
                                batch.push((key, ways));

                                if batch.len() == BATCH_FLUSH {
                                    let mut guard = next_shards[dst].lock().unwrap();
                                    for &(ref k, w) in batch.iter() {
                                        guard.add_state(k, w, ctx);
                                    }
                                    batch.clear();
                                }
                            }
                        }
                    }

                    for dst in 0..NUM_SHARDS {
                        let batch = &mut local_batches[dst];
                        if !batch.is_empty() {
                            let mut guard = next_shards[dst].lock().unwrap();
                            for &(ref k, w) in batch.iter() {
                                guard.add_state(k, w, ctx);
                            }
                            batch.clear();
                        }
                    }
                });

                let mut pat_shards: Vec<StateMap<W>> = next_shards
                    .into_iter()
                    .map(|m| m.into_inner().unwrap())
                    .collect();
                let pre_pat_bytes: usize =
                    pat_shards.iter().map(|m| m.bytes()).sum::<usize>() + next_dict.bytes();
                for m in &mut pat_shards {
                    m.freeze();
                }
                let pat_dict = next_dict.freeze();

                let chunk_states: usize = pat_shards.iter().map(|m| m.len()).sum();
                sum_chunk_states += chunk_states;
                let split_local_buf_bytes = num_threads
                    * (NUM_SHARDS * 64 * std::mem::size_of::<(StateKey, W)>()
                        + LocalInternCache::byte_size());
                max_transient_bytes = max_transient_bytes.max(
                    base_bytes + pre_pat_bytes + split_local_buf_bytes + ext_cache_bytes,
                );

                if chunk_states == 0 {
                    continue;
                }

                let res = run_dp_from_shards(
                    tables,
                    rows,
                    row + 1,
                    pat_shards,
                    pat_dict,
                    chunk_states,
                    max_dp_states,
                    cache_gb,
                    external_cache,
                    None,
                    1,
                    false,
                    dp_only,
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
                total_hits += res.cache_hits;
                total_misses += res.cache_misses;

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
                cache_hits: total_hits,
                cache_misses: total_misses,
            };
        }

        let step_start = Instant::now();

        let est_states = (cur_states / NUM_SHARDS).clamp(64, 1 << 18);
        let est_dict = (est_states / 5).clamp(16, 1 << 16);
        let next_shards: Vec<Mutex<StateMap<W>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(StateMap::new(est_states)))
            .collect();
        let next_dict = ListDict::new(est_dict);

        const BATCH_FLUSH: usize = 64;
        let local_buf_bytes = num_threads
            * (NUM_SHARDS * BATCH_FLUSH * std::mem::size_of::<(StateKey, W)>()
                + LocalInternCache::byte_size());
        let prev_total_bytes: usize =
            current_shards.iter().map(|m| m.bytes()).sum::<usize>() + current_dict.bytes();
        let next_init_bytes: usize = next_shards.iter().map(|m| m.lock().unwrap().bytes()).sum();
        let live_prev_bytes = AtomicUsize::new(prev_total_bytes);
        let live_next_bytes = AtomicUsize::new(next_init_bytes);
        let step_peak_bytes = AtomicUsize::new(
            prev_total_bytes
                + next_init_bytes
                + next_dict.bytes()
                + local_buf_bytes
                + ext_cache_bytes,
        );

        let input_slots: Vec<Mutex<Option<StateMap<W>>>> = current_shards
            .into_iter()
            .map(|m| Mutex::new(Some(m)))
            .collect();
        let next_in_shard = AtomicUsize::new(0);

        rayon::broadcast(|_| {
            let mut st = FullState::empty();
            let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
            let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
            let mut local_cache = LocalInternCache::new();

            let mut local_batches: Vec<Vec<(StateKey, W)>> = (0..NUM_SHARDS)
                .map(|_| Vec::with_capacity(BATCH_FLUSH))
                .collect();

            loop {
                let s_idx = next_in_shard.fetch_add(1, Ordering::Relaxed);
                if s_idx >= NUM_SHARDS {
                    break;
                }
                let map_opt = input_slots[s_idx].lock().unwrap().take();
                let Some(in_map) = map_opt else { continue };
                let in_map_bytes = in_map.bytes();
                let n_states = in_map.len();

                for i in 0..n_states {
                    let ways = in_map.unpack_state(i, &current_dict, tables, &mut st);

                    for pat in &tables.patterns {
                        let Some((nf, r_len, l_len)) =
                            advance_state_common(&st, pat, &mut tmp_r, &mut tmp_l)
                        else {
                            continue;
                        };
                        let key = build_interned_key(
                            tables,
                            &next_dict,
                            &mut local_cache,
                            nf,
                            st.col1 | pat.mask,
                            &tmp_r[..r_len],
                            &tmp_l[..l_len],
                            &pat.add_r[..pat.add_r_len],
                            &pat.add_l[..pat.add_l_len],
                        );
                        let dst = (key.hash >> SHARD_SHIFT) as usize;
                        let batch = unsafe { local_batches.get_unchecked_mut(dst) };
                        batch.push((key, ways));

                        if batch.len() == BATCH_FLUSH {
                            let mut guard = next_shards[dst].lock().unwrap();
                            let b_before = guard.bytes();
                            for &(ref k, w) in batch.iter() {
                                guard.add_state(k, w, ctx);
                            }
                            let b_after = guard.bytes();
                            drop(guard);
                            if b_after > b_before {
                                let delta = b_after - b_before;
                                let cur_next =
                                    live_next_bytes.fetch_add(delta, Ordering::Relaxed) + delta;
                                let cur_prev = live_prev_bytes.load(Ordering::Relaxed);
                                step_peak_bytes.fetch_max(
                                    cur_prev
                                        + cur_next
                                        + next_dict.bytes()
                                        + local_buf_bytes
                                        + ext_cache_bytes,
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
                    for &(ref k, w) in batch.iter() {
                        guard.add_state(k, w, ctx);
                    }
                    let b_after = guard.bytes();
                    drop(guard);
                    if b_after > b_before {
                        let delta = b_after - b_before;
                        let cur_next = live_next_bytes.fetch_add(delta, Ordering::Relaxed) + delta;
                        let cur_prev = live_prev_bytes.load(Ordering::Relaxed);
                        step_peak_bytes.fetch_max(
                            cur_prev
                                + cur_next
                                + next_dict.bytes()
                                + local_buf_bytes
                                + ext_cache_bytes,
                            Ordering::Relaxed,
                        );
                    }
                    batch.clear();
                }
            }
        });

        drop(current_dict);
        current_shards = next_shards
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        for m in &mut current_shards {
            m.freeze();
        }
        current_dict = next_dict.freeze();

        cur_states = current_shards.iter().map(|m| m.len()).sum();
        let cur_bytes: usize =
            current_shards.iter().map(|m| m.bytes()).sum::<usize>() + current_dict.bytes();
        let trans_peak = step_peak_bytes.load(Ordering::Relaxed);
        if cur_states > peak_states {
            peak_states = cur_states;
        }
        if cur_bytes + ext_cache_bytes > peak_bytes {
            peak_bytes = cur_bytes + ext_cache_bytes;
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
    if dp_only {
        return DpResult {
            count: W::zero(),
            peak_bytes,
            transient_peak_bytes: max_transient_bytes,
            peak_states,
            stop_row: row,
            rem_rows,
            cache_hits: 0,
            cache_misses: 0,
        };
    }

    // 残りの行を並列回収
    let eval_start = Instant::now();
    let total_hits = AtomicU64::new(0);
    let total_misses = AtomicU64::new(0);

    let count_ways: W = if rem_rows == 2 {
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

                for i in 0..n_states {
                    let ways = shard.unpack_state(i, &current_dict, tables, &mut st);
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

        let cur_map_bytes: usize =
            current_shards.iter().map(|m| m.bytes()).sum::<usize>() + current_dict.bytes();
        if cur_map_bytes + shared_cache.bytes() > peak_bytes {
            peak_bytes = cur_map_bytes + shared_cache.bytes();
        }
        if cur_map_bytes + shared_cache.bytes() > max_transient_bytes {
            max_transient_bytes = cur_map_bytes + shared_cache.bytes();
        }

        let eval_slots: Vec<Mutex<Option<StateMap<W>>>> = current_shards
            .into_iter()
            .map(|m| Mutex::new(Some(m)))
            .collect();
        let next_shard = AtomicUsize::new(0);
        let done_states = AtomicUsize::new(0);
        let total_sum = Mutex::new(W::zero());
        let last_report = Mutex::new(eval_start);

        rayon::broadcast(|_| {
            let mut fst = FullState::empty();
            let mut local_sum = W::zero();
            let mut local_stats = LocalCacheStats::default();

            loop {
                let s_idx = next_shard.fetch_add(1, Ordering::Relaxed);
                if s_idx >= NUM_SHARDS {
                    break;
                }
                let Some(shard) = eval_slots[s_idx].lock().unwrap().take() else {
                    continue;
                };
                let n_states = shard.len();

                for i in 0..n_states {
                    let ways = shard.unpack_state(i, &current_dict, tables, &mut fst);
                    let cnt = eval_rem_cached::<W>(
                        tables,
                        rem_rows,
                        &fst,
                        cache_rem_mask,
                        shared_cache,
                        &mut local_stats,
                        ctx,
                    );
                    local_sum.mul_ways_add_assign(ways, cnt, ctx);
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
                                    "  [Progress rem={}] {:5.1}% ({:>10} / {} states) | elapsed: {:7.1}s | ETA: {:7.1}s ({:.1}m)",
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

            let mut guard = total_sum.lock().unwrap();
            guard.add_assign(local_sum, ctx);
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
        count: count_ways,
        peak_bytes,
        transient_peak_bytes: max_transient_bytes,
        peak_states,
        stop_row: row,
        rem_rows,
        cache_hits: hits,
        cache_misses: misses,
    }
}

fn solve_frontier_dp<W: Ways>(
    rows: usize,
    cols: usize,
    batches: usize,
    only_batch: Option<usize>,
    split_row2: bool,
    sub_batch_size: usize,
    cache_gb: usize,
    max_parents_override: Option<usize>,
    split_at_row: Option<usize>,
    split_chunk: usize,
    dp_only: bool,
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
            cache_hits: 0,
            cache_misses: 0,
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
            cache_hits: 0,
            cache_misses: 0,
        };
    }

    let row1_states = build_row1_states::<W>(&tables, ctx);
    let num_groups = batches.clamp(1, row1_states.len());

    if num_groups == 1 && !split_row2 {
        if verbose {
            eprintln!("  [DP row  1/{:>2}] states: {:>10}", rows, row1_states.len());
            let _ = std::io::stderr().flush();
        }
        return solve_group_from_row(
            &tables,
            rows,
            1,
            &row1_states,
            max_parents_override.unwrap_or(MAX_DP_PARENTS_SINGLE),
            cache_gb,
            None,
            split_at_row,
            split_chunk,
            verbose,
            dp_only,
            ctx,
        );
    }

    let mut groups: Vec<Vec<StateWithWays<W>>> = (0..num_groups).map(|_| Vec::new()).collect();
    for (idx, s) in row1_states.into_iter().enumerate() {
        groups[idx % num_groups].push(s);
    }

    let mut total_count = W::zero();
    let mut max_peak_bytes = 0usize;
    let mut max_trans_bytes = 0usize;
    let mut max_peak_states = 0usize;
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
                    "\n=== [Batch {:>2}/{:>2}] row1_states: {} ===",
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
                max_parents_override.unwrap_or(MAX_DP_PARENTS_BATCHED),
                cache_gb,
                None,
                split_at_row,
                split_chunk,
                verbose,
                dp_only,
                ctx,
            );
            total_count.add_assign(res.count, ctx);
            max_peak_bytes = max_peak_bytes.max(res.peak_bytes);
            max_trans_bytes = max_trans_bytes.max(res.transient_peak_bytes);
            max_peak_states = max_peak_states.max(res.peak_states);
            min_stop_row = min_stop_row.min(res.stop_row);
            max_rem_rows = max_rem_rows.max(res.rem_rows);
            total_hits += res.cache_hits;
            total_misses += res.cache_misses;

            if verbose {
                eprintln!(
                    "=== [Batch {:>2}/{:>2} Done] stop_row: {}, rem: {}, batch_time: {:.2}s, total_elapsed: {:.1}s, subtotal: {} ===",
                    g_idx + 1,
                    num_groups,
                    res.stop_row,
                    res.rem_rows,
                    g_start.elapsed().as_secs_f64(),
                    overall_start.elapsed().as_secs_f64(),
                    total_count.finalize_u128()
                );
                let _ = std::io::stderr().flush();
            }
        } else {
            let row2_states = advance_states_one_row::<W>(&tables, group, ctx);
            let step = sub_batch_size.max(1);
            let num_subs = (row2_states.len() + step - 1) / step;
            if verbose {
                eprintln!(
                    "\n=== [Batch {:>2}/{:>2} (split-row2)] row1_states: {} -> row2_states: {} ({} subbatches, size={}) ===",
                    g_idx + 1,
                    num_groups,
                    group.len(),
                    row2_states.len(),
                    num_subs,
                    step
                );
                let _ = std::io::stderr().flush();
            }
            let mut batch_count = W::zero();
            for (s_idx, sub_chunk) in row2_states.chunks(step).enumerate() {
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
                    rows,
                    2,
                    sub_chunk,
                    max_parents_override.unwrap_or(MAX_DP_PARENTS_ROW2),
                    cache_gb,
                    None,
                    split_at_row,
                    split_chunk,
                    verbose,
                    dp_only,
                    ctx,
                );
                batch_count.add_assign(res.count, ctx);
                total_count.add_assign(res.count, ctx);
                max_peak_bytes = max_peak_bytes.max(res.peak_bytes);
                max_trans_bytes = max_trans_bytes.max(res.transient_peak_bytes);
                max_peak_states = max_peak_states.max(res.peak_states);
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
                        "  [Sub {:>4}/{:>4} Done] stop_row: {:>2} (rem={}) | states: {:>9} | peak: {:>5.2} GB | {:>6.2}s | batch_ETA: {:>6.1}s",
                        done_subs,
                        num_subs,
                        res.stop_row,
                        res.rem_rows,
                        res.peak_states,
                        (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                        s_sec,
                        eta
                    );
                    let _ = std::io::stderr().flush();
                }
            }
            if verbose {
                eprintln!(
                    "=== [Batch {:>2}/{:>2} Done] batch_time: {:.2}s | batch_sum: {} ===",
                    g_idx + 1,
                    num_groups,
                    g_start.elapsed().as_secs_f64(),
                    batch_count.finalize_u128()
                );
                let _ = std::io::stderr().flush();
            }
        }
    }

    DpResult {
        count: total_count,
        peak_bytes: max_peak_bytes,
        transient_peak_bytes: max_trans_bytes,
        peak_states: max_peak_states,
        stop_row: min_stop_row,
        rem_rows: max_rem_rows,
        cache_hits: total_hits,
        cache_misses: total_misses,
    }
}

struct FinalDpResult {
    count: u128,
    peak_bytes: usize,
    transient_peak_bytes: usize,
    peak_states: usize,
    stop_row: usize,
    rem_rows: usize,
}

/// 1 パス 3 法同時 CRT（[u32; 3]）で厳密な u128 を復元する
fn solve_frontier_dp_crt(
    rows: usize,
    cols: usize,
    batches: usize,
    only_batch: Option<usize>,
    split_row2: bool,
    sub_batch_size: usize,
    cache_gb: usize,
    max_parents_override: Option<usize>,
    split_at_row: Option<usize>,
    split_chunk: usize,
    dp_only: bool,
    verbose: bool,
) -> FinalDpResult {
    let res = solve_frontier_dp::<[u32; 3]>(
        rows,
        cols,
        batches,
        only_batch,
        split_row2,
        sub_batch_size,
        cache_gb,
        max_parents_override,
        split_at_row,
        split_chunk,
        dp_only,
        verbose,
        (),
    );
    FinalDpResult {
        count: if dp_only { 0 } else { res.count.finalize_u128() },
        peak_bytes: res.peak_bytes,
        transient_peak_bytes: res.transient_peak_bytes,
        peak_states: res.peak_states,
        stop_row: res.stop_row,
        rem_rows: res.rem_rows,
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
                .expect("第2引数には 1〜16 の整数（列数）を指定してください");
            i += 1;
        }

        if rows == 0 {
            eprintln!("Error: rows must be >= 1 (got 0)");
            std::process::exit(1);
        }
        if cols == 0 || cols > MAX_N {
            eprintln!("Error: cols (n) must be between 1 and {} (got {})", MAX_N, cols);
            std::process::exit(1);
        }

        let mut batches = 1usize;
        let mut only_batch: Option<usize> = None;
        let mut split_row2 = false;
        let mut sub_batch_size = 1usize;
        let mut cache_gb = DEFAULT_CACHE_GB;
        let mut max_parents_override: Option<usize> = None;
        let mut split_at_row: Option<usize> = None;
        let mut split_chunk = 1usize;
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
                "--max-parents" => {
                    i += 1;
                    max_parents_override = Some(
                        args[i]
                            .parse()
                            .expect("--max-parents には 0 以上の整数を指定してください"),
                    );
                }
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
                    assert!(split_chunk >= 1, "--split-chunk は 1 以上を指定してください");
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
            let res = solve_frontier_dp::<u32>(
                rows,
                cols,
                batches,
                only_batch,
                split_row2,
                sub_batch_size,
                cache_gb,
                max_parents_override,
                split_at_row,
                split_chunk,
                dp_only,
                true,
                m,
            );
            let elapsed = start.elapsed();
            println!(
                "{} x {} (batches={}, mod={}): {} (elapsed: {:.4}s, stop_row: {}, rem: {}, peak_states: {}, static_mem: {:.2} GB, peak_mem: {:.2} GB)",
                rows,
                cols,
                batches,
                m,
                res.count,
                elapsed.as_secs_f64(),
                res.stop_row,
                res.rem_rows,
                res.peak_states,
                (res.peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                (res.transient_peak_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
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
                max_parents_override,
                split_at_row,
                split_chunk,
                dp_only,
                true,
            );
            let elapsed = start.elapsed();
            println!(
                "{} x {} (batches={}, CRT-1pass): {} (elapsed: {:.4}s, stop_row: {}, rem: {}, peak_states: {}, static_mem: {:.2} GB, peak_mem: {:.2} GB)",
                rows,
                cols,
                batches,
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
        let res = solve_frontier_dp_crt(
            n,
            n,
            1,
            None,
            false,
            1,
            DEFAULT_CACHE_GB,
            None,
            None,
            1,
            false,
            verbose,
        );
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
