use rayon::prelude::*;
use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(not(target_endian = "little"))]
compile_error!("frontier_dp requires a little-endian target architecture");

/// 対応する最大グリッド幅（u16 ビットマスク + 20-bit エントリパッキングで n <= 16 まで安全）
const MAX_N: usize = 16;

/// 1 行パターンの最大数（n <= 16: 1 + 16 + C(16, 2) = 137）
const MAX_PATTERNS: usize = 1 + MAX_N + (MAX_N * (MAX_N - 1)) / 2;

/// アクティブな追跡点の最大数（n <= 16 での一時バッファ用: KEY_MAX_ENTRIES + add 最大 2 + 余裕）
const MAX_ACTIVE: usize = 36;

/// 20-bit 圧縮エントリの最大数（先頭 1 エントリを meta に埋め込み、残り最大 32 エントリ = 80 バイト）
const KEY_MAX_ENTRIES: usize = 33;

/// 外部バイト列最大長（残り最大 32 エントリ × 2.5B = 80 バイト）
const KEY_MAX_EXT_BYTES: usize = 80;

/// 並列集約用のシャード数（2 のべき乗）
const NUM_SHARDS: usize = 256;
const SHARD_SHIFT: u32 = 56; // 上位 8 bit をシャード番号に使用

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
    fn from_count_u64(cnt: u64, ctx: Self::Ctx) -> Self;
    fn finalize_u128(self) -> u128;
    fn as_le_bytes(slice: &[Self]) -> &[u8];
    fn as_le_bytes_mut(slice: &mut [Self]) -> &mut [u8];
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
    fn from_count_u64(cnt: u64, modulus: u32) -> Self {
        (cnt % (modulus as u64)) as u32
    }

    #[inline(always)]
    fn finalize_u128(self) -> u128 {
        self as u128
    }

    #[inline(always)]
    fn as_le_bytes(slice: &[Self]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                slice.as_ptr() as *const u8,
                slice.len() * std::mem::size_of::<Self>(),
            )
        }
    }

    #[inline(always)]
    fn as_le_bytes_mut(slice: &mut [Self]) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                slice.as_mut_ptr() as *mut u8,
                slice.len() * std::mem::size_of::<Self>(),
            )
        }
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
    fn from_count_u64(cnt: u64, _ctx: ()) -> Self {
        [
            (cnt % (CRT_MODS[0] as u64)) as u32,
            (cnt % (CRT_MODS[1] as u64)) as u32,
            (cnt % (CRT_MODS[2] as u64)) as u32,
        ]
    }

    #[inline(always)]
    fn finalize_u128(self) -> u128 {
        crt_reconstruct(self[0], self[1], self[2])
    }

    #[inline(always)]
    fn as_le_bytes(slice: &[Self]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                slice.as_ptr() as *const u8,
                slice.len() * std::mem::size_of::<Self>(),
            )
        }
    }

    #[inline(always)]
    fn as_le_bytes_mut(slice: &mut [Self]) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                slice.as_mut_ptr() as *mut u8,
                slice.len() * std::mem::size_of::<Self>(),
            )
        }
    }
}

/// 実行時指定の 3 素数同時計算用ラッパー（`--triple-mod p1,p2,p3` 用、12B パディングゼロ）
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Mod3([u32; 3]);

const _: () = assert!(std::mem::size_of::<Mod3>() == 12);

impl Ways for Mod3 {
    type Ctx = [u32; 3];

    #[inline(always)]
    fn zero() -> Self {
        Self([0, 0, 0])
    }

    #[inline(always)]
    fn one() -> Self {
        Self([1, 1, 1])
    }

    #[inline(always)]
    fn add_assign(&mut self, rhs: Self, m: [u32; 3]) {
        self.0[0] = add_mod(self.0[0], rhs.0[0], m[0]);
        self.0[1] = add_mod(self.0[1], rhs.0[1], m[1]);
        self.0[2] = add_mod(self.0[2], rhs.0[2], m[2]);
    }

    #[inline(always)]
    fn mul_u64_add_assign(&mut self, lhs: Self, cnt: u64, m: [u32; 3]) {
        let p0 = ((lhs.0[0] as u64) * cnt) % (m[0] as u64);
        let p1 = ((lhs.0[1] as u64) * cnt) % (m[1] as u64);
        let p2 = ((lhs.0[2] as u64) * cnt) % (m[2] as u64);
        self.0[0] = add_mod(self.0[0], p0 as u32, m[0]);
        self.0[1] = add_mod(self.0[1], p1 as u32, m[1]);
        self.0[2] = add_mod(self.0[2], p2 as u32, m[2]);
    }

    #[inline(always)]
    fn from_count_u64(cnt: u64, m: [u32; 3]) -> Self {
        Self([
            (cnt % (m[0] as u64)) as u32,
            (cnt % (m[1] as u64)) as u32,
            (cnt % (m[2] as u64)) as u32,
        ])
    }

    #[inline(always)]
    fn finalize_u128(self) -> u128 {
        self.0[0] as u128
    }

    #[inline(always)]
    fn as_le_bytes(slice: &[Self]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                slice.as_ptr() as *const u8,
                slice.len() * std::mem::size_of::<Self>(),
            )
        }
    }

    #[inline(always)]
    fn as_le_bytes_mut(slice: &mut [Self]) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                slice.as_mut_ptr() as *mut u8,
                slice.len() * std::mem::size_of::<Self>(),
            )
        }
    }
}

/// StateMap 専用 1 層状態メタ情報のビットレイアウト（n <= 16 対応、全 64 bits 活用）:
///   bit  0..16 : allowed (16 bits, mask 0xFFFF)
///   bit 16..22 : r_len (6 bits, 0..=33)
///   bit 22..28 : l_len (6 bits, 0..=33)
///   bit 28..44 : col1 (16 bits, mask 0xFFFF)
///   bit 44..64 : head_entry (20 bits, r_list→l_list の先頭 1 エントリ; 総数 0 なら 0)
#[inline(always)]
fn pack_state_meta(
    allowed: u16,
    col1: u16,
    r_len: usize,
    l_len: usize,
    head_entry: u32,
) -> u64 {
    (allowed as u64)
        | ((r_len as u64) << 16)
        | ((l_len as u64) << 22)
        | ((col1 as u64) << 28)
        | (((head_entry & 0xF_FFFF) as u64) << 44)
}

#[inline(always)]
fn unpack_state_meta(meta: u64) -> (u16, u16, usize, usize, u32) {
    let allowed = (meta & 0xFFFF) as u16;
    let r_len = ((meta >> 16) & 0x3F) as usize;
    let l_len = ((meta >> 22) & 0x3F) as usize;
    let col1 = ((meta >> 28) & 0xFFFF) as u16;
    let head_entry = ((meta >> 44) & 0xF_FFFF) as u32;
    (allowed, col1, r_len, l_len, head_entry)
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
    cols: usize,
    all_mask: u16,
    patterns: Vec<RowPattern>,
    pat_1: [u8; MAX_N],
    pat_2: [[u8; MAX_N]; MAX_N],
}

#[inline(always)]
fn rev_mask_shift(x: u16, rev_shift: u32) -> u16 {
    x.reverse_bits() >> rev_shift
}

impl Tables {

    /// `state` に対して可視性違反を起こさず生存することが 100% 確定している 0/1/2 石パターン番号を `out` に収集して個数を返す
    #[inline(always)]
    fn collect_valid_patterns(&self, state: &FullState, out: &mut [u8; MAX_PATTERNS]) -> usize {
        unsafe { *out.get_unchecked_mut(0) = 0 };
        let mut len = 1usize;

        let allowed = self.all_mask & !state.forbidden;
        let r_list = &state.r_list[..state.r_len as usize];
        let l_list = &state.l_list[..state.l_len as usize];

        let mut valid1 = allowed;
        for &(right_cols, r_mask) in r_list {
            let min_r = r_mask.trailing_zeros();
            valid1 &= !(right_cols & ((1u16 << min_r) - 1));
        }
        for &(left_cols, l_mask) in l_list {
            let max_l = 15 - l_mask.leading_zeros();
            valid1 &= !(left_cols & !(((1u32 << (max_l + 1)) - 1) as u16));
        }

        let mut rem = valid1;
        while rem != 0 {
            let c1 = rem.trailing_zeros();
            rem &= rem - 1;
            unsafe {
                *out.get_unchecked_mut(len) = *self.pat_1.get_unchecked(c1 as usize);
            }
            len += 1;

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

            let row2 = unsafe { self.pat_2.get_unchecked(c1 as usize) };
            while valid2 != 0 {
                let c2 = valid2.trailing_zeros() as usize;
                valid2 &= valid2 - 1;
                unsafe {
                    *out.get_unchecked_mut(len) = *row2.get_unchecked(c2);
                }
                len += 1;
            }
        }
        len
    }

    fn new(n: usize) -> Self {
        assert!((1..=MAX_N).contains(&n), "n must be between 1 and {}", MAX_N);
        let all_mask: u16 = ((1u32 << n) - 1) as u16;

        let mut patterns = Vec::new();
        let mut pat_1 = [0u8; MAX_N];
        let mut pat_2 = [[0u8; MAX_N]; MAX_N];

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

            pat_1[c] = patterns.len() as u8;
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

                pat_2[c1][c2] = patterns.len() as u8;
                patterns.push(RowPattern::new(
                    mask, all_mask, add_r, add_r_len, add_l, add_l_len,
                ));
            }
        }

        Self {
            cols: n,
            all_mask,
            patterns,
            pat_1,
            pat_2,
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

#[inline(always)]
fn unpack_l_entry(packed: u32) -> (u16, u16) {
    let shift = packed >> 16;
    let left_cols = (1u16 << shift) - 1;
    let l_mask = (packed & 0xFFFF) as u16;
    (left_cols, l_mask)
}

/// 先頭 1 エントリを meta に埋め込んだ後の残りエントリ数から外部バイト長を計算
/// 2 エントリ = 5B、奇数末尾 = 3B（上位 4 bit = 0）
#[inline(always)]
fn packed_ext_bytes20(total_len: usize) -> usize {
    let rem = total_len.saturating_sub(1);
    (rem * 5 + 1) >> 1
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

    #[inline(always)]
    unsafe fn ptr_at(&self, idx: usize) -> *const T {
        let c = idx >> SHIFT;
        let o = idx & Self::CHUNK_MASK;
        unsafe { self.chunks.get_unchecked(c).as_ptr().add(o) }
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
/// 外部バイトチャンクシフト（1 チャンク = 64 KB / シャード）
const BYTE_CHUNK_SHIFT: usize = 16;

/// シャード別ローカルバッチのコンパクト要素（32B for [u32; 3], 24B for u32）
#[repr(C)]
#[derive(Clone, Copy)]
struct BatchItem<W: Ways> {
    meta: u64,
    hash: u64,
    ways: W,
    ext_off: u16,
    ext_len: u8,
}

const _: () = assert!(std::mem::size_of::<BatchItem<u32>>() == 24);
const _: () = assert!(std::mem::size_of::<BatchItem<[u32; 3]>>() == 32);

/// シャード別ローカルバッチ（固定長 BatchItem + 実バイト長のみ格納する ext_buf）
struct ShardBatch<W: Ways> {
    items: Vec<BatchItem<W>>,
    ext_buf: Vec<u8>,
}

impl<W: Ways> ShardBatch<W> {
    const EXT_INIT_CAP: usize = BATCH_FLUSH * 16;

    fn new() -> Self {
        Self {
            items: Vec::with_capacity(BATCH_FLUSH),
            ext_buf: Vec::with_capacity(Self::EXT_INIT_CAP),
        }
    }

    #[inline(always)]
    fn push(&mut self, meta: u64, hash: u64, ext: &[u8], ways: W) {
        let ext_off = self.ext_buf.len() as u16;
        if !ext.is_empty() {
            self.ext_buf.extend_from_slice(ext);
        }
        self.items.push(BatchItem {
            meta,
            hash,
            ways,
            ext_off,
            ext_len: ext.len() as u8,
        });
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.items.len()
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.items.clear();
        self.ext_buf.clear();
    }

    #[inline(always)]
    fn approx_bytes() -> usize {
        BATCH_FLUSH * std::mem::size_of::<BatchItem<W>>() + Self::EXT_INIT_CAP
    }
}

#[inline(always)]
fn hash_state_bytes(meta: u64, ext: &[u8]) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let mut h = meta.wrapping_mul(K);
    let mut chunks = ext.chunks_exact(8);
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

#[inline(always)]
fn unpack_bytes_to_full_state(meta: u64, ext: &[u8], all_mask: u16, out: &mut FullState) {
    let (allowed, col1, r_len, l_len, head_entry) = unpack_state_meta(meta);
    out.col1 = col1;
    out.forbidden = all_mask & !allowed;
    out.r_len = r_len as u8;
    out.l_len = l_len as u8;
    let total_len = r_len + l_len;
    if total_len == 0 {
        return;
    }
    let mut entries_uninit = std::mem::MaybeUninit::<[u32; KEY_MAX_ENTRIES]>::uninit();
    let entries_ptr = entries_uninit.as_mut_ptr() as *mut u32;
    unsafe {
        *entries_ptr = head_entry;
        if total_len > 1 {
            let tail = std::slice::from_raw_parts_mut(entries_ptr.add(1), total_len - 1);
            unpack_list_entries20(ext, total_len - 1, tail);
        }
        for i in 0..r_len {
            out.r_list[i] = unpack_r_entry(*entries_ptr.add(i), all_mask);
        }
        for i in 0..l_len {
            out.l_list[i] = unpack_l_entry(*entries_ptr.add(r_len + i));
        }
    }
}

/// StateMap バケットの 8-bit ハッシュタグ + 24-bit インデックス (0 = 空, idx + 1)
/// シャード番号は bit 56..64、バケット添字は下位ビットを使うため、タグには独立な bit 48..56 を使用
const BUCKET_TAG_MASK: u32 = 0xFF00_0000;
const BUCKET_IDX_MASK: u32 = 0x00FF_FFFF;
const MAX_SHARD_STATES: usize = 0x00FF_FFFE;
/// シャード別ローカルバッファのバッチフラッシュ単位
const BATCH_FLUSH: usize = 64;

#[inline(always)]
fn bucket_tag(hash: u64) -> u32 {
    (((hash >> 48) & 0xFF) as u32) << 24
}

#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// meta (8B) と ways (4B or 12B) をアラインメント 4 でパディングゼロ統合したコア要素
#[repr(C)]
#[derive(Clone, Copy)]
struct StateCore<W: Ways> {
    meta_lo: u32,
    meta_hi: u32,
    ways: W,
}

impl<W: Ways> StateCore<W> {
    #[inline(always)]
    fn from_meta(meta: u64, ways: W) -> Self {
        Self {
            meta_lo: meta as u32,
            meta_hi: (meta >> 32) as u32,
            ways,
        }
    }

    #[inline(always)]
    fn meta(&self) -> u64 {
        (self.meta_lo as u64) | ((self.meta_hi as u64) << 32)
    }
}

const _: () = assert!(std::mem::size_of::<StateCore<u32>>() == 12);
const _: () = assert!(std::mem::size_of::<StateCore<[u32; 3]>>() == 20);
const _: () = assert!(std::mem::size_of::<StateCore<Mod3>>() == 20);

/// 完全 1 層状態マップ（固定長チャンクアリーナ使用）
/// - ハッシュテーブル本体 `buckets`（8-bit タグ + 24-bit idx+1）と `byte_offsets` は層完成後 (`freeze`) に即時解放
/// - 凍結後の状態本体はパディングゼロの `cores`（meta 8B + ways 12B/4B = 20B/12B）+ 可変長 20-bit バイト列
struct StateMap<W: Ways> {
    buckets: Vec<u32>,
    mask: usize,
    grow_at: usize,
    cores: ChunkedVec<StateCore<W>, STATE_CHUNK_SHIFT>,
    byte_offsets: ChunkedVec<u32, STATE_CHUNK_SHIFT>,
    ext_bytes: ChunkedVec<u8, BYTE_CHUNK_SHIFT>,
}

impl<W: Ways> StateMap<W> {
    fn new(initial_state_cap: usize) -> Self {
        if initial_state_cap == 0 {
            return Self {
                buckets: Vec::new(),
                mask: 0,
                grow_at: 0,
                cores: ChunkedVec::new(),
                byte_offsets: ChunkedVec::new(),
                ext_bytes: ChunkedVec::new(),
            };
        }
        let bucket_cap = ((initial_state_cap * 4) / 3 + 16)
            .next_power_of_two()
            .max(16);
        Self {
            buckets: vec![0u32; bucket_cap],
            mask: bucket_cap - 1,
            grow_at: (bucket_cap * 3) / 4,
            cores: ChunkedVec::new(),
            byte_offsets: ChunkedVec::new(),
            ext_bytes: ChunkedVec::new(),
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.cores.len()
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        self.buckets.capacity() * std::mem::size_of::<u32>()
            + self.cores.bytes()
            + self.byte_offsets.bytes()
            + self.ext_bytes.bytes()
    }

    /// 構築完了後に不要なバケットと byte_offsets を即時解放し、残りのチャンクアリーナ末尾のみ縮小する
    fn freeze(&mut self) {
        self.buckets = Vec::new();
        self.buckets.shrink_to_fit();
        self.byte_offsets = ChunkedVec::new();
        self.cores.shrink_last();
        self.ext_bytes.shrink_last();
    }

    /// 凍結後の逐次カーソル読み出し（`idx` は 0..len() の昇順、呼び出し側で `byte_cursor = 0` から進める）
    #[inline(always)]
    fn unpack_state_seq(
        &self,
        idx: usize,
        byte_cursor: &mut usize,
        all_mask: u16,
        out: &mut FullState,
    ) -> W {
        let core = unsafe { self.cores.get_unchecked(idx) };
        let meta = core.meta();
        let (_, _, r_len, l_len, _) = unpack_state_meta(meta);
        let ext_len = packed_ext_bytes20(r_len + l_len);
        let off = *byte_cursor;
        *byte_cursor = off + ext_len;
        let mut buf = [0u8; KEY_MAX_EXT_BYTES];
        self.ext_bytes.copy_to(off, &mut buf[..ext_len]);
        unpack_bytes_to_full_state(meta, &buf[..ext_len], all_mask, out);
        core.ways
    }

    fn grow(&mut self) {
        let new_cap = if self.buckets.is_empty() {
            64
        } else {
            self.buckets.len() * 2
        };
        let mut new_buckets = vec![0u32; new_cap];
        let new_mask = new_cap - 1;

        let n = self.cores.len();
        let mut tmp = [0u8; KEY_MAX_EXT_BYTES];
        for s_idx in 0..n {
            let meta = unsafe { self.cores.get_unchecked(s_idx).meta() };
            let off = unsafe { self.byte_offsets.get_unchecked(s_idx) } as usize;
            let (_, _, r_len, l_len, _) = unpack_state_meta(meta);
            let ext_len = packed_ext_bytes20(r_len + l_len);
            self.ext_bytes.copy_to(off, &mut tmp[..ext_len]);
            let h = hash_state_bytes(meta, &tmp[..ext_len]);
            let tagged = bucket_tag(h) | ((s_idx as u32) + 1);
            let mut idx = (h as usize) & new_mask;
            loop {
                if new_buckets[idx] == 0 {
                    new_buckets[idx] = tagged;
                    break;
                }
                idx = (idx + 1) & new_mask;
            }
        }

        self.buckets = new_buckets;
        self.mask = new_mask;
        self.grow_at = (new_cap * 3) / 4;
    }

    /// 1 層状態キーを検索または作成し、ways を直接合算する（8-bit ハッシュタグで不一致を即スキップ）
    #[inline(always)]
    fn add_state(&mut self, target_meta: u64, hash: u64, ext_slice: &[u8], ways: W, ctx: W::Ctx) {
        if self.cores.len() >= self.grow_at {
            self.grow();
        }
        let mut idx = (hash as usize) & self.mask;
        let tag = bucket_tag(hash);
        let ext_len = ext_slice.len();

        loop {
            let b = unsafe { *self.buckets.get_unchecked(idx) };
            if b == 0 {
                let s_idx_usize = self.cores.len();
                assert!(
                    s_idx_usize < MAX_SHARD_STATES,
                    "StateMap::cores overflowed 24-bit shard index"
                );
                let b_off_usize = self.ext_bytes.len();
                assert!(
                    b_off_usize + ext_len <= u32::MAX as usize,
                    "StateMap::ext_bytes overflowed u32 byte_offset"
                );
                self.ext_bytes.extend_from_slice(ext_slice);
                self.cores.push(StateCore::from_meta(target_meta, ways));
                self.byte_offsets.push(b_off_usize as u32);
                unsafe { *self.buckets.get_unchecked_mut(idx) = tag | ((s_idx_usize as u32) + 1) };
                return;
            }
            if ((b ^ tag) & BUCKET_TAG_MASK) == 0 {
                let si = ((b & BUCKET_IDX_MASK) - 1) as usize;
                let core = unsafe { self.cores.get_unchecked_mut(si) };
                if core.meta() == target_meta {
                    if ext_len == 0 {
                        core.ways.add_assign(ways, ctx);
                        return;
                    }
                    let off = unsafe { self.byte_offsets.get_unchecked(si) } as usize;
                    if self.ext_bytes.eq_slice(off, ext_slice) {
                        core.ways.add_assign(ways, ctx);
                        return;
                    }
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// バッチ単位の 3 段ソフトウェアプリフェッチ挿入（L3/DRAM 待ちを並列隠蔽）
    #[inline]
    fn add_batch(&mut self, items: &[BatchItem<W>], ext_buf: &[u8], ctx: W::Ctx) {
        for chunk in items.chunks(BATCH_FLUSH) {
            let n = chunk.len();
            while self.cores.len() + n > self.grow_at {
                self.grow();
            }
            let mask = self.mask;
            let buckets_ptr = self.buckets.as_ptr();

            // Stage 1: 全キーの先頭バケットをプリフェッチ
            for i in 0..n {
                let item = unsafe { chunk.get_unchecked(i) };
                let b_idx = (item.hash as usize) & mask;
                prefetch_read(unsafe { buckets_ptr.add(b_idx) });
            }

            // Stage 2: タグ一致候補の cores と（ext_len > 0 なら）byte_offsets をプリフェッチ
            let mut cand = [u32::MAX; BATCH_FLUSH];
            let mut has_ext = false;
            for i in 0..n {
                let item = unsafe { chunk.get_unchecked(i) };
                let b_idx = (item.hash as usize) & mask;
                let b = unsafe { *buckets_ptr.add(b_idx) };
                if b != 0 && ((b ^ bucket_tag(item.hash)) & BUCKET_TAG_MASK) == 0 {
                    let si = (b & BUCKET_IDX_MASK) - 1;
                    cand[i] = si;
                    let si_u = si as usize;
                    prefetch_read(unsafe { self.cores.ptr_at(si_u) });
                    if item.ext_len > 0 {
                        has_ext = true;
                        prefetch_read(unsafe { self.byte_offsets.ptr_at(si_u) });
                    }
                }
            }

            // Stage 2.5: ext_len > 0 候補の ext_bytes 先頭をプリフェッチ（オフセットも再利用）
            let mut cand_off = [0u32; BATCH_FLUSH];
            if has_ext {
                for i in 0..n {
                    let si = cand[i];
                    if si != u32::MAX {
                        let item = unsafe { chunk.get_unchecked(i) };
                        if item.ext_len > 0 {
                            let off = unsafe { self.byte_offsets.get_unchecked(si as usize) };
                            cand_off[i] = off;
                            prefetch_read(unsafe { self.ext_bytes.ptr_at(off as usize) });
                        }
                    }
                }
            }

            // Stage 3: 高速ヒットパス（未ヒットのみ add_state へフォールバック）
            for i in 0..n {
                let item = unsafe { *chunk.get_unchecked(i) };
                let ext_len = item.ext_len as usize;
                let ext_slice = if ext_len > 0 {
                    let o = item.ext_off as usize;
                    unsafe { ext_buf.get_unchecked(o..o + ext_len) }
                } else {
                    &[]
                };
                let si = cand[i];
                if si != u32::MAX {
                    let core = unsafe { self.cores.get_unchecked_mut(si as usize) };
                    if core.meta() == item.meta {
                        if ext_len == 0
                            || self.ext_bytes.eq_slice(cand_off[i] as usize, ext_slice)
                        {
                            core.ways.add_assign(item.ways, ctx);
                            continue;
                        }
                    }
                }
                self.add_state(item.meta, item.hash, ext_slice, item.ways, ctx);
            }
        }
    }
}

#[inline(always)]
fn side_sort_key(e: (u16, u16)) -> u32 {
    ((e.0 as u32) << 16) | ((!e.1) as u32)
}

/// 配列を (side_cols 降順, mask 昇順) に u32 1 ワード比較で挿入ソートする
#[inline(always)]
fn sort_side_list(arr: &mut [(u16, u16)], len: usize) {
    if len <= 1 {
        return;
    }
    if len == 2 {
        if side_sort_key(arr[0]) < side_sort_key(arr[1]) {
            arr.swap(0, 1);
        }
        return;
    }
    for i in 1..len {
        let key = arr[i];
        let k_val = side_sort_key(key);
        let mut j = i;
        while j > 0 {
            let prev = arr[j - 1];
            if side_sort_key(prev) < k_val {
                arr[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }
        arr[j] = key;
    }
}

/// 収束ループから引き継いだ filter_b を使って side_list (r_list / l_list 共通) をソート＆支配除去する
#[inline(always)]
fn dedup_side_list(arr: &mut [(u16, u16)], filters: &mut [u16], len: usize) -> usize {
    if len <= 1 {
        return len;
    }
    if len == 2 {
        if side_sort_key(arr[0]) < side_sort_key(arr[1]) {
            arr.swap(0, 1);
            filters.swap(0, 1);
        }
        let (s0, m0) = arr[0];
        let (s1, m1) = arr[1];
        let f0 = filters[0];
        let f1 = filters[1];
        if ((m0 & f1) & !m1) == 0 {
            return 1;
        }
        if s0 == s1 && f0 != u16::MAX && ((m1 & f0) & !m0) == 0 {
            arr[0] = (s1, m1);
            return 1;
        }
        return 2;
    }
    for i in 1..len {
        let key = arr[i];
        let f_key = filters[i];
        let k_val = side_sort_key(key);
        let mut j = i;
        while j > 0 {
            let prev = arr[j - 1];
            if side_sort_key(prev) < k_val {
                arr[j] = prev;
                filters[j] = filters[j - 1];
                j -= 1;
            } else {
                break;
            }
        }
        arr[j] = key;
        filters[j] = f_key;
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

#[cfg_attr(all(target_arch = "x86_64", target_feature = "bmi2"), allow(dead_code))]
#[inline(always)]
fn pext_u32_sw(val: u32, mut mask: u32) -> u32 {
    let mut res = 0u32;
    let mut bit = 1u32;
    while mask != 0 {
        let lsb = mask & mask.wrapping_neg();
        if (val & lsb) != 0 {
            res |= bit;
        }
        mask ^= lsb;
        bit <<= 1;
    }
    res
}

#[inline(always)]
fn pext_u32(val: u32, mask: u32) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    unsafe {
        std::arch::x86_64::_pext_u32(val, mask)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        pext_u32_sw(val, mask)
    }
}

/// 状態 (forbidden, col1, r_list, l_list) を第 1〜第 3 弾の厳密ルールで収束正規化し、
/// さらに BMI2 (`_pext_u32` + 加算キャリートリック) による死列座標圧縮を適用した
/// `(allowed, col1, r_len, l_len, eff_w)` を返す（r_buf / l_buf に結果を格納）
#[allow(clippy::too_many_arguments)]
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
    r_filters: &mut [u16; MAX_ACTIVE],
    l_filters: &mut [u16; MAX_ACTIVE],
) -> (u16, u16, usize, usize, usize) {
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
    // dirty_r / dirty_l で変化が起きた側のみ再処理し、filter_b を直接引き継いで収束後に 1 回だけ支配除去を行う。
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

                let hi_mask = ((1u32 << (c_star + 1)) - 1) as u16;
                let above_c_star = all_mask & !hi_mask;
                r_mask &= !(forbidden & above_c_star);

                // 永久光源（forb && mask == 1）より後ろの mask クリア + filter_b 確定
                let sources = r_mask & forbidden & (((1u32 << new_left) - 1) as u16);
                let lo_mask = if sources != 0 {
                    let f_max = 15 - sources.leading_zeros();
                    let m = !(((1u32 << f_max) - 1) as u16);
                    r_mask &= m;
                    m
                } else {
                    u16::MAX
                };

                r_buf[w] = (norm_right, r_mask);
                r_filters[w] = lo_mask & hi_mask;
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
                let lo_mask = !below_c_star;
                l_mask &= !(forbidden & below_c_star);

                // 永久光源（forb && mask == 1）より後ろの mask クリア + filter_b 確定
                let above_right = all_mask & !norm_left;
                let sources = l_mask & forbidden & above_right;
                let hi_mask = if sources != 0 {
                    let f_min = sources.trailing_zeros();
                    let m = ((1u32 << (f_min + 1)) - 1) as u16;
                    l_mask &= m;
                    m
                } else {
                    u16::MAX
                };

                l_buf[w] = (norm_left, l_mask);
                l_filters[w] = lo_mask & hi_mask;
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

    // 収束後に 1 回だけ支配関係除去を実施（filter_b は収束ループから直接引き継ぎ）
    r_len = dedup_side_list(r_buf, r_filters, r_len);
    l_len = dedup_side_list(l_buf, l_filters, l_len);

    // 死列座標圧縮（allowed == 0 はそのまま空状態）
    if allowed == 0 {
        debug_assert_eq!(r_len, 0);
        debug_assert_eq!(l_len, 0);
        return (0, 0, 0, 0, 0);
    }

    let cols = tables.cols;
    let a32 = allowed as u32;
    let d32 = forbidden as u32;
    let min_a = a32.trailing_zeros();
    let max_a = 31 - a32.leading_zeros();

    // 死列が両端に無く、かつ 2 列以上連続する死列区間も無い場合は恒等写像のため即返却
    if min_a == 0 && (max_a as usize) + 1 == cols && (d32 & (d32 >> 1)) == 0 {
        debug_assert!(r_len + l_len <= KEY_MAX_ENTRIES);
        return (allowed, col1, r_len, l_len, cols);
    }

    // u32 上で外側永久光源の有無と各連続死列区間の最右端代表マスク keep_mask を一括算出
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

    // 1 列も縮約されなかった場合は恒等写像なので再マップ不要
    if new_w == cols {
        debug_assert!(r_len + l_len <= KEY_MAX_ENTRIES);
        return (allowed, col1, r_len, l_len, cols);
    }

    let new_allowed = pext_u32(a32, keep_mask) as u16;
    let new_col1 = pext_u32(col1 as u32, keep_mask) as u16;
    let new_all_mask = ((1u32 << new_w) - 1) as u16;
    let new_forbidden = new_all_mask & !new_allowed;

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
    r_len = dedup_side_list(r_buf, r_filters, r_len);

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
    l_len = dedup_side_list(l_buf, l_filters, l_len);

    debug_assert!(r_len + l_len <= KEY_MAX_ENTRIES);
    (new_allowed, new_col1, r_len, l_len, new_w)
}

/// ワーカースレッドごとに再利用する正規化・パッキング用スクラッチバッファ（毎遷移のゼロ初期化を撤去）
struct KeyScratch {
    r_buf: [(u16, u16); MAX_ACTIVE],
    l_buf: [(u16, u16); MAX_ACTIVE],
    r_filters: [u16; MAX_ACTIVE],
    l_filters: [u16; MAX_ACTIVE],
    rr_buf: [(u16, u16); KEY_MAX_ENTRIES],
    rl_buf: [(u16, u16); KEY_MAX_ENTRIES],
    entries: [u32; KEY_MAX_ENTRIES],
    ext_data: [u8; KEY_MAX_EXT_BYTES],
}

impl KeyScratch {
    fn new() -> Self {
        Self {
            r_buf: [(0, 0); MAX_ACTIVE],
            l_buf: [(0, 0); MAX_ACTIVE],
            r_filters: [0; MAX_ACTIVE],
            l_filters: [0; MAX_ACTIVE],
            rr_buf: [(0, 0); KEY_MAX_ENTRIES],
            rl_buf: [(0, 0); KEY_MAX_ENTRIES],
            entries: [0; KEY_MAX_ENTRIES],
            ext_data: [0; KEY_MAX_EXT_BYTES],
        }
    }
}

/// ソート済み side_list を幅 `16 - rev_shift` で左右反転する（順序が崩れる同一境界の稀なケースのみ挿入ソートで補正）
#[inline(always)]
fn reverse_side_list(
    src: &[(u16, u16)],
    rev_shift: u32,
    dst: &mut [(u16, u16); KEY_MAX_ENTRIES],
) {
    let len = src.len();
    let mut need_sort = false;
    let mut prev_s = u16::MAX;
    let mut prev_m = 0u16;
    for i in 0..len {
        let (s, m) = src[i];
        let rs = rev_mask_shift(s, rev_shift);
        let rm = rev_mask_shift(m, rev_shift);
        if i > 0 && rs == prev_s && rm < prev_m {
            need_sort = true;
        }
        prev_s = rs;
        prev_m = rm;
        dst[i] = (rs, rm);
    }
    if need_sort {
        sort_side_list(dst, len);
    }
}

/// 状態 (forbidden, col1, r_list, l_list) を第 1〜第 3 弾の厳密ルール＋死列座標圧縮で正規化し、
/// 圧縮後幅 `eff_w` での左右反転正規化済み `(meta, hash, ext_len)` を返す（外部バイト列は `scratch.ext_data[..ext_len]` に格納）
#[inline(always)]
fn build_canonical_key(
    tables: &Tables,
    scratch: &mut KeyScratch,
    forbidden_in: u16,
    col1_in: u16,
    r_slice: &[(u16, u16)],
    l_slice: &[(u16, u16)],
    add_r: &[(u16, u16)],
    add_l: &[(u16, u16)],
) -> (u64, u64, usize) {
    let (allowed, col1, r_len, l_len, eff_w) = normalize_state_raw(
        tables,
        forbidden_in,
        col1_in,
        r_slice,
        l_slice,
        add_r,
        add_l,
        &mut scratch.r_buf,
        &mut scratch.l_buf,
        &mut scratch.r_filters,
        &mut scratch.l_filters,
    );

    // 4 項目 (allowed, col1, r_len, l_len) で早期決着し、大半のケースで反転リスト生成・ソートを回避
    let (rev_shift, rev_allowed, rev_col1) = if eff_w == 0 {
        (0u32, 0u16, 0u16)
    } else {
        let rs = (16 - eff_w) as u32;
        (rs, rev_mask_shift(allowed, rs), rev_mask_shift(col1, rs))
    };
    let fwd_hdr = (allowed, col1, r_len, l_len);
    let rev_hdr = (rev_allowed, rev_col1, l_len, r_len);

    let mut rev_built = false;
    let use_rev = if eff_w == 0 {
        false
    } else if fwd_hdr != rev_hdr {
        rev_hdr < fwd_hdr
    } else {
        reverse_side_list(&scratch.l_buf[..l_len], rev_shift, &mut scratch.rr_buf);
        reverse_side_list(&scratch.r_buf[..r_len], rev_shift, &mut scratch.rl_buf);
        rev_built = true;

        let mut cmp = 0i32;
        for i in 0..r_len {
            if scratch.rr_buf[i] != scratch.r_buf[i] {
                cmp = if scratch.rr_buf[i] < scratch.r_buf[i] { -1 } else { 1 };
                break;
            }
        }
        if cmp == 0 {
            for i in 0..l_len {
                if scratch.rl_buf[i] != scratch.l_buf[i] {
                    cmp = if scratch.rl_buf[i] < scratch.l_buf[i] { -1 } else { 1 };
                    break;
                }
            }
        }
        cmp < 0
    };

    let (final_allowed, final_col1, final_r_len, final_l_len) = if !use_rev {
        for i in 0..r_len {
            scratch.entries[i] = pack_r_entry(scratch.r_buf[i].0, scratch.r_buf[i].1);
        }
        for i in 0..l_len {
            scratch.entries[r_len + i] = pack_l_entry(scratch.l_buf[i].0, scratch.l_buf[i].1);
        }
        (allowed, col1, r_len, l_len)
    } else {
        if !rev_built {
            reverse_side_list(&scratch.l_buf[..l_len], rev_shift, &mut scratch.rr_buf);
            reverse_side_list(&scratch.r_buf[..r_len], rev_shift, &mut scratch.rl_buf);
        }
        for i in 0..l_len {
            scratch.entries[i] = pack_r_entry(scratch.rr_buf[i].0, scratch.rr_buf[i].1);
        }
        for i in 0..r_len {
            scratch.entries[l_len + i] = pack_l_entry(scratch.rl_buf[i].0, scratch.rl_buf[i].1);
        }
        (rev_allowed, rev_col1, l_len, r_len)
    };

    let total_len = final_r_len + final_l_len;
    let head_entry = if total_len > 0 { scratch.entries[0] } else { 0 };
    let ext_len = if total_len > 1 {
        pack_list_entries20(&scratch.entries[1..total_len], &mut scratch.ext_data)
    } else {
        0
    };

    let meta = pack_state_meta(
        final_allowed,
        final_col1,
        final_r_len,
        final_l_len,
        head_entry,
    );
    let hash = hash_state_bytes(meta, &scratch.ext_data[..ext_len]);

    (meta, hash, ext_len)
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

/// 可視性条件が事前検証済みのパターンに対するチェックなし高速 1 行遷移
#[inline(always)]
fn advance_state_valid(
    state: &FullState,
    pat: &RowPattern,
    out_r: &mut [(u16, u16); MAX_ACTIVE],
    out_l: &mut [(u16, u16); MAX_ACTIVE],
) -> (u16, usize, usize) {
    let p_mask = pat.mask;
    debug_assert_eq!(p_mask & state.forbidden, 0);

    let mut next_forbidden = state.forbidden | (state.col1 & p_mask);
    let mut r_len = 0usize;
    for i in 0..state.r_len as usize {
        let (right_cols, r_mask) = unsafe { *state.r_list.get_unchecked(i) };
        let r_next = pat.propagate_right(r_mask);
        debug_assert_eq!(p_mask & right_cols & !(r_mask | (r_next << 1)), 0);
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
        debug_assert_eq!(p_mask & left_cols & !(l_mask | (l_next >> 1)), 0);
        if l_next == 0 {
            next_forbidden |= left_cols;
        } else {
            let max_l = 15 - l_next.leading_zeros();
            next_forbidden |= left_cols & !(((1u32 << (max_l + 1)) - 1) as u16);
            unsafe { *out_l.get_unchecked_mut(l_len) = (left_cols, l_next) };
            l_len += 1;
        }
    }

    (next_forbidden, r_len, l_len)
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

    let mut valid_pats = [0u8; MAX_PATTERNS];
    let vp_len = tables.collect_valid_patterns(state, &mut valid_pats);
    let pats = tables.patterns.as_slice();
    for pi in 0..vp_len {
        let pat = unsafe { pats.get_unchecked(*valid_pats.get_unchecked(pi) as usize) };
        let (next_forbidden, r_len, l_len) =
            advance_state_valid(state, pat, &mut base_r, &mut base_l);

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

struct DpResult<W: Ways> {
    count: W,
    peak_bytes: usize,
    transient_peak_bytes: usize,
    peak_states: usize,
    stop_row: usize,
    rem_rows: usize,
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
        let a_slots: Vec<Mutex<Vec<u8>>> = (0..shards.len()).map(|_| Mutex::new(Vec::new())).collect();
        let b_slots: Vec<Mutex<Vec<u8>>> = (0..shards.len()).map(|_| Mutex::new(Vec::new())).collect();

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
                    shard.ext_bytes.copy_to(byte_cursor, &mut ext_tmp[..ext_len]);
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

        let a_vec: Vec<Vec<u8>> = a_slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
        let b_vec: Vec<Vec<u8>> = b_slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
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
                        let prev_k = ((prev.0 as u64) << 24)
                            | (((!prev.1) as u64) << 8)
                            | (prev.2 as u64);
                        let key_k = ((key.0 as u64) << 24)
                            | (((!key.1) as u64) << 8)
                            | (key.2 as u64);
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
        total_states,
        dead_unique_states,
        dead_reduction,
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
        let step_peak_bytes = AtomicUsize::new(
            prev_total_bytes + next_init_bytes + local_buf_bytes,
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
                    let ways = in_map.unpack_state_seq(
                        i,
                        &mut byte_cursor,
                        tables.all_mask,
                        &mut st,
                    );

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
                        step_peak_bytes.fetch_max(
                            cur_prev + cur_next + local_buf_bytes,
                            Ordering::Relaxed,
                        );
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
                let ways = shard.unpack_state_seq(
                    i,
                    &mut byte_cursor,
                    tables.all_mask,
                    &mut st,
                );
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
        eprintln!("  [Eval rem=2] time: {:.2}s", eval_start.elapsed().as_secs_f64());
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

fn solve_frontier_dp<W: Ways>(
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
    let mut current_shards: Vec<StateMap<W>> =
        (0..NUM_SHARDS).map(|_| StateMap::new(0)).collect();
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
    let mut scratch = KeyScratch::new();

    for pat in &tables.patterns {
        if let Some((nf, r_len, l_len)) =
            advance_state_common(&init, pat, &mut tmp_r, &mut tmp_l)
        {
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
            current_shards[dst].add_state(
                meta,
                hash,
                &scratch.ext_data[..ext_len],
                W::one(),
                ctx,
            );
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
        count: if dp_only { 0 } else { res.count.finalize_u128() },
        peak_bytes: res.peak_bytes,
        transient_peak_bytes: res.transient_peak_bytes,
        peak_states: res.peak_states,
        stop_row: res.stop_row,
        rem_rows: res.rem_rows,
    }
}

/// 圧縮モード（オンメモリ / SSD 一時退避共通）用の圧縮シャード
/// - `key_zstd`: 方式 B（5 ブロック分離: allowed / col1 / len / head_entry / ext_bytes）をキー辞書順昇順で zstd 圧縮
/// - `ways`: 非圧縮のカウント配列（キー昇順と 1 対 1 対応; `u32` は 4B/状態、`Mod3` は 12B/状態）
struct CompressedShard<W: Ways = u32> {
    count: usize,
    raw_len: usize,
    key_zstd: Vec<u8>,
    ways: Vec<W>,
}

impl<W: Ways> CompressedShard<W> {
    #[inline(always)]
    fn empty() -> Self {
        Self {
            count: 0,
            raw_len: 0,
            key_zstd: Vec::new(),
            ways: Vec::new(),
        }
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        self.key_zstd.capacity() + self.ways.capacity() * std::mem::size_of::<W>()
    }
}

#[inline(always)]
fn pack_sort_hdr(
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
fn unpack_sort_hdr(hdr: u64) -> (u16, u16, usize, usize, u32) {
    let allowed = (hdr >> 48) as u16;
    let col1 = ((hdr >> 32) & 0xFFFF) as u16;
    let r_len = ((hdr >> 26) & 0x3F) as usize;
    let l_len = ((hdr >> 20) & 0x3F) as usize;
    let head_entry = (hdr & 0xF_FFFF) as u32;
    (allowed, col1, r_len, l_len, head_entry)
}

/// 方式 B（5 ブロック分離）展開済みバッファに対するゼロコピー逐次カーソル
struct BlockCursor<'a> {
    count: usize,
    idx: usize,
    ext_pos: usize,
    allowed_blk: &'a [u8],
    col1_blk: &'a [u8],
    len_blk: &'a [u8],
    head_blk: &'a [u8],
    ext_blk: &'a [u8],
}

impl<'a> BlockCursor<'a> {
    fn new(raw: &'a [u8], count: usize) -> Self {
        Self::new_range(raw, count, 0, count, 0)
    }

    fn new_range(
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
    fn is_done(&self) -> bool {
        self.idx >= self.count
    }

    #[inline(always)]
    fn peek_hdr(&self) -> u64 {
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
    fn peek_ext(&self) -> &'a [u8] {
        let i = self.idx;
        let r_len = self.len_blk[i * 2] as usize;
        let l_len = self.len_blk[i * 2 + 1] as usize;
        let ext_len = packed_ext_bytes20(r_len + l_len);
        &self.ext_blk[self.ext_pos..self.ext_pos + ext_len]
    }

    /// 現在位置の `(sort_hdr, allowed, col1, r_len, l_len, head_entry, ext_slice)` を返す
    #[inline(always)]
    fn peek(&self) -> (u64, u16, u16, usize, usize, u32, &'a [u8]) {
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
    fn advance(&mut self, ext_len: usize) {
        self.idx += 1;
        self.ext_pos += ext_len;
    }
}

/// 方式 B（5 ブロック分離）+ zstd 圧縮エンコーダ（スレッドローカル `Compressor` 再利用対応）
struct BlockEncoder<W: Ways = u32> {
    blk_allowed: Vec<u8>,
    blk_col1: Vec<u8>,
    blk_len: Vec<u8>,
    blk_head: Vec<u8>,
    blk_ext: Vec<u8>,
    ways: Vec<W>,
}

impl<W: Ways> BlockEncoder<W> {
    fn with_capacity(cap_states: usize, cap_ext: usize) -> Self {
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
    fn push(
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

    fn finish_with(mut self, zcomp: &mut zstd::bulk::Compressor<'_>) -> CompressedShard<W> {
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
fn extract_sorted_staging_shard<W: Ways>(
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
            st_map.ext_bytes.copy_to(byte_cursor, &mut ext_tmp[..ext_len]);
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
fn flush_staging_to_compressed<W: Ways>(
    mut staging: Vec<StateMap<W>>,
    next: &mut [Option<CompressedShard<W>>],
    ctx: W::Ctx,
    zstd_level: i32,
) {
    // (a) ピーク抑制＋1T 区間排除のため、全シャードのハッシュ表補助領域を Rayon で並列解放
    staging.par_iter_mut().for_each(|m| m.freeze());

    let staging_slots: Vec<Mutex<Option<StateMap<W>>>> = staging
        .into_iter()
        .map(|m| Mutex::new(Some(m)))
        .collect();
    let next_slots: Vec<Mutex<Option<CompressedShard<W>>>> = next
        .iter_mut()
        .map(|s| Mutex::new(s.take()))
        .collect();
    let next_d = AtomicUsize::new(0);

    // (b)-(c) 256 シャード並列でソート・2-way 線形マージ・方式 B zstd 圧縮（Compressor/Decompressor スレッドローカル再利用）
    rayon::broadcast(|_| {
        let mut zcomp =
            zstd::bulk::Compressor::new(zstd_level).expect("zstd Compressor init failed");
        let mut zdecomp =
            zstd::bulk::Decompressor::new().expect("zstd Decompressor init failed");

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
fn solve_frontier_dp_compressed<W: Ways>(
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
    let mut init_staging: Vec<StateMap<W>> =
        (0..NUM_SHARDS).map(|_| StateMap::new(0)).collect();
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
    let mut scratch = KeyScratch::new();
    for pat in &tables.patterns {
        if let Some((nf, r_len, l_len)) =
            advance_state_common(&init, pat, &mut tmp_r, &mut tmp_l)
        {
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

            let base_other_bytes = prev_bytes_rem + expanded_bytes + cur_next_bytes + local_buf_bytes;
            let live_st_atomic = AtomicUsize::new(live_staging_bytes);
            let peak_atomic = AtomicUsize::new(step_peak_bytes.max(base_other_bytes + live_staging_bytes));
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
                                        let cur_st =
                                            live_st_atomic.fetch_add(delta, Ordering::Relaxed)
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
                                peak_atomic.fetch_max(
                                    base_other_bytes + cur_st,
                                    Ordering::Relaxed,
                                );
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
        let mut zdecomp =
            zstd::bulk::Decompressor::new().expect("zstd Decompressor init failed");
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
        eprintln!("  [Eval rem=2] time: {:.2}s", eval_start.elapsed().as_secs_f64());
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
                    let work_bytes = st_items.capacity()
                        * std::mem::size_of::<(u64, u32, W, u8)>()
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
    let mut file = writer
        .into_inner()
        .expect("failed to unwrap run BufWriter");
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
            if h < best_hdr
                || (h == best_hdr && cursors[r].peek_ext() < cursors[best_r].peek_ext())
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
                .map(|e| {
                    (e.key_zstd_len as usize) + (e.count as usize) * std::mem::size_of::<W>()
                })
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
                    let zdecomp = zstd::bulk::Decompressor::new()
                        .expect("zstd Decompressor init failed");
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

    writer.flush().expect("failed to flush merged layer BufWriter");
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

/// B-3: SSD 一時退避 + 行末一括 K-way マージエンジン（`--spill-dir <PATH>` 指定時、`u32` および `Mod3` 共通）
#[allow(clippy::too_many_arguments)]
fn solve_frontier_dp_spilled<W: Ways>(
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
    let mut init_staging: Vec<StateMap<W>> =
        (0..NUM_SHARDS).map(|_| StateMap::new(0)).collect();
    let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
    let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
    let mut scratch = KeyScratch::new();
    for pat in &tables.patterns {
        if let Some((nf, r_len, l_len)) =
            advance_state_common(&init, pat, &mut tmp_r, &mut tmp_l)
        {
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
                            let f = File::open(&prev_path)
                                .expect("failed to open prev layer file");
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
                                        let cur_st =
                                            live_st_atomic.fetch_add(delta, Ordering::Relaxed)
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
                                peak_atomic.fetch_max(
                                    base_other_bytes + cur_st,
                                    Ordering::Relaxed,
                                );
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
        let mut zdecomp =
            zstd::bulk::Decompressor::new().expect("zstd Decompressor init failed");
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
        eprintln!("  [Eval rem=2] time: {:.2}s", eval_start.elapsed().as_secs_f64());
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
                    assert!(split_chunk >= 1, "--split-chunk は 1 以上を指定してください");
                }
                "--dp-only" => {
                    dp_only = true;
                }
                "--diag" => {
                    diag = true;
                }
                "--mod" => {
                    i += 1;
                    let m: u32 = args[i].parse().expect("--mod には 31-bit 正整数を指定してください");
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
            eprintln!("Error: --compressed は --mod <p> または --triple-mod <p1>,<p2>,<p3> と併用してください");
            std::process::exit(1);
        }
        if spill_dir.is_some() && single_mod.is_none() && triple_mod.is_none() {
            eprintln!("Error: --spill-dir は --triple-mod <p1>,<p2>,<p3> または --mod <p> と併用してください");
            std::process::exit(1);
        }

        let start = Instant::now();
        if let Some(mods) = triple_mod {
            let (res, mode_tag) = if let Some(ref sdir) = spill_dir {
                (
                    solve_frontier_dp_spilled::<Mod3>(
                        rows,
                        cols,
                        dp_only,
                        true,
                        mods,
                        staging_mb,
                        zstd_level,
                        prev_batch,
                        sdir,
                    ),
                    "spilled",
                )
            } else {
                (
                    solve_frontier_dp_compressed::<Mod3>(
                        rows,
                        cols,
                        dp_only,
                        true,
                        mods,
                        staging_mb,
                        zstd_level,
                        prev_batch,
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
                    rows,
                    cols,
                    dp_only,
                    true,
                    m,
                    staging_mb,
                    zstd_level,
                    prev_batch,
                    sdir,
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
                    rows,
                    cols,
                    dp_only,
                    true,
                    m,
                    staging_mb,
                    zstd_level,
                    prev_batch,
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
            let res = solve_frontier_dp_crt(
                rows,
                cols,
                split_at_row,
                split_chunk,
                dp_only,
                diag,
                true,
            );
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

#[cfg(test)]
mod fuzz_width16_tests {
    use super::*;
    use std::collections::HashMap;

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
                let (nf, r_len, l_len) =
                    advance_state_valid(&norm_st, pat1, &mut tmp_r, &mut tmp_l);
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
                    let (nf, r_len, l_len) =
                        advance_state_valid(&st1, pat2, &mut tmp_r, &mut tmp_l);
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
        assert_eq!(mismatch_1step, 0, "1-step differential test found mismatches");
        assert_eq!(mismatch_2step, 0, "2-step differential test found mismatches");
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
        assert_eq!(mismatches, 0, "eval_penultimate_u64 differential test found mismatches");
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
                zstd::bulk::decompress(&shard.key_zstd, shard.raw_len)
                    .expect("zstd decompress failed")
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
                    if ph.cmp(&sort_hdr).then_with(|| pe.as_slice().cmp(ext_vec.as_slice()))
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
        assert!(expected_map.len() >= 10_000, "expected >= 10,000 unique width-16 states");
        assert_eq!(order_errors, 0, "CompressedShard key order violation");
        assert_eq!(dup_errors, 0, "CompressedShard duplicate key found");
        assert_eq!(mismatch_entries, 0, "CompressedShard roundtrip/merge mismatch");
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
                    for &(rc, rm) in tmp_r[..r_len].iter().chain(pat.add_r[..pat.add_r_len].iter())
                    {
                        let eff = rc & allowed;
                        if eff != 0 {
                            let new_left = eff.trailing_zeros();
                            let norm_rc = tables16.all_mask & !(((1u32 << new_left) - 1) as u16);
                            r_vec.push((norm_rc, rm & tables16.all_mask));
                        }
                    }
                    let mut l_vec = Vec::with_capacity(l_len + pat.add_l_len);
                    for &(lc, lm) in tmp_l[..l_len].iter().chain(pat.add_l[..pat.add_l_len].iter())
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
        let spill_dir = std::env::temp_dir().join(format!(
            "a392418_test_spill_{}",
            std::process::id()
        ));

        // 起動時残存 .bin 掃除の検証用にダミー .bin を置いておく
        fs::create_dir_all(&spill_dir).unwrap();
        let stale_bin = spill_dir.join("stale_leftover.bin");
        fs::write(&stale_bin, b"stale").unwrap();
        assert!(stale_bin.exists());

        // 幅 16 を含む長方形 (5 x 16, 37万状態) で staging_mb=1, prev_batch=32 に絞り、強制的に 8 本のラン K-way マージを発生させる
        let expected = solve_frontier_dp_crt(5, 16, None, 1, false, false, false).count;
        let res = solve_frontier_dp_spilled::<Mod3>(
            5,
            16,
            false,
            false,
            mods,
            1, // 1 MB staging -> 複数 run_r*_f*.bin フラッシュ＋行末 K-way マージを強制発火
            1,
            32,
            &spill_dir,
        );

        assert!(!stale_bin.exists(), "startup .bin cleanup did not remove stale .bin");
        let remaining_bins: usize = fs::read_dir(&spill_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("bin"))
            .count();
        let _ = fs::remove_dir_all(&spill_dir);

        assert_eq!(remaining_bins, 0, "temporary .bin files leaked in spill_dir");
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
}
