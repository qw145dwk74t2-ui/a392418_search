/// 対応する最大グリッド幅（u16 ビットマスク + 20-bit エントリパッキングで n <= 16）
pub(crate) const MAX_N: usize = 16;

/// 1 行パターンの最大数（n <= 16: 1 + 16 + C(16, 2) = 137）
pub(crate) const MAX_PATTERNS: usize = 1 + MAX_N + (MAX_N * (MAX_N - 1)) / 2;

/// 遷移途中の一時バッファ用アクティブ追跡点上限（KEY_MAX_ENTRIES + 新規追加最大 2 + 余裕）
pub(crate) const MAX_ACTIVE: usize = 36;

/// 20-bit 圧縮エントリの最大数（先頭 1 エントリを meta に埋め込み、残り最大 32 エントリ = 80B）
pub(crate) const KEY_MAX_ENTRIES: usize = 33;

/// 外部バイト列最大長（残り最大 32 エントリ × 2.5B = 80B）
pub(crate) const KEY_MAX_EXT_BYTES: usize = 80;

/// 並列集約用のシャード数（2 のべき乗; ハッシュ上位 8 bit をシャード番号に使用）
pub(crate) const NUM_SHARDS: usize = 256;
pub(crate) const SHARD_SHIFT: u32 = 56;

/// 31-bit 素数 CRT 用の法（積は約 9.9e27）
pub(crate) const CRT_MODS: [u32; 3] = [2_147_483_647, 2_147_483_629, 2_147_483_587];

#[inline(always)]
pub(crate) fn add_mod(a: u32, b: u32, m: u32) -> u32 {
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

    (t0 as u128) + (t1 as u128) * (m0 as u128) + (t2 as u128) * (m0 as u128) * (m1 as u128)
}

/// 通り数の型抽象化（単一法 `u32`、固定 3 法 CRT `[u32; 3]`、実行時 3 法 `Mod3`）
pub(crate) trait Ways: Copy + Send + Sync + 'static {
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
pub(crate) struct Mod3(pub(crate) [u32; 3]);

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
pub(crate) fn pack_state_meta(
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
pub(crate) fn unpack_state_meta(meta: u64) -> (u16, u16, usize, usize, u32) {
    let allowed = (meta & 0xFFFF) as u16;
    let r_len = ((meta >> 16) & 0x3F) as usize;
    let l_len = ((meta >> 22) & 0x3F) as usize;
    let col1 = ((meta >> 28) & 0xFFFF) as u16;
    let head_entry = ((meta >> 44) & 0xF_FFFF) as u32;
    (allowed, col1, r_len, l_len, head_entry)
}

/// 1 行に配置できる石パターン（0, 1, 2 個）と Kogge-Stone 伝播用の事前計算マスク
#[derive(Clone, Copy)]
pub(crate) struct RowPattern {
    pub(crate) mask: u16,
    er0: u16,
    er1: u16,
    er2: u16,
    er4: u16,
    el0: u16,
    el1: u16,
    el2: u16,
    el4: u16,
    pub(crate) add_r: [(u16, u16); 2],
    pub(crate) add_r_len: usize,
    pub(crate) add_l: [(u16, u16); 2],
    pub(crate) add_l_len: usize,
}

impl RowPattern {
    pub(crate) fn new(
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
    pub(crate) fn propagate_right(&self, mask: u16) -> u16 {
        let mut x = mask & self.er0;
        x |= (x << 1) & self.er0;
        x |= (x << 2) & self.er1;
        x |= (x << 4) & self.er2;
        x |= (x << 8) & self.er4;
        x
    }

    #[inline(always)]
    pub(crate) fn propagate_left(&self, mask: u16) -> u16 {
        let mut x = mask & self.el0;
        x |= (x >> 1) & self.el0;
        x |= (x >> 2) & self.el1;
        x |= (x >> 4) & self.el2;
        x |= (x >> 8) & self.el4;
        x
    }
}

/// 探索用の事前計算テーブル（u16 ビットマスク、n <= 16 対応）
pub(crate) struct Tables {
    pub(crate) cols: usize,
    pub(crate) all_mask: u16,
    pub(crate) patterns: Vec<RowPattern>,
    pat_1: [u8; MAX_N],
    pat_2: [[u8; MAX_N]; MAX_N],
}

#[inline(always)]
pub(crate) fn rev_mask_shift(x: u16, rev_shift: u32) -> u16 {
    x.reverse_bits() >> rev_shift
}

impl Tables {
    /// `state` に対して可視性違反を起こさない 0/1/2 石パターン番号を `out` に収集して個数を返す
    #[inline(always)]
    pub(crate) fn collect_valid_patterns(
        &self,
        state: &FullState,
        out: &mut [u8; MAX_PATTERNS],
    ) -> usize {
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

    pub(crate) fn new(n: usize) -> Self {
        assert!(
            (1..=MAX_N).contains(&n),
            "n must be between 1 and {}",
            MAX_N
        );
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

/// 展開・遷移計算用の完全状態
#[derive(Clone, Copy)]
pub(crate) struct FullState {
    pub(crate) col1: u16,
    pub(crate) forbidden: u16,
    pub(crate) r_len: u8,
    pub(crate) l_len: u8,
    pub(crate) r_list: [(u16, u16); MAX_ACTIVE],
    pub(crate) l_list: [(u16, u16); MAX_ACTIVE],
}

impl FullState {
    #[inline(always)]
    pub(crate) fn empty() -> Self {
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
#[inline(always)]
pub(crate) fn pack_r_entry(right_cols: u16, r_mask: u16) -> u32 {
    (right_cols.trailing_zeros() << 16) | (r_mask as u32)
}

#[inline(always)]
pub(crate) fn pack_l_entry(left_cols: u16, l_mask: u16) -> u32 {
    ((16 - left_cols.leading_zeros()) << 16) | (l_mask as u32)
}

#[inline(always)]
pub(crate) fn unpack_r_entry(packed: u32, all_mask: u16) -> (u16, u16) {
    let shift = packed >> 16;
    let right_cols = all_mask & !((1u16 << shift) - 1);
    let r_mask = (packed & 0xFFFF) as u16;
    (right_cols, r_mask)
}

#[inline(always)]
pub(crate) fn unpack_l_entry(packed: u32) -> (u16, u16) {
    let shift = packed >> 16;
    let left_cols = (1u16 << shift) - 1;
    let l_mask = (packed & 0xFFFF) as u16;
    (left_cols, l_mask)
}

/// 先頭 1 エントリを meta に埋め込んだ後の残りエントリ数から外部バイト長を計算（2 エントリ = 5B、奇数末尾 = 3B）
#[inline(always)]
pub(crate) fn packed_ext_bytes20(total_len: usize) -> usize {
    let rem = total_len.saturating_sub(1);
    (rem * 5 + 1) >> 1
}

/// 20-bit エントリ列を 2 エントリ = 5B（奇数末尾 3B, 上位 4 bit = 0）へパックする
#[inline(always)]
pub(crate) fn pack_list_entries20(entries: &[u32], dst: &mut [u8]) -> usize {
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
pub(crate) fn unpack_list_entries20(src: &[u8], len: usize, out: &mut [u32]) {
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

#[inline(always)]
pub(crate) fn unpack_bytes_to_full_state(
    meta: u64,
    ext: &[u8],
    all_mask: u16,
    out: &mut FullState,
) {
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
