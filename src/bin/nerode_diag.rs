use rayon::prelude::*;
use std::collections::HashMap;
use std::env;
use std::time::Instant;

const MAX_ACTIVE: usize = 28;
const MOD1: u64 = 2_147_483_647; // 2^31 - 1
const MOD2: u64 = 2_147_483_629; // 2^31 - 19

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
        patterns.push(RowPattern::new(0, all_mask, [(0, 0); 2], 0, [(0, 0); 2], 0));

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

#[inline(always)]
fn normalize_r_list(arr: &mut [(u16, u16)], len: usize, forbidden: u16) -> usize {
    if len <= 1 {
        return len;
    }
    sort_side_list(arr, len);

    let mut f_max_mask = [0u16; MAX_ACTIVE];
    for i in 0..len {
        let (s, m) = arr[i];
        let left = s.trailing_zeros();
        let sources = m & forbidden & ((1u16 << left) - 1);
        f_max_mask[i] = if sources != 0 {
            let f_max = 15 - sources.leading_zeros();
            !((1u16 << f_max) - 1)
        } else {
            u16::MAX
        };
    }

    let mut alive = [true; MAX_ACTIVE];
    for i in 0..len {
        let (sb, mb) = arr[i];
        let eff_filter = f_max_mask[i];
        for j in 0..len {
            if i == j || !alive[j] {
                continue;
            }
            let (sa, ma) = arr[j];
            if sa < sb {
                continue;
            }
            if sa == sb && ma == mb {
                if j < i {
                    alive[i] = false;
                    break;
                }
                continue;
            }
            let eff_ma = ma & eff_filter;
            if (eff_ma & !mb) == 0 {
                alive[i] = false;
                break;
            }
        }
    }

    let mut out = 0usize;
    for i in 0..len {
        if alive[i] {
            arr[out] = arr[i];
            out += 1;
        }
    }
    out
}

#[inline(always)]
fn normalize_l_list(arr: &mut [(u16, u16)], len: usize, forbidden: u16, all_mask: u16) -> usize {
    if len <= 1 {
        return len;
    }
    sort_side_list(arr, len);

    let mut f_min_mask = [0u16; MAX_ACTIVE];
    for i in 0..len {
        let (s, m) = arr[i];
        let right = 15 - s.leading_zeros();
        let above_right = all_mask & !(((1u32 << (right + 1)) - 1) as u16);
        let sources = m & forbidden & above_right;
        f_min_mask[i] = if sources != 0 {
            let f_min = sources.trailing_zeros();
            ((1u32 << (f_min + 1)) - 1) as u16
        } else {
            u16::MAX
        };
    }

    let mut alive = [true; MAX_ACTIVE];
    for i in 0..len {
        let (sb, mb) = arr[i];
        let eff_filter = f_min_mask[i];
        for j in 0..len {
            if i == j || !alive[j] {
                continue;
            }
            let (sa, ma) = arr[j];
            if sa < sb {
                continue;
            }
            if sa == sb && ma == mb {
                if j < i {
                    alive[i] = false;
                    break;
                }
                continue;
            }
            let eff_ma = ma & eff_filter;
            if (eff_ma & !mb) == 0 {
                alive[i] = false;
                break;
            }
        }
    }

    let mut out = 0usize;
    for i in 0..len {
        if alive[i] {
            arr[out] = arr[i];
            out += 1;
        }
    }
    out
}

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

/// frontier_dp.rs と完全に同一の正規化済み状態（親＋子）
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
struct NormState {
    allowed: u16,
    col1: u16,
    r_list: Vec<(u16, u16)>,
    l_list: Vec<(u16, u16)>,
}

/// 第 1・第 2 弾の厳密正規化（左右反転前）
fn normalize_state_raw(
    tables: &Tables,
    forbidden_in: u16,
    col1_in: u16,
    r_slice: &[(u16, u16)],
    l_slice: &[(u16, u16)],
    add_r: &[(u16, u16)],
    add_l: &[(u16, u16)],
) -> (u16, u16, Vec<(u16, u16)>, Vec<(u16, u16)>) {
    let all_mask = tables.all_mask;
    let mut forbidden = all_mask & forbidden_in;
    let mut allowed = all_mask & !forbidden;
    let mut col1 = col1_in & allowed;

    let mut r_buf = [(0u16, 0u16); MAX_ACTIVE];
    let mut r_len = 0usize;
    for &e in r_slice.iter().chain(add_r.iter()) {
        r_buf[r_len] = e;
        r_len += 1;
    }

    let mut l_buf = [(0u16, 0u16); MAX_ACTIVE];
    let mut l_len = 0usize;
    for &e in l_slice.iter().chain(add_l.iter()) {
        l_buf[l_len] = e;
        l_len += 1;
    }

    loop {
        let prev_forb = forbidden;
        let prev_col1 = col1;
        let prev_r_len = r_len;
        let prev_l_len = l_len;
        let mut changed = false;
        let mut one_only_mask = 0u16;

        let mut w = 0usize;
        for i in 0..r_len {
            let orig = r_buf[i];
            let (right_cols, mut r_mask) = orig;
            let eff = right_cols & allowed;
            if eff == 0 {
                changed = true;
                continue;
            }
            let max_c = 15 - eff.leading_zeros();

            let fr = flood_right_in_domain(r_mask, forbidden);
            r_mask |= fr | ((fr << 1) & all_mask);

            r_mask &= ((1u32 << (max_c + 1)) - 1) as u16;
            if r_mask == 0 {
                forbidden |= right_cols & allowed;
                changed = true;
                continue;
            }

            let min_r = r_mask.trailing_zeros();
            let dead = eff & ((1u16 << min_r) - 1);
            if dead != 0 {
                forbidden |= dead;
                changed = true;
            }

            one_only_mask |= eff & (1u16 << min_r);

            let cur_eff = right_cols & (all_mask & !forbidden);
            let unfinished = cur_eff & !(r_mask & col1);
            if unfinished == 0 {
                changed = true;
                continue;
            }
            let new_left = unfinished.trailing_zeros();
            let c_star = 15 - unfinished.leading_zeros();
            let norm_right = all_mask & !((1u16 << new_left) - 1);

            let above_c_star = all_mask & !(((1u32 << (c_star + 1)) - 1) as u16);
            r_mask &= !(forbidden & above_c_star);

            let sources = r_mask & forbidden & ((1u16 << new_left) - 1);
            if sources != 0 {
                let f_max = 15 - sources.leading_zeros();
                r_mask &= !((1u16 << f_max) - 1);
            }

            let updated = (norm_right, r_mask);
            if updated != orig {
                changed = true;
            }
            r_buf[w] = updated;
            w += 1;
        }
        r_len = w;
        allowed = all_mask & !forbidden;
        col1 = (col1 | one_only_mask) & allowed;

        let mut w = 0usize;
        for i in 0..l_len {
            let orig = l_buf[i];
            let (left_cols, mut l_mask) = orig;
            let eff = left_cols & allowed;
            if eff == 0 {
                changed = true;
                continue;
            }
            let min_c = eff.trailing_zeros();

            let fl = flood_left_in_domain(l_mask, forbidden);
            l_mask |= fl | (fl >> 1);

            l_mask &= !((1u16 << min_c) - 1);
            if l_mask == 0 {
                forbidden |= left_cols & allowed;
                changed = true;
                continue;
            }

            let max_l = 15 - l_mask.leading_zeros();
            let dead = eff & !(((1u32 << (max_l + 1)) - 1) as u16);
            if dead != 0 {
                forbidden |= dead;
                changed = true;
            }

            one_only_mask |= eff & (1u16 << max_l);

            let cur_eff = left_cols & (all_mask & !forbidden);
            let unfinished = cur_eff & !(l_mask & col1);
            if unfinished == 0 {
                changed = true;
                continue;
            }
            let c_star = unfinished.trailing_zeros();
            let new_right = 15 - unfinished.leading_zeros();
            let norm_left = ((1u32 << (new_right + 1)) - 1) as u16;

            let below_c_star = (1u16 << c_star) - 1;
            l_mask &= !(forbidden & below_c_star);

            let above_right = all_mask & !(((1u32 << (new_right + 1)) - 1) as u16);
            let sources = l_mask & forbidden & above_right;
            if sources != 0 {
                let f_min = sources.trailing_zeros();
                l_mask &= ((1u32 << (f_min + 1)) - 1) as u16;
            }

            let updated = (norm_left, l_mask);
            if updated != orig {
                changed = true;
            }
            l_buf[w] = updated;
            w += 1;
        }
        l_len = w;
        allowed = all_mask & !forbidden;
        col1 = (col1 | one_only_mask) & allowed;

        r_len = normalize_r_list(&mut r_buf, r_len, forbidden);
        l_len = normalize_l_list(&mut l_buf, l_len, forbidden, all_mask);

        if !changed
            && forbidden == prev_forb
            && col1 == prev_col1
            && r_len == prev_r_len
            && l_len == prev_l_len
        {
            break;
        }
    }

    (
        allowed,
        col1,
        r_buf[..r_len].to_vec(),
        l_buf[..l_len].to_vec(),
    )
}

/// frontier_dp.rs と完全一致する左右反転正規化
fn canonicalize_state(
    tables: &Tables,
    forbidden_in: u16,
    col1_in: u16,
    r_slice: &[(u16, u16)],
    l_slice: &[(u16, u16)],
    add_r: &[(u16, u16)],
    add_l: &[(u16, u16)],
    apply_lr_sym: bool,
) -> NormState {
    let (allowed, mut c1, r_vec, l_vec) =
        normalize_state_raw(tables, forbidden_in, col1_in, r_slice, l_slice, add_r, add_l);

    if !apply_lr_sym {
        return NormState {
            allowed,
            col1: c1,
            r_list: r_vec,
            l_list: l_vec,
        };
    }

    let rev_tbl = &tables.rev_mask;
    let rev_allowed = rev_tbl[allowed as usize];
    let r_len = r_vec.len();
    let l_len = l_vec.len();

    let mut is_self_sym = false;
    let use_rev = if rev_allowed != allowed {
        rev_allowed < allowed
    } else if l_len != r_len {
        l_len < r_len
    } else {
        let mut rr: Vec<(u16, u16)> = l_vec
            .iter()
            .map(|&(s, m)| (rev_tbl[s as usize], rev_tbl[m as usize]))
            .collect();
        let mut rl: Vec<(u16, u16)> = r_vec
            .iter()
            .map(|&(s, m)| (rev_tbl[s as usize], rev_tbl[m as usize]))
            .collect();
        sort_side_list(&mut rr, l_len);
        sort_side_list(&mut rl, r_len);
        let ord = rr.cmp(&r_vec).then_with(|| rl.cmp(&l_vec));
        if ord == std::cmp::Ordering::Equal {
            is_self_sym = true;
        }
        ord == std::cmp::Ordering::Less
    };

    if !use_rev {
        if is_self_sym {
            c1 = c1.min(rev_tbl[c1 as usize]);
        }
        NormState {
            allowed,
            col1: c1,
            r_list: r_vec,
            l_list: l_vec,
        }
    } else {
        let mut rr: Vec<(u16, u16)> = l_vec
            .iter()
            .map(|&(s, m)| (rev_tbl[s as usize], rev_tbl[m as usize]))
            .collect();
        let mut rl: Vec<(u16, u16)> = r_vec
            .iter()
            .map(|&(s, m)| (rev_tbl[s as usize], rev_tbl[m as usize]))
            .collect();
        sort_side_list(&mut rr, l_len);
        sort_side_list(&mut rl, r_len);
        NormState {
            allowed: rev_allowed,
            col1: rev_tbl[c1 as usize],
            r_list: rr,
            l_list: rl,
        }
    }
}

fn mirror_state(tables: &Tables, st: &NormState) -> NormState {
    let rev_tbl = &tables.rev_mask;
    let mut rr: Vec<(u16, u16)> = st
        .l_list
        .iter()
        .map(|&(s, m)| (rev_tbl[s as usize], rev_tbl[m as usize]))
        .collect();
    let mut rl: Vec<(u16, u16)> = st
        .r_list
        .iter()
        .map(|&(s, m)| (rev_tbl[s as usize], rev_tbl[m as usize]))
        .collect();
    let rr_n = rr.len();
    let rl_n = rl.len();
    sort_side_list(&mut rr, rr_n);
    sort_side_list(&mut rl, rl_n);
    NormState {
        allowed: rev_tbl[st.allowed as usize],
        col1: rev_tbl[st.col1 as usize],
        r_list: rr,
        l_list: rl,
    }
}

/// 1 行遷移（有効なら (next_forbidden, next_col1, next_r, next_l) を返す）
fn step_state(
    tables: &Tables,
    st: &NormState,
    pat: &RowPattern,
    out_r: &mut [(u16, u16); MAX_ACTIVE],
    out_l: &mut [(u16, u16); MAX_ACTIVE],
) -> Option<(u16, u16, usize, usize)> {
    let forbidden = tables.all_mask & !st.allowed;
    let p_mask = pat.mask;
    if (p_mask & forbidden) != 0 {
        return None;
    }

    let mut next_forb = forbidden | (st.col1 & p_mask);
    let next_col1 = st.col1 | p_mask;

    let mut r_len = 0usize;
    for &(right_cols, r_mask) in &st.r_list {
        let r_next = pat.propagate_right(r_mask);
        let r_reach = r_mask | (r_next << 1);
        if (p_mask & right_cols & !r_reach) != 0 {
            return None;
        }
        if r_next == 0 {
            next_forb |= right_cols;
        } else {
            next_forb |= right_cols & ((1u16 << r_next.trailing_zeros()) - 1);
            out_r[r_len] = (right_cols, r_next);
            r_len += 1;
        }
    }

    let mut l_len = 0usize;
    for &(left_cols, l_mask) in &st.l_list {
        let l_next = pat.propagate_left(l_mask);
        let l_reach = l_mask | (l_next >> 1);
        if (p_mask & left_cols & !l_reach) != 0 {
            return None;
        }
        if l_next == 0 {
            next_forb |= left_cols;
        } else {
            let max_l = 15 - l_next.leading_zeros();
            next_forb |= left_cols & !(((1u32 << (max_l + 1)) - 1) as u16);
            out_l[l_len] = (left_cols, l_next);
            l_len += 1;
        }
    }

    Some((next_forb, next_col1, r_len, l_len))
}

/// 最終行（row == n）でのパターン有効判定
fn is_valid_last_row(tables: &Tables, st: &NormState, pat: &RowPattern) -> bool {
    let forbidden = tables.all_mask & !st.allowed;
    let p_mask = pat.mask;
    if (p_mask & forbidden) != 0 {
        return false;
    }
    for &(right_cols, r_mask) in &st.r_list {
        let r_next = pat.propagate_right(r_mask);
        let r_reach = r_mask | (r_next << 1);
        if (p_mask & right_cols & !r_reach) != 0 {
            return false;
        }
    }
    for &(left_cols, l_mask) in &st.l_list {
        let l_next = pat.propagate_left(l_mask);
        let l_reach = l_mask | (l_next >> 1);
        if (p_mask & left_cols & !l_reach) != 0 {
            return false;
        }
    }
    true
}

/// 固定シード SplitMix64 疑似乱数生成器
struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

fn fmt_bits(mask: u16, n: usize) -> String {
    let mut s = String::with_capacity(n);
    for c in 0..n {
        if (mask & (1u16 << c)) != 0 {
            s.push('1');
        } else {
            s.push('.');
        }
    }
    s
}

fn fmt_side_list(list: &[(u16, u16)], n: usize) -> String {
    let items: Vec<String> = list
        .iter()
        .map(|&(side, mask)| format!("({}|{})", fmt_bits(side, n), fmt_bits(mask, n)))
        .collect();
    format!("[{}]", items.join(", "))
}

fn print_state(label: &str, st: &NormState, n: usize, all_mask: u16) {
    let forb = all_mask & !st.allowed;
    println!(
        "    {}: col1={} forb={} allowed={} | r({})={} | l({})={}",
        label,
        fmt_bits(st.col1, n),
        fmt_bits(forb, n),
        fmt_bits(st.allowed, n),
        st.r_list.len(),
        fmt_side_list(&st.r_list, n),
        st.l_list.len(),
        fmt_side_list(&st.l_list, n),
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: nerode_diag <n> <row>");
        eprintln!("Example: nerode_diag 8 5");
        std::process::exit(1);
    }
    let n: usize = args[1].parse().expect("n must be an integer (1..=13)");
    let target_row: usize = args[2].parse().expect("row must be an integer (1..n)");
    assert!(target_row >= 1 && target_row < n, "1 <= row < n を指定してください");

    let total_start = Instant::now();
    let tables = Tables::new(n);

    // 1. 通常の前向き DP（左右反転正規化あり）で target_row まで進める
    let mut cur_states: Vec<NormState> = vec![NormState {
        allowed: tables.all_mask,
        col1: 0,
        r_list: Vec::new(),
        l_list: Vec::new(),
    }];

    for r in 1..=target_row {
        let t0 = Instant::now();
        let chunk_maps: Vec<HashMap<NormState, ()>> = cur_states
            .par_chunks(1024)
            .map(|chunk| {
                let mut local = HashMap::new();
                let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
                let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
                for st in chunk {
                    for pat in &tables.patterns {
                        if let Some((nf, nc1, r_len, l_len)) =
                            step_state(&tables, st, pat, &mut tmp_r, &mut tmp_l)
                        {
                            let ns = canonicalize_state(
                                &tables,
                                nf,
                                nc1,
                                &tmp_r[..r_len],
                                &tmp_l[..l_len],
                                &pat.add_r[..pat.add_r_len],
                                &pat.add_l[..pat.add_l_len],
                                true,
                            );
                            local.insert(ns, ());
                        }
                    }
                }
                local
            })
            .collect();

        let mut merged = HashMap::new();
        for m in chunk_maps {
            for (k, _) in m {
                merged.insert(k, ());
            }
        }
        cur_states = merged.into_keys().collect();
        eprintln!(
            "  [Forward row {:>2}/{:>2}] states: {:>8} ({:.2}s)",
            r,
            n,
            cur_states.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    let target_states = cur_states;
    let num_target = target_states.len();

    // 2. 残りの行（target_row + 1 ..= n）で左右反転なしの遷移 DAG を構築し、後ろ向き DP で指紋計算
    //    左右反転同値も判定できるよう、target_states とその鏡像を両方シードにする
    let mut layers: Vec<Vec<NormState>> = Vec::new();
    let mut layer_maps: Vec<HashMap<NormState, usize>> = Vec::new();

    {
        let mut map0: HashMap<NormState, usize> = HashMap::with_capacity(num_target * 2);
        let mut vec0: Vec<NormState> = Vec::with_capacity(num_target * 2);
        for st in &target_states {
            if !map0.contains_key(st) {
                let id = vec0.len();
                map0.insert(st.clone(), id);
                vec0.push(st.clone());
            }
            let mir = mirror_state(&tables, st);
            if !map0.contains_key(&mir) {
                let id = vec0.len();
                map0.insert(mir.clone(), id);
                vec0.push(mir);
            }
        }
        layers.push(vec0);
        layer_maps.push(map0);
    }

    // 遷移先インデックスを保持せず、後ろ向き DP 時に再計算する（メモリ節約）
    // 必要なのは row = target_row .. n-1 の各層の状態集合
    for r in (target_row + 1)..n {
        let t0 = Instant::now();
        let prev = layers.last().unwrap();
        let chunk_maps: Vec<HashMap<NormState, ()>> = prev
            .par_chunks(1024)
            .map(|chunk| {
                let mut local = HashMap::new();
                let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
                let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
                for st in chunk {
                    for pat in &tables.patterns {
                        if let Some((nf, nc1, r_len, l_len)) =
                            step_state(&tables, st, pat, &mut tmp_r, &mut tmp_l)
                        {
                            let ns = canonicalize_state(
                                &tables,
                                nf,
                                nc1,
                                &tmp_r[..r_len],
                                &tmp_l[..l_len],
                                &pat.add_r[..pat.add_r_len],
                                &pat.add_l[..pat.add_l_len],
                                false, // 未来の厳密な振る舞い比較のため左右反転なし
                            );
                            local.insert(ns, ());
                        }
                    }
                }
                local
            })
            .collect();

        let mut map = HashMap::new();
        let mut vec = Vec::new();
        for m in chunk_maps {
            for (k, _) in m {
                if !map.contains_key(&k) {
                    let id = vec.len();
                    map.insert(k.clone(), id);
                    vec.push(k);
                }
            }
        }
        eprintln!(
            "  [Suffix DAG row {:>2}/{:>2}] raw states: {:>8} ({:.2}s)",
            r,
            n,
            vec.len(),
            t0.elapsed().as_secs_f64()
        );
        layers.push(vec);
        layer_maps.push(map);
    }

    // 3. 固定シードで各行・各パターンの 2 組のランダム重みを生成
    let mut rng1 = SplitMix64(0x1234_5678_9abc_def0);
    let mut rng2 = SplitMix64(0xfedc_ba98_7654_3210);
    let num_pats = tables.patterns.len();
    let mut w1 = vec![vec![0u64; num_pats]; n + 1];
    let mut w2 = vec![vec![0u64; num_pats]; n + 1];
    for r in 1..=n {
        for p in 0..num_pats {
            w1[r][p] = (rng1.next_u64() % (MOD1 - 1)) + 1;
            w2[r][p] = (rng2.next_u64() % (MOD2 - 1)) + 1;
        }
    }

    // 4. 後ろ向き DP: 最深層 (row = n - 1) の指紋を最終行 (row = n) から計算
    let last_layer = layers.last().unwrap();
    let t0 = Instant::now();
    let mut next_fp: Vec<(u64, u64)> = last_layer
        .par_iter()
        .map(|st| {
            let mut s1 = 0u64;
            let mut s2 = 0u64;
            for (p_idx, pat) in tables.patterns.iter().enumerate() {
                if is_valid_last_row(&tables, st, pat) {
                    s1 += w1[n][p_idx];
                    if s1 >= MOD1 {
                        s1 -= MOD1;
                    }
                    s2 += w2[n][p_idx];
                    if s2 >= MOD2 {
                        s2 -= MOD2;
                    }
                }
            }
            (s1, s2)
        })
        .collect();
    eprintln!(
        "  [Backward row {:>2}/{:>2}] computed {} fingerprints ({:.2}s)",
        n - 1,
        n,
        next_fp.len(),
        t0.elapsed().as_secs_f64()
    );

    // layer_idx = layers.len() - 2 だけ下がって target_row まで逆算
    for layer_idx in (0..layers.len() - 1).rev() {
        let row_num = target_row + layer_idx;
        let next_row_num = row_num + 1;
        let t0 = Instant::now();
        let cur_layer = &layers[layer_idx];
        let next_map = &layer_maps[layer_idx + 1];

        let cur_fp: Vec<(u64, u64)> = cur_layer
            .par_iter()
            .map(|st| {
                let mut tmp_r = [(0u16, 0u16); MAX_ACTIVE];
                let mut tmp_l = [(0u16, 0u16); MAX_ACTIVE];
                let mut s1 = 0u64;
                let mut s2 = 0u64;
                for (p_idx, pat) in tables.patterns.iter().enumerate() {
                    if let Some((nf, nc1, r_len, l_len)) =
                        step_state(&tables, st, pat, &mut tmp_r, &mut tmp_l)
                    {
                        let ns = canonicalize_state(
                            &tables,
                            nf,
                            nc1,
                            &tmp_r[..r_len],
                            &tmp_l[..l_len],
                            &pat.add_r[..pat.add_r_len],
                            &pat.add_l[..pat.add_l_len],
                            false,
                        );
                        let nid = next_map[&ns];
                        let (f1, f2) = next_fp[nid];
                        s1 = (s1 + (w1[next_row_num][p_idx] * f1) % MOD1) % MOD1;
                        s2 = (s2 + (w2[next_row_num][p_idx] * f2) % MOD2) % MOD2;
                    }
                }
                (s1, s2)
            })
            .collect();
        eprintln!(
            "  [Backward row {:>2}/{:>2}] computed {} fingerprints ({:.2}s)",
            row_num,
            n,
            cur_fp.len(),
            t0.elapsed().as_secs_f64()
        );
        next_fp = cur_fp;
    }

    // 5. target_states の指紋を集計（厳密一致 & 左右反転込み一致）
    let map0 = &layer_maps[0];
    let mut exact_groups: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
    let mut sym_groups: HashMap<((u64, u64), (u64, u64)), Vec<usize>> = HashMap::new();

    for (idx, st) in target_states.iter().enumerate() {
        let id = map0[st];
        let fp = next_fp[id];
        exact_groups.entry(fp).or_default().push(idx);

        let mir = mirror_state(&tables, st);
        let mir_id = map0[&mir];
        let mir_fp = next_fp[mir_id];
        let sym_key = if fp <= mir_fp {
            (fp, mir_fp)
        } else {
            (mir_fp, fp)
        };
        sym_groups.entry(sym_key).or_default().push(idx);
    }

    let exact_unique = exact_groups.len();
    let sym_unique = sym_groups.len();

    // 親キーが同じ（col1 だけ違う）同値ペアと、親キーが違う同値ペアの内訳も集計
    let mut same_parent_coll = 0usize;
    let mut diff_parent_coll = 0usize;
    let mut sample_same_parent: Vec<(usize, usize)> = Vec::new();
    let mut sample_diff_parent: Vec<(usize, usize)> = Vec::new();
    let mut sample_any: Vec<(usize, usize, bool)> = Vec::new();

    for indices in sym_groups.values() {
        if indices.len() <= 1 {
            continue;
        }
        let first = &target_states[indices[0]];
        for &other_idx in &indices[1..] {
            let other = &target_states[other_idx];
            let same_parent = first.allowed == other.allowed
                && first.r_list == other.r_list
                && first.l_list == other.l_list;
            if same_parent {
                same_parent_coll += 1;
                if sample_same_parent.len() < 5 {
                    sample_same_parent.push((indices[0], other_idx));
                }
            } else {
                diff_parent_coll += 1;
                if sample_diff_parent.len() < 5 {
                    sample_diff_parent.push((indices[0], other_idx));
                }
            }
            if sample_any.len() < 5 {
                sample_any.push((indices[0], other_idx, same_parent));
            }
        }
    }

    println!("\n=== Myhill-Nerode Equivalence Diagnosis (n={}, row={}, rem={}) ===", n, target_row, n - target_row);
    println!("  Elapsed time                          : {:.2}s", total_start.elapsed().as_secs_f64());
    println!("  Current reachable states              : {}", num_target);
    println!("  Unique fingerprints (exact)           : {} (reduction: {:.4}x)", exact_unique, (num_target as f64) / (exact_unique as f64));
    println!("  Unique fingerprints (incl. LR-mirror) : {} (reduction: {:.4}x)", sym_unique, (num_target as f64) / (sym_unique as f64));
    println!(
        "  Redundant states breakdown            : total={} (same_parent_diff_col1={}, diff_parent={})",
        num_target - sym_unique,
        same_parent_coll,
        diff_parent_coll
    );

    if sample_any.is_empty() {
        println!("\n  No equivalent duplicate pairs found! Current representation is minimal.");
    } else {
        println!("\n--- Sample Equivalent Pairs (up to 5) ---");
        for (k, &(i1, i2, same_p)) in sample_any.iter().enumerate() {
            println!(
                "  Pair #{} ({}):",
                k + 1,
                if same_p {
                    "same parent, different col1"
                } else {
                    "different parent"
                }
            );
            print_state("A", &target_states[i1], n, tables.all_mask);
            print_state("B", &target_states[i2], n, tables.all_mask);
        }
        if !sample_diff_parent.is_empty() && sample_any.iter().all(|x| x.2) {
            println!("\n--- Additional Different-Parent Equivalent Pairs (up to 5) ---");
            for (k, &(i1, i2)) in sample_diff_parent.iter().enumerate() {
                println!("  Diff-Parent Pair #{}:", k + 1);
                print_state("A", &target_states[i1], n, tables.all_mask);
                print_state("B", &target_states[i2], n, tables.all_mask);
            }
        }
    }
}
