use crate::math::{
    FullState, KEY_MAX_ENTRIES, KEY_MAX_EXT_BYTES, MAX_ACTIVE, MAX_PATTERNS, RowPattern, Tables,
    pack_l_entry, pack_list_entries20, pack_r_entry, pack_state_meta, rev_mask_shift,
};
use crate::state_map::hash_state_bytes;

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
pub(crate) fn dedup_side_list(arr: &mut [(u16, u16)], filters: &mut [u16], len: usize) -> usize {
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
pub(crate) fn pext_u32_sw(val: u32, mut mask: u32) -> u32 {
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
pub(crate) fn pext_u32(val: u32, mask: u32) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    unsafe {
        std::arch::x86_64::_pext_u32(val, mask)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        pext_u32_sw(val, mask)
    }
}

/// 状態 (forbidden, col1, r_list, l_list) を厳密正規化し、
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

/// ワーカースレッドごとに再利用する正規化・パッキング用スクラッチバッファ
pub(crate) struct KeyScratch {
    r_buf: [(u16, u16); MAX_ACTIVE],
    l_buf: [(u16, u16); MAX_ACTIVE],
    r_filters: [u16; MAX_ACTIVE],
    l_filters: [u16; MAX_ACTIVE],
    rr_buf: [(u16, u16); KEY_MAX_ENTRIES],
    rl_buf: [(u16, u16); KEY_MAX_ENTRIES],
    entries: [u32; KEY_MAX_ENTRIES],
    pub(crate) ext_data: [u8; KEY_MAX_EXT_BYTES],
}

impl KeyScratch {
    pub(crate) fn new() -> Self {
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
fn reverse_side_list(src: &[(u16, u16)], rev_shift: u32, dst: &mut [(u16, u16); KEY_MAX_ENTRIES]) {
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

/// 状態 (forbidden, col1, r_list, l_list) を厳密正規化＋死列座標圧縮し、
/// 圧縮後幅 `eff_w` での左右反転正規化済み `(meta, hash, ext_len)` を返す（外部バイト列は `scratch.ext_data[..ext_len]` に格納）
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_canonical_key(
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
                cmp = if scratch.rr_buf[i] < scratch.r_buf[i] {
                    -1
                } else {
                    1
                };
                break;
            }
        }
        if cmp == 0 {
            for i in 0..l_len {
                if scratch.rl_buf[i] != scratch.l_buf[i] {
                    cmp = if scratch.rl_buf[i] < scratch.l_buf[i] {
                        -1
                    } else {
                        1
                    };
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
pub(crate) fn advance_state_common(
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
pub(crate) fn advance_state_valid(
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
pub(crate) fn count_last_row_slice(
    allowed: u16,
    r_list: &[(u16, u16)],
    l_list: &[(u16, u16)],
) -> u64 {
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

/// 残り 2 行の一括評価（u64 合計を返してから最後に 1 回だけ mod 乗算する）
#[inline(always)]
pub(crate) fn eval_penultimate_u64(tables: &Tables, state: &FullState) -> u64 {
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
