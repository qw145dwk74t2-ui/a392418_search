use rayon::prelude::*;
use std::env;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// アクティブな追跡点の最大数（n <= 11 で最大 2*(n-1) <= 20）
const MAX_ACTIVE: usize = 20;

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
    /// next_r[pat_idx * mask_stride + mask] = 行パターン pat_idx を置いたときの右下到達可能マスク更新値
    next_r: Vec<u16>,
    /// next_l[pat_idx * mask_stride + mask] = 行パターン pat_idx を置いたときの左下到達可能マスク更新値
    next_l: Vec<u16>,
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
            let rev = reverse_mask(mask, n);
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
                let rev = reverse_mask(mask, n);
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

                // c1 の右下: c2 が壁になるため [c1, c2 - 1]
                {
                    let right_cols = all_mask & !((1u16 << (c1 + 1)) - 1);
                    let init_r = ((1u16 << c2) - 1) & !((1u16 << c1) - 1);
                    add_r[add_r_len] = (right_cols, init_r);
                    add_r_len += 1;
                }
                // c2 の右下: c2 < n - 1 なら [c2, n - 1]
                if c2 + 1 < n {
                    let right_cols = all_mask & !((1u16 << (c2 + 1)) - 1);
                    let init_r = all_mask & !((1u16 << c2) - 1);
                    add_r[add_r_len] = (right_cols, init_r);
                    add_r_len += 1;
                }

                // c1 の左下: c1 > 0 なら [0, c1]
                if c1 > 0 {
                    let left_cols = (1u16 << c1) - 1;
                    let init_l = (1u16 << (c1 + 1)) - 1;
                    add_l[add_l_len] = (left_cols, init_l);
                    add_l_len += 1;
                }
                // c2 の左下: c1 が壁になるため [c1 + 1, c2]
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

                // 右方向（上位ビット方向）への到達可能伝播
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

                // 左方向（下位ビット方向）への到達可能伝播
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
    /// (side_cols_mask, reach_mask)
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

    // forbidden が増えた場合のみ既存エントリをインプレースで圧縮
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

    // 新しい行の点を追加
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

    // 1点配置で有効な列マスクを計算（0点配置の 1 通りは常に有効）
    let mut valid1 = allowed;
    for &(right_cols, r_mask) in r_list {
        let min_r = r_mask.trailing_zeros();
        valid1 &= !(right_cols & ((1u16 << min_r) - 1));
    }
    for &(left_cols, l_mask) in l_list {
        let max_l = 15 - l_mask.leading_zeros();
        valid1 &= !(left_cols & !((1u16 << (max_l + 1)) - 1));
    }

    // 0点配置 (1) + 1点配置 (valid1.count_ones())
    let mut total = 1u64 + valid1.count_ones() as u64;

    // 2点配置 (c1 < c2): 両方 valid1 に含まれる必要がある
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

        // 右下制約: c1 >= c_u の点 u について、c1 が壁になるため r_mask に c1 < x <= c2 が必要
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

        // 左下制約: c1 < c_u かつ c2 <= c_u の点 u について、c2 が壁になるため l_mask に c1 <= x < c2 が必要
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

/// 最後から2行目（row == n - 2）専用の高速評価関数:
/// 次が最終行であるため、(side_cols & allowed & !mask) == 0 なエントリ（最終行を絶対にブロックしない点）を即座に除外する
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
                // right_cols の全列が r_next に含まれるなら最終行では絶対にブロックしない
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

        // allowed で絞ったうえで実際にブロックし得るエントリだけを残す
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

/// 通常の再帰 DFS（すでに左右非対称になった状態用、分岐オーバーヘッドなし）
fn dfs(tables: &Tables, row: usize, state: &State) -> u64 {
    if row + 2 == tables.n {
        return eval_penultimate_row(tables, state);
    }
    if row + 1 == tables.n {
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
            total += dfs(tables, row + 1, &next_state);
        }
    }
    total
}

/// 左右対称状態からの再帰 DFS
fn dfs_sym(tables: &Tables, row: usize, state: &State) -> u64 {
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
                total += dfs_sym(tables, row + 1, &next_state);
            } else {
                total += 2 * dfs(tables, row + 1, &next_state);
            }
        }
    }
    total
}

/// n x n グリッドグラフにおける相互可視集合の総数（OEIS A392418）を計算する
fn solve(n: usize, show_progress: bool) -> u64 {
    let tables = Tables::new(n);
    let init = State::empty();

    if n == 1 {
        return count_last_row_sym(&tables, &init);
    }
    if n == 2 {
        return dfs_sym(&tables, 0, &init);
    }

    // 並列化の粒度を細かくするため、最初の2行を展開して Rayon で並列探索する
    // 各タスクは (state, is_sym, weight) を持つ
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

    // 負荷分散のため、配置点が少なく重くなりやすいタスクを先に投入する
    frontier.sort_unstable_by_key(|(st, _, _)| st.col1.count_ones());

    let total_tasks = frontier.len();
    let completed = AtomicUsize::new(0);
    let start_time = Instant::now();
    let last_report = Mutex::new(start_time);

    if show_progress {
        eprintln!(
            "[n={}] Starting search: {} tasks on {} threads",
            n,
            total_tasks,
            rayon::current_num_threads()
        );
    }

    frontier
        .into_par_iter()
        .map(|(st, is_sym, weight)| {
            let cnt = if is_sym {
                dfs_sym(&tables, split_depth, &st)
            } else {
                dfs(&tables, split_depth, &st)
            };

            if show_progress {
                let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if done == total_tasks || done % 4 == 0 {
                    if let Ok(mut last) = last_report.try_lock() {
                        let now = Instant::now();
                        if done == total_tasks || now.duration_since(*last).as_secs() >= 10 {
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

            cnt * weight
        })
        .sum()
}

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() >= 2 {
        let n: usize = args[1]
            .parse()
            .expect("引数には 1〜11 の整数を指定してください");
        let start = Instant::now();
        let ans = solve(n, true);
        let elapsed = start.elapsed();
        println!("n = {}: {} (elapsed: {:.4}s)", n, ans, elapsed.as_secs_f64());
        return;
    }

    let known: [(usize, u64); 8] = [
        (1, 2),
        (2, 15),
        (3, 190),
        (4, 3771),
        (5, 109812),
        (6, 4387638),
        (7, 229485587),
        (8, 15185299528),
    ];

    println!(
        "OEIS A392418 verification (native + zero-copy + penultimate opt, threads: {})",
        rayon::current_num_threads()
    );
    println!("{:-<66}", "");
    println!(
        "{:<4} | {:>14} | {:>14} | {:<8} | {:>10}",
        "n", "Computed", "Expected", "Status", "Time"
    );
    println!("{:-<66}", "");

    let mut all_ok = true;
    for &(n, expected) in &known {
        let start = Instant::now();
        let computed = solve(n, false);
        let elapsed = start.elapsed();
        let ok = computed == expected;
        if !ok {
            all_ok = false;
        }
        println!(
            "{:<4} | {:>14} | {:>14} | {:<8} | {:>9.4}s",
            n,
            computed,
            expected,
            if ok { "OK" } else { "MISMATCH" },
            elapsed.as_secs_f64()
        );
    }
    println!("{:-<66}", "");

    if !all_ok {
        eprintln!("Verification FAILED!");
        std::process::exit(1);
    }
    println!("All values (n=1..8) matched 100%!");
}
