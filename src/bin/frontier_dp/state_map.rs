use crate::math::{
    FullState, KEY_MAX_EXT_BYTES, Mod3, Ways, packed_ext_bytes20, unpack_bytes_to_full_state,
    unpack_state_meta,
};

/// 固定長チャンクアリーナ（`Vec` 倍々成長の余剰容量・realloc コピーを排除）
/// 1 チャンク = `1 << SHIFT` 要素。アクセスは `i >> SHIFT`, `i & MASK` のビット演算のみ。
pub(crate) struct ChunkedVec<T, const SHIFT: usize> {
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
    pub(crate) fn len(&self) -> usize {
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
    pub(crate) fn copy_to(&self, off: usize, dst: &mut [T]) {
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
    pub(crate) unsafe fn get_unchecked(&self, idx: usize) -> T {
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
pub(crate) const STATE_CHUNK_SHIFT: usize = 12;
/// 外部バイトチャンクシフト（1 チャンク = 64 KB / シャード）
pub(crate) const BYTE_CHUNK_SHIFT: usize = 16;

/// シャード別ローカルバッチのコンパクト要素（32B for [u32; 3], 24B for u32）
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BatchItem<W: Ways> {
    meta: u64,
    hash: u64,
    ways: W,
    ext_off: u16,
    ext_len: u8,
}

const _: () = assert!(std::mem::size_of::<BatchItem<u32>>() == 24);
const _: () = assert!(std::mem::size_of::<BatchItem<[u32; 3]>>() == 32);

/// シャード別ローカルバッチ（固定長 BatchItem + 実バイト長のみ格納する ext_buf）
pub(crate) struct ShardBatch<W: Ways> {
    pub(crate) items: Vec<BatchItem<W>>,
    pub(crate) ext_buf: Vec<u8>,
}

impl<W: Ways> ShardBatch<W> {
    const EXT_INIT_CAP: usize = BATCH_FLUSH * 16;

    pub(crate) fn new() -> Self {
        Self {
            items: Vec::with_capacity(BATCH_FLUSH),
            ext_buf: Vec::with_capacity(Self::EXT_INIT_CAP),
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, meta: u64, hash: u64, ext: &[u8], ways: W) {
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
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.items.clear();
        self.ext_buf.clear();
    }

    #[inline(always)]
    pub(crate) fn approx_bytes() -> usize {
        BATCH_FLUSH * std::mem::size_of::<BatchItem<W>>() + Self::EXT_INIT_CAP
    }
}

#[inline(always)]
pub(crate) fn hash_state_bytes(meta: u64, ext: &[u8]) -> u64 {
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

/// StateMap バケットの 8-bit ハッシュタグ + 24-bit インデックス (0 = 空, idx + 1)
/// シャード番号は bit 56..64、バケット添字は下位ビットを使うため、タグには独立な bit 48..56 を使用
const BUCKET_TAG_MASK: u32 = 0xFF00_0000;
const BUCKET_IDX_MASK: u32 = 0x00FF_FFFF;
const MAX_SHARD_STATES: usize = 0x00FF_FFFE;
/// シャード別ローカルバッファのバッチフラッシュ単位
pub(crate) const BATCH_FLUSH: usize = 64;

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
pub(crate) struct StateCore<W: Ways> {
    meta_lo: u32,
    meta_hi: u32,
    pub(crate) ways: W,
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
    pub(crate) fn meta(&self) -> u64 {
        (self.meta_lo as u64) | ((self.meta_hi as u64) << 32)
    }
}

const _: () = assert!(std::mem::size_of::<StateCore<u32>>() == 12);
const _: () = assert!(std::mem::size_of::<StateCore<[u32; 3]>>() == 20);
const _: () = assert!(std::mem::size_of::<StateCore<Mod3>>() == 20);

/// 完全 1 層状態マップ（固定長チャンクアリーナ使用）
/// - ハッシュテーブル本体 `buckets`（8-bit タグ + 24-bit idx+1）と `byte_offsets` は層完成後 (`freeze`) に即時解放
/// - 凍結後の状態本体はパディングゼロの `cores`（meta 8B + ways 12B/4B = 20B/12B）+ 可変長 20-bit バイト列
pub(crate) struct StateMap<W: Ways> {
    buckets: Vec<u32>,
    mask: usize,
    grow_at: usize,
    pub(crate) cores: ChunkedVec<StateCore<W>, STATE_CHUNK_SHIFT>,
    byte_offsets: ChunkedVec<u32, STATE_CHUNK_SHIFT>,
    pub(crate) ext_bytes: ChunkedVec<u8, BYTE_CHUNK_SHIFT>,
}

impl<W: Ways> StateMap<W> {
    pub(crate) fn new(initial_state_cap: usize) -> Self {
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
    pub(crate) fn len(&self) -> usize {
        self.cores.len()
    }

    #[inline(always)]
    pub(crate) fn bytes(&self) -> usize {
        self.buckets.capacity() * std::mem::size_of::<u32>()
            + self.cores.bytes()
            + self.byte_offsets.bytes()
            + self.ext_bytes.bytes()
    }

    /// 構築完了後に不要なバケットと byte_offsets を即時解放し、残りのチャンクアリーナ末尾のみ縮小する
    pub(crate) fn freeze(&mut self) {
        self.buckets = Vec::new();
        self.buckets.shrink_to_fit();
        self.byte_offsets = ChunkedVec::new();
        self.cores.shrink_last();
        self.ext_bytes.shrink_last();
    }

    /// 凍結後の逐次カーソル読み出し（`idx` は 0..len() の昇順、呼び出し側で `byte_cursor = 0` から進める）
    #[inline(always)]
    pub(crate) fn unpack_state_seq(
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
    pub(crate) fn add_state(
        &mut self,
        target_meta: u64,
        hash: u64,
        ext_slice: &[u8],
        ways: W,
        ctx: W::Ctx,
    ) {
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
    pub(crate) fn add_batch(&mut self, items: &[BatchItem<W>], ext_buf: &[u8], ctx: W::Ctx) {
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
                        if ext_len == 0 || self.ext_bytes.eq_slice(cand_off[i] as usize, ext_slice)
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
