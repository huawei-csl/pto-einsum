#pragma once
#include "pto_einsum_utils.h"

namespace pto_einsum {

// 1. Transpose input/output (Vector core). TTRANS hardware tile transpose
// (vnchwconv) for 2D non-identity permutations; TLOAD/TSTORE tiled copy for
// identity permutations.

// Width budget (elems/row) for one GM->GM copy chunk through UB. A hardcoded 128
// was far too small: at fp16 that is a 256-byte DMA per chunk, so a wide contiguous
// run is split into many minuscule transfers, each carrying a full RAW/WAR pipe sync
// — starving the MTE engine (measured: the strided-gather input transpose is gather-DMA-bound,
// and a single wide chunk is ~2.9x faster on wide inner runs). Size the copy tile to
// the run width, capped here to a fixed UB byte budget (~16 KB: 8192 fp16 / 4096 fp32
// elems) so a single UB tile stays modest. Narrow runs (e.g. head_dim) size below the
// cap and see no change; that is correct — they were never DMA-starved.
template <typename data_T>
AICORE inline constexpr unsigned copy_tile_cap() { return 16384u / sizeof(data_T); }

// Copy one chunk (a single row, <= TILE_COLS wide with valid extent `w`) from GM
// `src` to GM `dst` through a reused UB tile, with the RAW (load->store) and WAR
// (store->next-load) pipe sync. This is the shared inner body of the three GM->GM
// copy paths below (identity copy, padded copy, batched padded copy); only their
// address arithmetic and chunking differ, so they each set up the UB tile once and
// drive this per chunk.
template <typename data_T, unsigned TILE_COLS, typename TileT>
AICORE inline void copy_chunk_through_ub(TileT& ubTile, __gm__ const data_T* src, __gm__ data_T* dst, unsigned w) {
    using GlobalData = GlobalTensor<data_T, pto::Shape<1, 1, 1, 1, TILE_COLS>, pto::Stride<1, 1, 1, TILE_COLS, 1>>;
    ubTile.SetValidRow(1);
    ubTile.SetValidCol(w);
    GlobalData sg(const_cast<__gm__ data_T*>(src));
    GlobalData dg(dst);

    TLOAD(ubTile, sg);

    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);   // RAW: store waits its load
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    TSTORE(dg, ubTile);

    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);   // WAR: next load reuses ubTile
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}

// Identity copy: TLOAD src → TSTORE dst as flat 1D chunks through UB (src and
// dst share the same layout). Caller distributes the [start, end) range.
template <typename data_T, typename CONFIG_T>
AICORE inline void transpose_copy_inline(__gm__ const data_T* src, __gm__ data_T* dst, unsigned start, unsigned end) {
    constexpr unsigned TILE_COLS = copy_tile_cap<data_T>();  // wide chunk; SetValidCol clamps the tail
    using TileData = Tile<TileType::Vec, data_T, 1, TILE_COLS, BLayout::RowMajor, -1, -1>;

    TileData ubTile(1, TILE_COLS);
    TASSIGN(ubTile, 0x0);

    for (unsigned i = start; i < end; i += TILE_COLS) {
        unsigned chunk = ((i + TILE_COLS) <= end) ? TILE_COLS : (end - i);
        copy_chunk_through_ub<data_T, TILE_COLS>(ubTile, src + i, dst + i, chunk);
    }
}

// Row-padded copy for an identity-permutation input that feeds the Cube: the
// contiguous [nrows, rowW] source is copied into a [nrows, dstStride] destination
// (dstStride >= rowW; the pad columns rowW..dstStride are pre-zeroed by the
// caller). Used by the fused kernel for the input0 transpose when the contraction
// C is padded to K. Rows are distributed across the vector lanes.
template <typename data_T>
AICORE inline void padded_copy_inline(__gm__ const data_T* src, __gm__ data_T* dst,
                                      unsigned nrows, unsigned rowW, unsigned dstStride,
                                      unsigned lane, unsigned nlanes) {
    constexpr unsigned TILE_COLS = copy_tile_cap<data_T>();
    using TileData = Tile<TileType::Vec, data_T, 1, TILE_COLS, BLayout::RowMajor, -1, -1>;

    TileData ubTile(1, TILE_COLS);
    TASSIGN(ubTile, 0x0);

    unsigned chunk = (nrows + nlanes - 1) / nlanes;
    unsigned r0 = lane * chunk;
    unsigned r1 = (r0 + chunk) < nrows ? (r0 + chunk) : nrows;

    for (unsigned r = r0; r < r1; r++) {
        for (unsigned c = 0; c < rowW; c += TILE_COLS) {
            unsigned w = (c + TILE_COLS) <= rowW ? TILE_COLS : (rowW - c);
            copy_chunk_through_ub<data_T, TILE_COLS>(ubTile, src + r * rowW + c, dst + r * dstStride + c, w);
        }
    }
}

// Batched row-padded copy for an identity input1 feeding the Cube when the
// contraction C is padded to K. The canonical input1 is a contiguous [I, C, L1]
// stack (batch stride C*L1), but the Cube reads each batch as a [K, L1] block
// (batch stride dstBatchStride = K*L1) with the K-C tail rows zero (pre-zeroed by
// the caller). Each batch's C valid rows are copied to the front of its K-row
// slot; a plain contiguous copy would mis-stride the batches. The I*C source rows
// are distributed across the vector lanes.
template <typename data_T>
AICORE inline void batched_pad_copy_inline(__gm__ const data_T* src, __gm__ data_T* dst,
                                           unsigned nbatch, unsigned rows, unsigned rowW,
                                           unsigned dstBatchStride, unsigned lane, unsigned nlanes) {
    constexpr unsigned TILE_COLS = copy_tile_cap<data_T>();
    using TileData = Tile<TileType::Vec, data_T, 1, TILE_COLS, BLayout::RowMajor, -1, -1>;

    TileData ubTile(1, TILE_COLS);
    TASSIGN(ubTile, 0x0);

    unsigned totalRows = nbatch * rows;
    unsigned chunk = (totalRows + nlanes - 1) / nlanes;
    unsigned g0 = lane * chunk;
    unsigned g1 = (g0 + chunk) < totalRows ? (g0 + chunk) : totalRows;

    for (unsigned g = g0; g < g1; g++) {
        unsigned i = g / rows;       // batch
        unsigned c = g - i * rows;   // row within the batch's C valid rows
        for (unsigned col = 0; col < rowW; col += TILE_COLS) {
            unsigned w = (col + TILE_COLS) <= rowW ? TILE_COLS : (rowW - col);
            copy_chunk_through_ub<data_T, TILE_COLS>(
                ubTile, src + g * rowW + col, dst + i * dstBatchStride + c * rowW + col, w);
        }
    }
}

// Pure constexpr slot-padding geometry shared by transpose_inline and its 2D/N-D
// helpers (and pinned by transpose_pad_selftest below). When PAD is active, every
// PAD_INNER contiguous elements of the logical transposed output land at the front
// of a PAD_STRIDE-wide slot in dst:
//   dst_offset(idx) = (idx / PAD_INNER) * PAD_STRIDE + (idx % PAD_INNER).
// This unifies single-axis and multi-axis C/L1 padding (input0 K!=C, input1 B_PADDED,
// and batched input1 K!=C where PAD_INNER=C*L1, PAD_STRIDE=K*L1) as well as zero-
// contraction C=1, K=16 transposes where PAD_INNER < to_shape[dims-1].
template <typename CONFIG_T, unsigned PAD_INNER, unsigned PAD_STRIDE>
struct TransposePadGeom {
    static constexpr unsigned dims = CONFIG_T::dims;
    static constexpr unsigned inner = CONFIG_T::to_shape[dims - 1];
    static constexpr bool pad = (PAD_INNER > 0u) && (PAD_STRIDE > PAD_INNER);
    static constexpr bool elem_pad = pad && (PAD_INNER < inner);

    // 2D non-identity (to_shape = [srcCols, srcRows], inner = srcRows):
    static constexpr unsigned dpad_2d =
        (pad && !elem_pad && PAD_INNER == inner) ? PAD_STRIDE : inner;

    // N-D innermost-preserved copy (runs of `inner` elements):
    static constexpr unsigned runs_per_slot =
        (pad && !elem_pad && PAD_INNER % inner == 0u) ? (PAD_INNER / inner) : 1u;
    static constexpr unsigned copy_slot_stride = (pad && !elem_pad) ? PAD_STRIDE : inner;

    // N-D batched 2D transpose (trailing [A, Bb] blocks; dims >= 2):
    static constexpr unsigned A = (dims >= 2u) ? CONFIG_T::to_shape[dims - 2] : 1u;
    static constexpr unsigned Bb = inner;
    static constexpr unsigned block = A * Bb;
    static constexpr bool batched_pad_row = pad && !elem_pad && (PAD_INNER == Bb);
    static constexpr bool batched_pad_block =
        pad && !elem_pad && !batched_pad_row && (PAD_INNER % block == 0u);
    static constexpr unsigned batched_dst_rs = batched_pad_row ? PAD_STRIDE : Bb;
    static constexpr unsigned blocks_per_slot =
        batched_pad_block ? (PAD_INNER / block) : 1u;
    static constexpr unsigned batched_slot_stride =
        batched_pad_block ? PAD_STRIDE : (A * batched_dst_rs);

    static constexpr size_t dst_elems =
        pad ? (size_t)(CONFIG_T::N / PAD_INNER) * PAD_STRIDE : (size_t)CONFIG_T::N;
};

// Element-wise strided-destination transpose for non-identity configs whose inner
// pad unit is smaller than the innermost output axis (zero-contraction C=1, K=16 on
// a non-identity input0 such as `ij,ji->ij` or `sbd,b->bsd`). Every output element i
// (in to_shape row-major order) lands at dst[i * PAD_STRIDE]; the pad tail stays
// pre-zeroed. Lanes are aligned to LANE_GRAIN so cores never share a 512B cache line.
template <typename data_T, typename CONFIG_T, unsigned PAD_STRIDE>
AICORE inline void transpose_elem_pad_inline(__gm__ const data_T* src, __gm__ data_T* dst,
                                             unsigned lane, unsigned nlanes) {
    constexpr unsigned N = CONFIG_T::N;
    constexpr unsigned TILE_COLS = 32u / sizeof(data_T);
    using TileData = Tile<TileType::Vec, data_T, 1, TILE_COLS, BLayout::RowMajor, -1, -1>;
    using GlobalShape = pto::Shape<1, 1, 1, 1, -1>;
    using GlobalData = GlobalTensor<data_T, GlobalShape, pto::Stride<1, 1, 1, TILE_COLS, 1>>;

    constexpr unsigned tileBytes = TILE_COLS * sizeof(data_T);
    TileData ub0(1, 1), ub1(1, 1);
    TASSIGN(ub0, 0x0);
    TASSIGN(ub1, tileBytes);
    TileData* ub[2] = {&ub0, &ub1};

    constexpr unsigned LANE_GRAIN = 256u;
    unsigned chunk = (N + nlanes - 1) / nlanes;
    chunk = (chunk + LANE_GRAIN - 1) / LANE_GRAIN * LANE_GRAIN;
    unsigned i0 = lane * chunk;
    unsigned i1 = (i0 + chunk) < N ? (i0 + chunk) : N;
    if (i0 >= i1) return;

    PermOdometer<CONFIG_T, CONFIG_T::dims> odo;
    odo.init(i0);
    unsigned k = 0;
    for (unsigned i = i0; i < i1; ++i, odo.advance(), ++k) {
        unsigned p = k & 1u;
        event_t e_raw = p ? EVENT_ID1 : EVENT_ID0;
        event_t e_war = p ? EVENT_ID3 : EVENT_ID2;
        TileData& t = *ub[p];
        t.SetValidRow(1);
        t.SetValidCol(1);
        GlobalData sg(const_cast<__gm__ data_T*>(src + odo.base), GlobalShape(1));
        GlobalData dg(dst + (size_t)i * PAD_STRIDE, GlobalShape(1));

        if (k >= 2) wait_flag(PIPE_MTE3, PIPE_MTE2, e_war);
        TLOAD(t, sg);
        set_flag(PIPE_MTE2, PIPE_MTE3, e_raw);
        wait_flag(PIPE_MTE2, PIPE_MTE3, e_raw);
        TSTORE(dg, t);
        set_flag(PIPE_MTE3, PIPE_MTE2, e_war);
    }
    if (k >= 1) wait_flag(PIPE_MTE3, PIPE_MTE2, ((k - 1) & 1u) ? EVENT_ID3 : EVENT_ID2);
    if (k >= 2) wait_flag(PIPE_MTE3, PIPE_MTE2, ((k - 2) & 1u) ? EVENT_ID3 : EVENT_ID2);
}

// 2D transpose using the TTRANS hardware tile op (vnchwconv). TTRANS transposes
// a RowMajor src UB tile into a dst UB tile via a scratch tmp tile; it is general
// over the valid extents (any validRow x validCol) for our b32/b16 dtypes. The
// only structural requirement is that the three tiles fit in UB, so large tensors
// are blocked.
//
// TTRANS takes its fast HW path only when srcStride % (32/sizeof) == 0 and
// dstStride % 16 == 0 (else it falls back internally to a scalar transpose). The
// strides are the *UB tile row-strides*, which we control, so we pad the tile
// widths to always hit the HW path; the logical dims can be arbitrary.
template <typename data_T, typename CONFIG_T, unsigned PAD_INNER = 0, unsigned PAD_STRIDE = 0>
AICORE inline void transpose_2d_inline(__gm__ const data_T* src, __gm__ data_T* dst,
                                       unsigned block_idx, unsigned block_num) {
    using PG = TransposePadGeom<CONFIG_T, PAD_INNER, PAD_STRIDE>;
    constexpr unsigned srcRows = CONFIG_T::from_shape[0];
    constexpr unsigned srcCols = CONFIG_T::from_shape[1];

    // Destination innermost row stride. The transposed output is [srcCols, srcRows]
    // with natural row stride srcRows. When slot-padding is active:
    //   - PAD_INNER == srcRows: each transposed row is padded to PAD_STRIDE;
    //   - PAD_INNER == srcRows * srcCols: all rows sit contiguously inside one
    //     PAD_STRIDE slot (e.g. 2-axis contraction `ij,ji->`), so dpad stays srcRows.
    // Zero-contraction PAD_INNER == 1 < srcRows is routed to transpose_elem_pad_inline.
    static_assert(!PG::pad || (PAD_INNER == srcRows) || (PAD_INNER == srcRows * srcCols),
                  "2D transpose: PAD_INNER must equal srcRows or srcRows*srcCols");
    constexpr unsigned dpad = PG::dpad_2d;

    // X sub-tile width for vnchwconv: 8 elems (fp32) / 16 elems (fp16).
    constexpr unsigned blk = 32u / sizeof(data_T);

    // Padded tile widths (= RowStride). srcTW is a multiple of blk so the src
    // RowStride satisfies the HW path; dstTW/tmpTW are multiples of 16 (which is
    // also 32-byte aligned for both fp32 and fp16) so the dst/tmp strides do too.
    constexpr unsigned srcTW = align_up(srcCols, blk);
    constexpr unsigned dstTW = align_up(srcRows, 16u);
    constexpr unsigned tmpTW = dstTW;

    constexpr unsigned srcBytes = srcRows * srcTW * sizeof(data_T);  // src tile (srcRows x srcTW)
    constexpr unsigned dstBytes = srcCols * dstTW * sizeof(data_T);  // dst tile (srcCols x dstTW)
    constexpr unsigned tmpBytes = srcCols * tmpTW * sizeof(data_T);  // tmp tile (srcCols x tmpTW)

    // Leave headroom under the 192 KB UB; whole-tensor TTRANS needs all 3 tiles.
    constexpr unsigned UB_BUDGET = 184u * 1024u;

    if constexpr (srcBytes + dstBytes + tmpBytes <= UB_BUDGET) {
        // Whole tensor fits in UB: one TTRANS over the full srcRows x srcCols.
        // Both GM transfers are a single (possibly strided) 2D move, so arbitrary
        // (even unaligned) dims work here. One tile == one unit of work, so only
        // one core runs it; these tensors are small by definition.
        if (block_idx != 0) {
            return;
        }
        using SrcShape = pto::Shape<1, 1, 1, srcRows, srcCols>;
        using SrcStride = pto::Stride<1, 1, 1, srcCols, 1>;
        using DstShape = pto::Shape<1, 1, 1, srcCols, srcRows>;
        using DstStride = pto::Stride<1, 1, 1, dpad, 1>;
        using SrcGlobal = GlobalTensor<data_T, SrcShape, SrcStride>;
        using DstGlobal = GlobalTensor<data_T, DstShape, DstStride>;

        using SrcTile = Tile<TileType::Vec, data_T, srcRows, srcTW, BLayout::RowMajor, -1, -1>;
        using DstTile = Tile<TileType::Vec, data_T, srcCols, dstTW, BLayout::RowMajor, -1, -1>;
        using TmpTile = Tile<TileType::Vec, data_T, srcCols, tmpTW, BLayout::RowMajor, -1, -1>;

        SrcTile srcTile(srcRows, srcCols);
        DstTile dstTile(srcCols, srcRows);
        TmpTile tmpTile(srcCols, tmpTW);
        TASSIGN(srcTile, 0);
        TASSIGN(dstTile, srcBytes);
        TASSIGN(tmpTile, srcBytes + dstBytes);

        SrcGlobal srcGlobal(const_cast<__gm__ data_T*>(src));
        DstGlobal dstGlobal(dst);

        TLOAD(srcTile, srcGlobal);

        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);   // RAW: transpose waits its load
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        TTRANS(dstTile, srcTile, tmpTile);

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);   // RAW: store waits the transpose
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        TSTORE(dstGlobal, dstTile);
        pipe_barrier(PIPE_ALL);  // one-shot drain (single tile, no next iteration)
    } else {
        // Too large for UB: TTRANS one BR x BC source block at a time, each a single
        // strided 2D load -> HW transpose -> strided 2D store. The block grid is
        // ceil'd, so boundary blocks are partial -- the DYNAMIC GM windows below carry
        // the real per-block rb/cb (not the padded BR/BC), transferring exactly the
        // valid region. Every block base address is 32-byte aligned (r0/c0 are
        // multiples of 64), and the GM↔UB transfers are element-granular ND copies, so
        // a non-16-aligned row stride (srcCols / dpad) only makes successive rows start
        // at sub-32B offsets, which the ND DMA handles -- arbitrary (unaligned) dims
        // work here, same as the fits-UB and N-D batched paths.
        constexpr unsigned BR = 64;
        constexpr unsigned BC = 64;
        constexpr unsigned subSrcTW = align_up(BC, blk);   // src sub-tile width  (RowStride)
        constexpr unsigned subDstTW = align_up(BR, 16u);   // dst/tmp sub-tile width (RowStride)

        // DYNAMIC GM windows carry the real per-block dims (rb/cb), not the padded
        // BR/BC -- a static window over-reads the source and over-writes neighbouring
        // output on partial (non-BR/BC-multiple) boundary blocks. Set per block below.
        using SrcShape = pto::Shape<1, 1, 1, -1, -1>;
        using SrcStride = pto::Stride<1, 1, 1, srcCols, 1>;
        using DstShape = pto::Shape<1, 1, 1, -1, -1>;
        using DstStride = pto::Stride<1, 1, 1, dpad, 1>;
        using SrcGlobal = GlobalTensor<data_T, SrcShape, SrcStride>;
        using DstGlobal = GlobalTensor<data_T, DstShape, DstStride>;

        using SrcTile = Tile<TileType::Vec, data_T, BR, subSrcTW, BLayout::RowMajor, -1, -1>;
        using DstTile = Tile<TileType::Vec, data_T, BC, subDstTW, BLayout::RowMajor, -1, -1>;
        using TmpTile = Tile<TileType::Vec, data_T, BC, subDstTW, BLayout::RowMajor, -1, -1>;

        constexpr unsigned subSrcBytes = BR * subSrcTW * sizeof(data_T);
        constexpr unsigned subDstBytes = BC * subDstTW * sizeof(data_T);
        SrcTile srcTile(BR, BC);
        DstTile dstTile(BC, BR);
        TmpTile tmpTile(BC, subDstTW);
        TASSIGN(srcTile, 0);
        TASSIGN(dstTile, subSrcBytes);
        TASSIGN(tmpTile, subSrcBytes + subDstBytes);

        // The BR x BC source blocks are independent (each is a self-contained
        // load -> TTRANS -> store), so the block grid is flattened into a 1D index
        // space and block-distributed across the Vec cores, mirroring how the Cube
        // matmul distributes its output-tile grid. Each core owns its own UB tiles.
        constexpr unsigned nBR = (srcRows + BR - 1) / BR;
        constexpr unsigned nBC = (srcCols + BC - 1) / BC;
        constexpr unsigned nBlocks = nBR * nBC;
        unsigned chunk = (nBlocks + block_num - 1) / block_num;
        unsigned bstart = block_idx * chunk;
        unsigned bend = (bstart + chunk) < nBlocks ? (bstart + chunk) : nBlocks;

        for (unsigned b = bstart; b < bend; b++) {
            unsigned r0 = (b / nBC) * BR;
            unsigned c0 = (b % nBC) * BC;
            unsigned rb = (srcRows - r0) < BR ? (srcRows - r0) : BR;
            unsigned cb = (srcCols - c0) < BC ? (srcCols - c0) : BC;

            // Load the rb x cb source block, transpose to cb x rb, store it.
            srcTile.SetValidRow(rb);
            srcTile.SetValidCol(cb);
            dstTile.SetValidRow(cb);
            dstTile.SetValidCol(rb);
            SrcGlobal sg(const_cast<__gm__ data_T*>(src + r0 * srcCols + c0), SrcShape(rb, cb));
            DstGlobal dg(dst + c0 * dpad + r0, DstShape(cb, rb));

            TLOAD(srcTile, sg);

            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);   // RAW: transpose waits its load
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            TTRANS(dstTile, srcTile, tmpTile);

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);   // RAW: store waits the transpose
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

            TSTORE(dg, dstTile);

            // WAR for the next block's reuse of the single src/dst/tmp UB tiles: the
            // next load must not clobber srcTile before this transpose read it, and
            // the next transpose must not clobber dst/tmp before this store read them.
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        }
    }
}

// ─── N-D non-identity transpose ──────────────────────────────────────────────
// The 2D TTRANS path above covers rank-2 operands; einsums with two or more
// batch axes (attention: bshd,bthd->bsht, …) need to permute a >2D operand into
// the canonical [batch, free, contract] matmul layout. Such a permutation always
// splits into one of two shapes, distinguished by the innermost output axis:
//
//   (a) innermost axis preserved (perm[dims-1] == dims-1): the contiguous inner
//       run is gathered to permuted outer slots — a strided copy, no transpose.
//   (b) innermost axis changes: the last two output axes form a 2D transpose for
//       every fixed setting of the leading (batch) axes — a batched TTRANS.
//
// Both read the (already emitted) `to_shape` (output extents) and `perm_strides`
// (source stride of each output axis): for any permutation the contiguous output
// block over the trailing axes maps to a strided source block, so dst stays the
// natural matmul layout and only the source side carries the permutation.
//
// The Cube matmul flattens all batch axes into one `n_inplace` already, so the
// contraction needs no change — only this marshalling did.

// Case (a): innermost-preserved strided gather. Each of the N/inner contiguous
// inner runs is copied (through UB) to its slot in dst; its source base offset is
// the mixed-radix sum of the outer indices times perm_strides.
// PAD_INNER/PAD_STRIDE express general slot padding: every PAD_INNER logical output
// elements (= runs_per_slot = PAD_INNER/inner consecutive runs) land contiguously at
// the front of a PAD_STRIDE-wide slot:
//   doff = (g / runs_per_slot) * PAD_STRIDE + (g % runs_per_slot) * inner.
// This handles single-axis and multi-axis input0 contract pad (C -> K), input1
// tile-col pad (L1 -> Na), and batched input1 row pad (C*L1 -> K*L1) uniformly.
// Runs are distributed across lanes aligned to slot and 512B cache-line boundaries.
template <typename data_T, typename CONFIG_T, unsigned PAD_INNER = 0, unsigned PAD_STRIDE = 0>
AICORE inline void transpose_nd_copy_inline(__gm__ const data_T* src, __gm__ data_T* dst,
                                            unsigned lane, unsigned nlanes) {
    using PG = TransposePadGeom<CONFIG_T, PAD_INNER, PAD_STRIDE>;
    constexpr unsigned dims  = CONFIG_T::dims;
    constexpr unsigned inner = CONFIG_T::to_shape[dims - 1];
    constexpr unsigned nouter = CONFIG_T::N / inner;
    static_assert(!PG::pad || (PAD_INNER >= inner && PAD_INNER % inner == 0u),
                  "ND copy transpose: PAD_INNER must be a positive multiple of innermost axis");
    constexpr unsigned runs_per_slot = PG::runs_per_slot;
    constexpr unsigned slot_stride   = PG::copy_slot_stride;
    // Size the copy tile to the contiguous inner run (capped): an inner run <= cap
    // moves as a single wide DMA instead of inner/128 tiny gated chunks. The tile
    // width must be 32-byte aligned (a RowMajor Vec tile requires it), so round the
    // run width up to the DMA granule; SetValidCol clamps the actual copied extent.
    constexpr unsigned TILE_COLS = (inner < copy_tile_cap<data_T>())
                                       ? align_up(inner, 32u / sizeof(data_T))
                                       : copy_tile_cap<data_T>();
    using TileData = Tile<TileType::Vec, data_T, 1, TILE_COLS, BLayout::RowMajor, -1, -1>;
    using GlobalData = GlobalTensor<data_T, pto::Shape<1, 1, 1, 1, TILE_COLS>,
                                    pto::Stride<1, 1, 1, TILE_COLS, 1>>;

    // Double-buffered GM->GM copy: ping-pong two UB tiles so the MTE2 load of chunk
    // k+1 overlaps the MTE3 store of chunk k. The single-buffer copy_chunk_through_ub
    // forces next-load-waits-this-store (WAR) every chunk, fully serialising the two
    // memory engines -- which is the bulk of the input transpose for the strided gather (each run
    // is a separate tiny gated DMA). Here the WAR wait is deferred two chunks (the
    // reload of a buffer waits only ITS own prior store), so loads run ahead of stores.
    // Mirrors the deep-matmul L1 pipeline idiom (parity p, e_raw/e_war, drain at end).
    constexpr unsigned tileBytes = TILE_COLS * sizeof(data_T);
    TileData ub0(1, TILE_COLS), ub1(1, TILE_COLS);
    TASSIGN(ub0, 0x0);          // two distinct UB buffers (offset = one tile apart) so
    TASSIGN(ub1, tileBytes);    // the ping-pong load/store do not alias
    TileData* ub[2] = {&ub0, &ub1};

    // Align lane spans to whole slots and 512B cache-line boundaries so adjacent
    // Vector cores never split a padded slot or clobber a shared cache line.
    constexpr unsigned slot_bytes = slot_stride * sizeof(data_T);
    constexpr unsigned slot_lowbit = slot_bytes & (~slot_bytes + 1u);
    constexpr unsigned slots_per_line = 512u / (slot_lowbit < 512u ? slot_lowbit : 512u);
    constexpr unsigned g_grain = runs_per_slot * slots_per_line;
    unsigned chunk = (nouter + nlanes - 1) / nlanes;
    chunk = (chunk + g_grain - 1) / g_grain * g_grain;
    unsigned g0 = lane * chunk;
    unsigned g1 = (g0 + chunk) < nouter ? (g0 + chunk) : nouter;
    if (g0 >= g1) return;

    // Odometer over the outer axes [0, dims-1): decode this lane's first flat index
    // once, then carry per step instead of a per-iteration mixed-radix div/mod.
    PermOdometer<CONFIG_T, dims - 1> odo;
    odo.init(g0);
    unsigned k = 0;   // flat chunk counter (drives the double-buffer parity)
    for (unsigned g = g0; g < g1; g++, odo.advance()) {
        __gm__ const data_T* s = src + odo.base;
        size_t doff = PG::pad
                          ? (size_t)(g / runs_per_slot) * slot_stride + (size_t)(g % runs_per_slot) * inner
                          : (size_t)g * inner;
        __gm__ data_T* d = dst + doff;
        for (unsigned c = 0; c < inner; c += TILE_COLS, k++) {
            unsigned w = (c + TILE_COLS) <= inner ? TILE_COLS : (inner - c);
            unsigned p = k & 1u;
            event_t e_raw = p ? EVENT_ID1 : EVENT_ID0;   // RAW: store waits its load
            event_t e_war = p ? EVENT_ID3 : EVENT_ID2;   // WAR: reload waits prior store
            TileData& t = *ub[p];
            t.SetValidRow(1);
            t.SetValidCol(w);
            GlobalData sg(const_cast<__gm__ data_T*>(s + c));
            GlobalData dg(d + c);

            if (k >= 2) wait_flag(PIPE_MTE3, PIPE_MTE2, e_war);   // this buffer free
            TLOAD(t, sg);
            set_flag(PIPE_MTE2, PIPE_MTE3, e_raw);
            wait_flag(PIPE_MTE2, PIPE_MTE3, e_raw);
            TSTORE(dg, t);
            set_flag(PIPE_MTE3, PIPE_MTE2, e_war);               // buffer free in 2 chunks
        }
    }
    // Drain the trailing WAR flags the last one/two chunks set but nothing consumed,
    // so no flag state leaks into subsequent kernel code.
    if (k >= 1) wait_flag(PIPE_MTE3, PIPE_MTE2, ((k - 1) & 1u) ? EVENT_ID3 : EVENT_ID2);
    if (k >= 2) wait_flag(PIPE_MTE3, PIPE_MTE2, ((k - 2) & 1u) ? EVENT_ID3 : EVENT_ID2);
}

// One fixed-size TTRANS of an [SR, SC] source block (row stride SRC_RS, unit col
// stride) into its [SC, SR] transpose written contiguously (row stride DST_RS).
// A parameterised extraction of transpose_2d_inline's "fits-UB" body: callers own
// the lane assignment (no block gating), so it runs the whole block on this lane.
template <typename data_T, unsigned SR, unsigned SC, unsigned SRC_RS, unsigned DST_RS>
AICORE inline void ttrans_block_inline(__gm__ const data_T* src, __gm__ data_T* dst) {
    constexpr unsigned blk = 32u / sizeof(data_T);
    constexpr unsigned srcTW = align_up(SC, blk);
    constexpr unsigned dstTW = align_up(SR, 16u);
    constexpr unsigned tmpTW = dstTW;
    constexpr unsigned srcBytes = SR * srcTW * sizeof(data_T);
    constexpr unsigned dstBytes = SC * dstTW * sizeof(data_T);
    constexpr unsigned tmpBytes = SC * tmpTW * sizeof(data_T);
    static_assert(srcBytes + dstBytes + tmpBytes <= 184u * 1024u,
                  "ND inner transpose block must fit in UB (this is the small per-batch "
                  "tile path; larger tiles take the blocked sub-tile path instead)");

    using SrcShape = pto::Shape<1, 1, 1, SR, SC>;
    using SrcStride = pto::Stride<1, 1, 1, SRC_RS, 1>;
    using DstShape = pto::Shape<1, 1, 1, SC, SR>;
    using DstStride = pto::Stride<1, 1, 1, DST_RS, 1>;
    using SrcGlobal = GlobalTensor<data_T, SrcShape, SrcStride>;
    using DstGlobal = GlobalTensor<data_T, DstShape, DstStride>;

    using SrcTile = Tile<TileType::Vec, data_T, SR, srcTW, BLayout::RowMajor, -1, -1>;
    using DstTile = Tile<TileType::Vec, data_T, SC, dstTW, BLayout::RowMajor, -1, -1>;
    using TmpTile = Tile<TileType::Vec, data_T, SC, tmpTW, BLayout::RowMajor, -1, -1>;

    SrcTile srcTile(SR, SC);
    DstTile dstTile(SC, SR);
    TmpTile tmpTile(SC, tmpTW);
    TASSIGN(srcTile, 0);
    TASSIGN(dstTile, srcBytes);
    TASSIGN(tmpTile, srcBytes + dstBytes);

    SrcGlobal srcGlobal(const_cast<__gm__ data_T*>(src));
    DstGlobal dstGlobal(dst);

    TLOAD(srcTile, srcGlobal);

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);   // RAW: transpose waits its load
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    TTRANS(dstTile, srcTile, tmpTile);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);   // RAW: store waits the transpose
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    TSTORE(dstGlobal, dstTile);
    pipe_barrier(PIPE_ALL);  // drain before this lane reuses the UB for its next batch
}

// Dynamic-extent single sub-block TTRANS for the *blocked* N-D path: transpose one
// [rb, cb] source sub-block (max BR x BC, row stride SRC_RS, unit col stride) into
// its [cb, rb] dst (row stride DST_RS). The valid extents rb/cb are runtime (the
// boundary sub-blocks of a per-batch [Bb, A] tile are partial). Self-contained
// (own UB tiles, internal PIPE_ALL drain), so the caller just loops work items --
// the blocked-path analogue of ttrans_block_inline.
//
// The GM windows carry the *real* dims (DYNAMIC Shape set to rb/cb), not the padded
// BR/BC tile size, so a partial sub-block transfers exactly its valid region -- a
// static BR x BC window would over-read the source and over-write neighbouring
// output rows (mirrors the matmul's "GM windows carry real dims", the matmul stage).
template <typename data_T, unsigned BR, unsigned BC, unsigned SRC_RS, unsigned DST_RS>
AICORE inline void ttrans_block_dyn_inline(__gm__ const data_T* src, __gm__ data_T* dst,
                                           unsigned rb, unsigned cb) {
    constexpr unsigned blk = 32u / sizeof(data_T);
    constexpr unsigned subSrcTW = align_up(BC, blk);   // src sub-tile width (RowStride)
    constexpr unsigned subDstTW = align_up(BR, 16u);   // dst/tmp sub-tile width (RowStride)
    constexpr unsigned subSrcBytes = BR * subSrcTW * sizeof(data_T);
    constexpr unsigned subDstBytes = BC * subDstTW * sizeof(data_T);
    static_assert(subSrcBytes + 2u * subDstBytes <= 184u * 1024u,
                  "ND blocked transpose sub-tile must fit in UB");

    using SrcShape = pto::Shape<1, 1, 1, -1, -1>;
    using SrcStride = pto::Stride<1, 1, 1, SRC_RS, 1>;
    using DstShape = pto::Shape<1, 1, 1, -1, -1>;
    using DstStride = pto::Stride<1, 1, 1, DST_RS, 1>;
    using SrcGlobal = GlobalTensor<data_T, SrcShape, SrcStride>;
    using DstGlobal = GlobalTensor<data_T, DstShape, DstStride>;

    using SrcTile = Tile<TileType::Vec, data_T, BR, subSrcTW, BLayout::RowMajor, -1, -1>;
    using DstTile = Tile<TileType::Vec, data_T, BC, subDstTW, BLayout::RowMajor, -1, -1>;
    using TmpTile = Tile<TileType::Vec, data_T, BC, subDstTW, BLayout::RowMajor, -1, -1>;

    SrcTile srcTile(BR, BC);
    DstTile dstTile(BC, BR);
    TmpTile tmpTile(BC, subDstTW);
    TASSIGN(srcTile, 0);
    TASSIGN(dstTile, subSrcBytes);
    TASSIGN(tmpTile, subSrcBytes + subDstBytes);

    srcTile.SetValidRow(rb);
    srcTile.SetValidCol(cb);
    dstTile.SetValidRow(cb);
    dstTile.SetValidCol(rb);

    SrcGlobal srcGlobal(const_cast<__gm__ data_T*>(src), SrcShape(rb, cb));
    DstGlobal dstGlobal(dst, DstShape(cb, rb));

    TLOAD(srcTile, srcGlobal);

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);   // RAW: transpose waits its load
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    TTRANS(dstTile, srcTile, tmpTile);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);   // RAW: store waits the transpose
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    TSTORE(dstGlobal, dstTile);
    pipe_barrier(PIPE_ALL);  // drain before this lane reuses the UB for its next sub-block
}

// Case (b): batched 2D transpose. The trailing two output axes (A = to_shape[-2],
// Bb = to_shape[-1]) form the transpose; all leading axes are batch. For each
// batch the source block is [Bb, A] with row stride perm_strides[-1] and unit col
// stride (the second-innermost axis is source-contiguous), transposed into the
// [A, Bb] dst slot. Batches are distributed across lanes.
//
// Slot padding (PAD_INNER -> PAD_STRIDE) covers both single-axis and multi-axis
// padding uniformly:
//   - PAD_INNER == Bb: widen each transposed row's stride Bb -> PAD_STRIDE (dstRS),
//     so each [A, Bb] block occupies A * PAD_STRIDE elements.
//   - PAD_INNER % (A * Bb) == 0: keep dstRS == Bb and place blocks_per_slot =
//     PAD_INNER / (A * Bb) contiguous [A, Bb] blocks at the front of each
//     PAD_STRIDE-wide slot (handles 2-axis C/L1 and batched input1 K!=C with
//     single- or multi-axis C/L1).
// The pad regions are pre-zeroed by the caller; TSTORE writes only the [A, Bb]
// valid window, so they hold across calls (§2.1 invariant).
//
// Each per-batch [Bb, A] block is transposed whole when it fits UB (one TTRANS per
// batch, batches distributed across lanes). When it does not, the block is tiled
// into BR x BC sub-blocks and the (batch, sub-block) grid is flattened into a 1D
// work space distributed across lanes -- so a single large per-batch transpose uses
// the whole vector engine instead of one lane (mirrors the 2D blocked path).
template <typename data_T, typename CONFIG_T, unsigned PAD_INNER = 0, unsigned PAD_STRIDE = 0>
AICORE inline void transpose_nd_batched_2d_inline(__gm__ const data_T* src, __gm__ data_T* dst,
                                                  unsigned lane, unsigned nlanes) {
    using PG = TransposePadGeom<CONFIG_T, PAD_INNER, PAD_STRIDE>;
    constexpr unsigned dims = CONFIG_T::dims;
    constexpr unsigned A   = CONFIG_T::to_shape[dims - 2];
    constexpr unsigned Bb  = CONFIG_T::to_shape[dims - 1];
    constexpr unsigned srcRowStride = CONFIG_T::perm_strides[dims - 1];
    constexpr unsigned srcColStride = CONFIG_T::perm_strides[dims - 2];
    static_assert(srcColStride == 1,
                  "ND batched transpose: second-innermost output axis must be "
                  "source-contiguous");
    constexpr unsigned block = A * Bb;                       // source / N-decode geometry (unpadded)
    static_assert(!PG::pad || (PAD_INNER == Bb) || (PAD_INNER % block == 0u),
                  "ND batched transpose: PAD_INNER must equal Bb or be a multiple of A*Bb");
    constexpr unsigned dstRS = PG::batched_dst_rs;           // transposed-row stride in dst
    constexpr unsigned blocks_per_slot = PG::blocks_per_slot;
    constexpr unsigned slot_stride = PG::batched_slot_stride;
    constexpr unsigned nbatch = CONFIG_T::N / block;

    // Does a whole per-batch [Bb, A] block (src + dst + tmp UB tiles) fit UB?
    constexpr unsigned blk = 32u / sizeof(data_T);
    constexpr unsigned blockBytes =
        (Bb * align_up(A, blk) + 2u * A * align_up(Bb, 16u)) * sizeof(data_T);
    constexpr bool FITS = blockBytes <= 184u * 1024u;

    if constexpr (FITS) {
        // Align lane spans to whole slots and 512B cache-line boundaries so adjacent
        // Vector cores never split a padded slot or clobber a shared cache line on
        // small-block batched transposes (e.g. kij,jkl->il or bij,bjlk->bikl).
        constexpr unsigned slot_bytes = slot_stride * sizeof(data_T);
        constexpr unsigned slot_lowbit = slot_bytes & (~slot_bytes + 1u);
        constexpr unsigned slots_per_line = 512u / (slot_lowbit < 512u ? slot_lowbit : 512u);
        constexpr unsigned b_grain = blocks_per_slot * slots_per_line;
        unsigned chunk = (nbatch + nlanes - 1) / nlanes;
        chunk = (chunk + b_grain - 1) / b_grain * b_grain;
        unsigned b0 = lane * chunk;
        unsigned b1 = (b0 + chunk) < nbatch ? (b0 + chunk) : nbatch;
        if (b0 >= b1) return;

        // Odometer over the batch axes [0, dims-2): the trailing two axes form the
        // per-batch [Bb, A] transpose, so only the leading axes index the source base.
        PermOdometer<CONFIG_T, dims - 2> odo;
        odo.init(b0);
        for (unsigned b = b0; b < b1; b++, odo.advance()) {
            size_t dst_base = PG::batched_pad_block
                ? (size_t)(b / blocks_per_slot) * slot_stride + (size_t)(b % blocks_per_slot) * block
                : (size_t)b * slot_stride;
            ttrans_block_inline<data_T, Bb, A, srcRowStride, dstRS>(src + odo.base, dst + dst_base);
        }
    } else {
        // Blocked: tile each [Bb, A] block into BR x BC sub-blocks; flatten
        // (batch, sub-block) into a 1D work space across lanes. Source sub-block
        // (r0 over Bb at srcRowStride, c0 over A at unit stride); its [cb, rb]
        // transpose lands at dst row c0 (stride dstRS), col r0.
        constexpr unsigned BR = 64;
        constexpr unsigned BC = 64;
        constexpr unsigned nBR = (Bb + BR - 1) / BR;
        constexpr unsigned nBC = (A + BC - 1) / BC;
        constexpr unsigned bpb = nBR * nBC;            // sub-blocks per batch
        constexpr unsigned totalWork = nbatch * bpb;

        unsigned chunk = (totalWork + nlanes - 1) / nlanes;
        unsigned w0 = lane * chunk;
        unsigned w1 = (w0 + chunk) < totalWork ? (w0 + chunk) : totalWork;

        for (unsigned w = w0; w < w1; w++) {
            unsigned b = w / bpb;
            unsigned sb = w - b * bpb;
            unsigned rem = b, src_base = 0;
            for (int k = int(dims) - 3; k >= 0; k--) {
                unsigned e = CONFIG_T::to_shape[k];
                src_base += (rem % e) * CONFIG_T::perm_strides[k];
                rem /= e;
            }
            unsigned r0 = (sb / nBC) * BR;             // along Bb (source rows)
            unsigned c0 = (sb % nBC) * BC;             // along A  (source cols)
            unsigned rb = (Bb - r0) < BR ? (Bb - r0) : BR;
            unsigned cb = (A - c0) < BC ? (A - c0) : BC;
            size_t dst_base = PG::batched_pad_block
                ? (size_t)(b / blocks_per_slot) * slot_stride + (size_t)(b % blocks_per_slot) * block
                : (size_t)b * slot_stride;
            ttrans_block_dyn_inline<data_T, BR, BC, srcRowStride, dstRS>(
                src + src_base + (size_t)r0 * srcRowStride + c0,
                dst + dst_base + (size_t)c0 * dstRS + r0, rb, cb);
        }
    }
}

// Transpose dispatch body: identity -> tiled copy (chunked across lanes, any rank);
// 2D non-identity -> TTRANS (block grid distributed across lanes); N-D non-identity
// -> innermost-preserved strided gather, or batched 2D TTRANS over the leading axes
// (see the "N-D non-identity transpose" helpers above). `lane`/`nlanes`
// are the caller's vector-lane index/count: standalone pure-AIV launch passes
// block_idx/block_num; the fused mix-kernel passes block_idx*2+subblockid over
// block_num*2 sub-block lanes.
// PAD_INNER/PAD_STRIDE pad every PAD_INNER logical output elements into a
// PAD_STRIDE-wide slot (pre-zeroed by the caller); both 0 (or equal) ⇒ no padding.
template <typename data_T, typename CONFIG_T, unsigned PAD_INNER = 0, unsigned PAD_STRIDE = 0>
AICORE inline void transpose_inline(__gm__ const data_T* data, __gm__ data_T* res,
                                    unsigned lane, unsigned nlanes) {
    using PG = TransposePadGeom<CONFIG_T, PAD_INNER, PAD_STRIDE>;
    if constexpr (IsIdentityPerm<CONFIG_T>::value) {
        if constexpr (PG::pad) {
            // Identity input feeding the Cube with slot padding: copy each
            // PAD_INNER-wide row into a PAD_STRIDE-wide destination slot.
            padded_copy_inline<data_T>(data, res, CONFIG_T::N / PAD_INNER, PAD_INNER, PAD_STRIDE, lane, nlanes);
        } else {
            unsigned chunk = (CONFIG_T::N + nlanes - 1) / nlanes;
            // Lane-distribution granule (keep 32B-aligned lane boundaries) — NOT the
            // copy chunk width; transpose_copy_inline sizes its own wide UB tile.
            constexpr unsigned LANE_GRAIN = 128;
            chunk = (chunk + LANE_GRAIN - 1) / LANE_GRAIN * LANE_GRAIN;
            unsigned start = lane * chunk;
            unsigned end = (start + chunk) < CONFIG_T::N ? (start + chunk) : CONFIG_T::N;
            transpose_copy_inline<data_T, CONFIG_T>(data, res, start, end);
        }
    } else if constexpr (PG::elem_pad) {
        // Zero-contraction (C=1, K=16) non-identity transpose: PAD_INNER < inner, so
        // adjacent elements along the innermost output axis are non-contiguous in dst.
        static_assert(PAD_INNER == 1u,
                      "transpose_inline: PAD_INNER < innermost axis only supported for PAD_INNER == 1");
        transpose_elem_pad_inline<data_T, CONFIG_T, PAD_STRIDE>(data, res, lane, nlanes);
    } else if constexpr (CONFIG_T::dims == 2) {
        transpose_2d_inline<data_T, CONFIG_T, PAD_INNER, PAD_STRIDE>(data, res, lane, nlanes);
    } else if constexpr (CONFIG_T::perm[CONFIG_T::dims - 1] == CONFIG_T::dims - 1) {
        // N-D, innermost axis preserved -> strided gather of contiguous inner runs.
        transpose_nd_copy_inline<data_T, CONFIG_T, PAD_INNER, PAD_STRIDE>(data, res, lane, nlanes);
    } else {
        // N-D, innermost axis changes -> batched 2D TTRANS over the leading axes.
        transpose_nd_batched_2d_inline<data_T, CONFIG_T, PAD_INNER, PAD_STRIDE>(data, res, lane, nlanes);
    }
}

// input1 marshalling for K!=C with batching (I>1) and a *non-identity* permutation.
// Each batch's ROWS*INNER (= C*L1) valid elements sit contiguously in to_shape order
// and must land at the front of its PAD_ROWS*INNER (= K*L1) slot in ws1 (the tail
// rows pre-zeroed). Delegating to transpose_inline's slot-padding handles 2D and N-D,
// multi-axis C/L1, and zero-contraction (ROWS==1) uniformly.
template <typename data_T, typename CONFIG_T, unsigned ROWS, unsigned PAD_ROWS, unsigned INNER>
AICORE inline void transpose_inline_rowpad(__gm__ const data_T* data, __gm__ data_T* res,
                                           unsigned lane, unsigned nlanes) {
    transpose_inline<data_T, CONFIG_T, ROWS * INNER, PAD_ROWS * INNER>(data, res, lane, nlanes);
}

// Compile-time self-test for multi-axis and zero-contraction transpose slot padding
// (mirrors gate_selftest in pto_einsum_matmul.h; zero runtime cost).
namespace transpose_pad_selftest {
template <unsigned D0, unsigned D1>
struct Cfg2D {
    static constexpr unsigned dims = 2;
    static constexpr unsigned N = D0 * D1;
    static constexpr unsigned from_shape[2] = {D1, D0};
    static constexpr unsigned to_shape[2] = {D0, D1};
    static constexpr unsigned perm[2] = {1, 0};
    static constexpr unsigned perm_strides[2] = {1, D0};
};
template <unsigned D0, unsigned D1, unsigned D2>
struct Cfg3D {
    static constexpr unsigned dims = 3;
    static constexpr unsigned N = D0 * D1 * D2;
    static constexpr unsigned to_shape[3] = {D0, D1, D2};
};
template <unsigned D0, unsigned D1, unsigned D2, unsigned D3>
struct Cfg4D {
    static constexpr unsigned dims = 4;
    static constexpr unsigned N = D0 * D1 * D2 * D3;
    static constexpr unsigned to_shape[4] = {D0, D1, D2, D3};
};
// jik,jkl->il: input0 to_shape=(16,3,4), C=3*4=12 -> K=16 (3 runs of 4 per slot).
using G_jik = TransposePadGeom<Cfg3D<16, 3, 4>, 12, 16>;
static_assert(!G_jik::elem_pad && G_jik::runs_per_slot == 3u && G_jik::copy_slot_stride == 16u &&
                  G_jik::dst_elems == 16u * 16u,
              "pad regression: multi-axis C ND copy must group runs_per_slot=C/inner");
// kij,jkl->il: input0 to_shape=(16,3,4), batched 2D [3,4], C=12=A*Bb -> K=16.
static_assert(G_jik::batched_pad_block && G_jik::blocks_per_slot == 1u && G_jik::batched_dst_rs == 4u &&
                  G_jik::batched_slot_stride == 16u,
              "pad regression: 2-axis C ND batched-2D must pad per-block slot, not row stride");
// ij,kjl->ikl: input1 to_shape=(32,3,50), L1=3*50=150 -> Na=256 (3 runs of 50 per slot).
using G_kjl = TransposePadGeom<Cfg3D<32, 3, 50>, 150, 256>;
static_assert(!G_kjl::elem_pad && G_kjl::runs_per_slot == 3u && G_kjl::copy_slot_stride == 256u &&
                  G_kjl::dst_elems == 32u * 256u,
              "pad regression: multi-axis L1 B_PADDED must group runs_per_slot=L1/inner");
// bij,bkjl->bikl: input1 to_shape=(4,20,3,16), C*L1=20*48=960 -> K*L1=32*48=1536.
using G_bkjl = TransposePadGeom<Cfg4D<4, 20, 3, 16>, 20 * 48, 32 * 48>;
static_assert(!G_bkjl::elem_pad && G_bkjl::runs_per_slot == 60u && G_bkjl::copy_slot_stride == 32u * 48u &&
                  G_bkjl::dst_elems == 4u * 32u * 48u,
              "pad regression: batched multi-axis L1 rowpad copy must group runs_per_slot=C*L1/inner");
// bijc,bckj->bik: inp1 to_shape=(4,10,2,16), C=10*2=20 -> K=32, L1=16 (A=2, Bb=16, 10 blocks/slot).
using G_bckj = TransposePadGeom<Cfg4D<4, 10, 2, 16>, 20 * 16, 32 * 16>;
static_assert(G_bckj::batched_pad_block && G_bckj::blocks_per_slot == 10u && G_bckj::batched_dst_rs == 16u &&
                  G_bckj::batched_slot_stride == 32u * 16u && G_bckj::dst_elems == 4u * 32u * 16u,
              "pad regression: batched multi-axis C rowpad 2D must group blocks_per_slot=C*L1/(A*Bb)");
// ij,ji->ij: 2D zero-contraction C=1, K=16 on to_shape=(6,4).
using G_ijji = TransposePadGeom<Cfg2D<6, 4>, 1, 16>;
static_assert(G_ijji::elem_pad && G_ijji::dst_elems == 24u * 16u,
              "pad regression: 2D zero-contraction (C=1, K=16) must route to elem_pad");
// sbd,b->bsd: 3D zero-contraction C=1, K=16 on to_shape=(4,8,16).
using G_sbd = TransposePadGeom<Cfg3D<4, 8, 16>, 1, 16>;
static_assert(G_sbd::elem_pad && G_sbd::dst_elems == 4u * 8u * 16u * 16u,
              "pad regression: 3D zero-contraction (C=1, K=16) must route to elem_pad");
// ij,ji->: 2D full-tensor contraction C=3*4=12 -> K=16 keeps dpad=4 (contiguous in slot).
using G_dot2d = TransposePadGeom<Cfg2D<3, 4>, 12, 16>;
static_assert(!G_dot2d::elem_pad && G_dot2d::dpad_2d == 4u && G_dot2d::dst_elems == 16u,
              "pad regression: 2D full-tensor C=N must not pad inner row stride");
// bhi,bjh->bhij: batched zero-contraction input1 to_shape=(2,4,16), C*L1=16==Bb -> K*L1=256.
using G_bjh = TransposePadGeom<Cfg3D<2, 4, 16>, 16, 256>;
static_assert(G_bjh::batched_pad_row && G_bjh::batched_dst_rs == 256u && G_bjh::dst_elems == 2u * 4u * 256u,
              "pad regression: batched-2D with PAD_INNER==Bb must pad row stride to PAD_STRIDE");
} // namespace transpose_pad_selftest

template <typename data_T, typename CONFIG_T>
__global__ AICORE void transpose_kernel_standalone(__gm__ const data_T* data, __gm__ data_T* res) {
    if constexpr (DAV_VEC) {

        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        transpose_inline<data_T, CONFIG_T>(data, res, get_block_idx(), get_block_num());
    }
}

template <typename data_T, typename CONFIG_T>
void transpose(const data_T* data, data_T* res, void* stream = nullptr) {
    int64_t core_num = cached_core_num();

    transpose_kernel_standalone<data_T, CONFIG_T><<<core_num, nullptr, stream>>>(data, res);
}

} // namespace pto_einsum
