// Broadcast row zero to a full tile in FP32 DST. Wormhole's BF16 unary ROW
// datacopy uses MOVB2D, which does not widen the row into FP32 DST correctly.
#ifndef KTT_ATEN_COMMON_ROW_BCAST_HPP
#define KTT_ATEN_COMMON_ROW_BCAST_HPP

#include "api/compute/bcast.h"
#if defined(ARCH_WORMHOLE)
#include "api/compute/tile_move_copy.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel::sfpu {

    inline void ktt_replicate_row() {
        for (int face = 0; face < 2; ++face) {
            const int base = face * 8;
            sfpi::vFloat even = sfpi::dst_reg[base], odd = sfpi::dst_reg[base + 1];
            // Each subvector is one row's eight even or odd columns. Transposing
            // four copies puts row zero in all four subvectors of the first result.
            sfpi::vFloat e1 = even, e2 = even, e3 = even;
            sfpi::vFloat o1 = odd, o2 = odd, o3 = odd;
            sfpi::subvec_transp(even, e1, e2, e3, odd, o1, o2, o3);
            for (int band = 0; band < 8; band += 2) {
                sfpi::dst_reg[base + band] = even;
                sfpi::dst_reg[base + band + 1] = odd;
                sfpi::dst_reg[base + 16 + band] = even;
                sfpi::dst_reg[base + 17 + band] = odd;
            }
        }
    }

}  // namespace ckernel::sfpu
#endif
#endif

namespace ktt_row_bcast {

    ALWI void init(uint32_t cb) {
#if defined(ARCH_WORMHOLE)
        copy_init(cb);
        MATH((SFPU_UNARY_INIT(unused)));
#else
        unary_bcast_init<BroadcastType::ROW>(cb);
#endif
    }

    ALWI void tile(uint32_t cb, uint32_t index, uint32_t dst) {
#if defined(ARCH_WORMHOLE)
        copy_tile(cb, index, dst);
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, ktt_replicate_row, dst, VectorMode::None
        )));
#else
        unary_bcast<BroadcastType::ROW>(cb, index, dst);
#endif
    }

    ALWI void uninit([[maybe_unused]] uint32_t cb) {
#if !defined(ARCH_WORMHOLE)
        unary_bcast_uninit<BroadcastType::ROW>(cb);
#endif
    }

}  // namespace ktt_row_bcast

#endif  // KTT_ATEN_COMMON_ROW_BCAST_HPP
