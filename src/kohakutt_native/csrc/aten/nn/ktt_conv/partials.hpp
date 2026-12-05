#pragma once

#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

namespace ktt_conv {

    // Pack into the reserved CB region. Explicit indices let the Wormhole
    // packer revisit the same FP32 partials for successive tap products.
    inline void pack_tiles(uint32_t cb, uint32_t count) {
        for (uint32_t j = 0; j < count; ++j) {
            // tt-metal #44077: even tile zero can follow the previous tap's
            // last pack. Drain it before reprogramming the L1 destination.
            PACK(TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK));
            pack_tile<true>(j, cb, j);
        }
    }

    // Load CB 24 through the direct FP32-to-DST path. Only the pack to CB 16
    // rounds to BF16. Return srcA to the matmul weight format.
    inline void finish_partials(uint32_t cb_w, uint32_t tiles, uint32_t sub) {
        constexpr uint32_t cb_part = 24, cb_out = 16;
        pack_reconfig_l1_acc(0);
        pack_reconfig_data_format(cb_out);
        reconfig_data_format_srca(cb_w, cb_part);
        copy_init(cb_part);
        for (uint32_t i = 0; i < tiles; i += sub) {
            cb_wait_front(cb_part, sub);
            tile_regs_acquire();
            copy_block(cb_part, 0, 0, sub);
            cb_pop_front(cb_part, sub);
            tile_regs_commit();
            cb_reserve_back(cb_out, sub);
            tile_regs_wait();
            pack_tiles(cb_out, sub);
            tile_regs_release();
            cb_push_back(cb_out, sub);
        }
        reconfig_data_format_srca(cb_part, cb_w);
    }

}  // namespace ktt_conv
