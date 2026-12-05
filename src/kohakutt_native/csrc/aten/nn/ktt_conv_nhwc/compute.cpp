// Nhwc conv compute. Per pixel block (bm_b output tiles) and Cin step, per Cout
// sub-block (bn_b tiles, one W' block), per output tile m and subblock of `sub` Cout
// tiles: the taps' products (A tile m x taps + t from the even / odd A CBs, W' tile t
// bn_b + j) into fp32 Dst. The pixel block's partials (bm_b x nnb bn_b tiles, order
// (nb, m, j)) are summed across Cin steps in the fp32 CB 24 by packer L1 accumulation;
// Wormhole sums individual tap products there too. The completed output is packed
// to BF16 CB 16. With `side`, the unpacker transposes the center-tap input tiles
// of each Cin step and the packer writes them to CB 17.
#include <cstdint>

#if defined(ARCH_WORMHOLE)
#include "../ktt_conv/partials.hpp"
#ifdef HAS_BIAS
#include "../../common/row_bcast.hpp"
#endif
#endif
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"

#if defined(ARCH_WORMHOLE)
namespace {

    // Sum tile products in FP32 L1. Accumulating a new tap into an old DST
    // value can hit the WH matrix unit's Acc == -1 normalization erratum.
    inline void accumulate_taps(
        uint32_t k,
        uint32_t m,
        uint32_t nb,
        uint32_t j0,
        uint32_t taps,
        uint32_t bn_b,
        uint32_t sub
    ) {
        constexpr uint32_t cb_w = 1, cb_a0 = 2, cb_a1 = 3, cb_part = 24;
        cb_reserve_back(cb_part, sub);
#ifdef HAS_BIAS
        if (k == 0) {
            constexpr uint32_t cb_bias = 4;
            reconfig_data_format_srca(cb_w, cb_bias);
            ktt_row_bcast::init(cb_bias);
            tile_regs_acquire();
            for (uint32_t j = 0; j < sub; ++j) {
                ktt_row_bcast::tile(cb_bias, nb * bn_b + j0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_l1_acc(0);
            ktt_conv::pack_tiles(cb_part, sub);
            tile_regs_release();
            ktt_row_bcast::uninit(cb_bias);
            reconfig_data_format_srca(cb_bias, cb_w);
            matmul_block_init(cb_a0, cb_w, 0, sub, 1, 1);
        }
        // The bias and convolution share the final BF16 rounding.
        pack_reconfig_l1_acc(1);
#else
        pack_reconfig_l1_acc(k != 0);
#endif
        for (uint32_t t = 0; t < taps; ++t) {
            const uint32_t i = m * taps + t;
            tile_regs_acquire();
            matmul_block(
                (i & 1) ? cb_a1 : cb_a0, cb_w, i >> 1, t * bn_b + j0, 0, 0, sub, 1, 1
            );
            tile_regs_commit();
            tile_regs_wait();
            ktt_conv::pack_tiles(cb_part, sub);
            tile_regs_release();
#ifndef HAS_BIAS
            if (k == 0 && t == 0) {
                pack_reconfig_l1_acc(1);
            }
#endif
        }
        cb_push_back(cb_part, sub);
    }

}  // namespace
#endif

// Common runtime args: Ct, taps, bn_b, nnb, npb, subblock width, iters, bm_b, even A
// tiles per step, odd A tiles per step. Per core: side (1 / 0).
void kernel_main() {
    const uint32_t ct = get_common_arg_val<uint32_t>(0);
    const uint32_t taps = get_common_arg_val<uint32_t>(1);
    const uint32_t bn_b = get_common_arg_val<uint32_t>(2);
    const uint32_t nnb = get_common_arg_val<uint32_t>(3);
    const uint32_t npb = get_common_arg_val<uint32_t>(4);
    const uint32_t sub = get_common_arg_val<uint32_t>(5);
    const uint32_t iters = get_common_arg_val<uint32_t>(6);
    const uint32_t bm_b = get_common_arg_val<uint32_t>(7);
    const uint32_t n_even = get_common_arg_val<uint32_t>(8);
    const uint32_t n_odd = get_common_arg_val<uint32_t>(9);
    const bool side = get_arg_val<uint32_t>(0) != 0;
    constexpr uint32_t cb_w = 1, cb_a0 = 2, cb_a1 = 3, cb_out = 16, cb_side = 17,
                       cb_part = 24;
    const uint32_t block_tiles = bm_b * bn_b * nnb;

#if defined(ARCH_WORMHOLE)
    constexpr bool use_partials = true;
#else
    const bool use_partials = ct > 1;
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(
        cb_a0, cb_w, use_partials ? cb_part : cb_out
    );
    matmul_block_init(cb_a0, cb_w, 0, sub, 1, 1);
#if defined(ARCH_WORMHOLE) && defined(HAS_BIAS)
    constexpr uint32_t cb_bias = 4;
    cb_wait_front(cb_bias, nnb * bn_b);
#endif
    for (uint32_t pb = 0; pb < iters * npb; ++pb) {
        if (use_partials) {
            pack_reconfig_data_format(cb_part);
        }
        for (uint32_t k = 0; k < ct; ++k) {
            const bool last = k == ct - 1;
            if (n_even > 0) {
                cb_wait_front(cb_a0, n_even);
            }
            if (n_odd > 0) {
                cb_wait_front(cb_a1, n_odd);
            }
            if (side) {
                transpose_init(cb_a0);
                pack_reconfig_data_format(cb_side);
                if (use_partials) {
                    pack_reconfig_l1_acc(0);
                }
                for (uint32_t m = 0; m < bm_b; ++m) {
                    const uint32_t i = m * taps + taps / 2;
                    tile_regs_acquire();
                    transpose_tile((i & 1) ? cb_a1 : cb_a0, i >> 1, 0);
                    tile_regs_commit();
                    cb_reserve_back(cb_side, 1);
                    tile_regs_wait();
                    pack_tile(0, cb_side);
                    tile_regs_release();
                    cb_push_back(cb_side, 1);
                }
                pack_reconfig_data_format(use_partials ? cb_part : cb_out);
                matmul_block_init(cb_a0, cb_w, 0, sub, 1, 1);
            }
            for (uint32_t nb = 0; nb < nnb; ++nb) {
                cb_wait_front(cb_w, taps * bn_b);
                for (uint32_t m = 0; m < bm_b; ++m) {
                    for (uint32_t j0 = 0; j0 < bn_b; j0 += sub) {
#if defined(ARCH_WORMHOLE)
                        accumulate_taps(k, m, nb, j0, taps, bn_b, sub);
#else
                        tile_regs_acquire();
                        if (last && ct > 1) {
                            reconfig_data_format_srca(cb_w, cb_part);
                            copy_init(cb_part);
                            cb_wait_front(cb_part, sub);
                            copy_block(cb_part, 0, 0, sub);
                            cb_pop_front(cb_part, sub);
                            reconfig_data_format_srca(cb_part, cb_w);
                            matmul_block_init(cb_a0, cb_w, 0, sub, 1, 1);
                        }
                        for (uint32_t t = 0; t < taps; ++t) {
                            const uint32_t i = m * taps + t;
                            if (i & 1) {
                                matmul_block(
                                    cb_a1, cb_w, i >> 1, t * bn_b + j0, 0, 0, sub, 1, 1
                                );
                            } else {
                                matmul_block(
                                    cb_a0, cb_w, i >> 1, t * bn_b + j0, 0, 0, sub, 1, 1
                                );
                            }
                        }
                        tile_regs_commit();
                        if (last) {
                            cb_reserve_back(cb_out, sub);
                            tile_regs_wait();
                            if (ct > 1) {
                                pack_reconfig_data_format(cb_out);
                                pack_reconfig_l1_acc(0);
                            }
                            for (uint32_t t = 0; t < sub; ++t) {
                                pack_tile(t, cb_out);
                            }
                            tile_regs_release();
                            cb_push_back(cb_out, sub);
                            if (ct > 1) {
                                pack_reconfig_data_format(cb_part);
                            }
                        } else {
                            cb_reserve_back(cb_part, sub);
                            tile_regs_wait();
                            pack_reconfig_l1_acc(k > 0 ? 1 : 0);
                            for (uint32_t t = 0; t < sub; ++t) {
                                pack_tile(t, cb_part);
                            }
                            tile_regs_release();
                            cb_push_back(cb_part, sub);
                        }
#endif
                    }
                }
                cb_pop_front(cb_w, taps * bn_b);
            }
#if defined(ARCH_WORMHOLE)
            if (!last) {
#else
            if (!last && k + 2 < ct) {
#endif
                cb_wait_front(cb_part, block_tiles);
                cb_pop_front(cb_part, block_tiles);
            }
            if (n_even > 0) {
                cb_pop_front(cb_a0, n_even);
            }
            if (n_odd > 0) {
                cb_pop_front(cb_a1, n_odd);
            }
        }
#if defined(ARCH_WORMHOLE)
        // CB 24 is exactly one pixel block. Each Cin step wrapped to the same
        // slots. Convert the completed block to BF16 once.
        ktt_conv::finish_partials(cb_w, block_tiles, sub);
        matmul_block_init(cb_a0, cb_w, 0, sub, 1, 1);
#else
        if (ct > 1) {
            pack_reconfig_l1_acc(0);
        }
#endif
    }
#if defined(ARCH_WORMHOLE) && defined(HAS_BIAS)
    cb_pop_front(cb_bias, nnb * bn_b);
#endif
}
