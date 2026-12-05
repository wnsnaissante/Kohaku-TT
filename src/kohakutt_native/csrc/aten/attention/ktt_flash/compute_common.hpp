// Wormhole clears the DST half on PACK release. Its reader expands the BF16
// key-mask row in L1 so A2D can widen it into FP32 DST without using the SFPU.
#pragma once

#if defined(ARCH_WORMHOLE)
#define FLASH_ACQUIRE_DST tile_regs_acquire
#define FLASH_RELEASE_DST tile_regs_release
#define FLASH_MASK_ROW_INIT copy_init
#define FLASH_MASK_ROW_TILE copy_tile
#define FLASH_MASK_ROW_UNINIT(cb) ((void)0)
#else
#define FLASH_ACQUIRE_DST tile_regs_acquire_math_clear
#define FLASH_RELEASE_DST tile_regs_release_math_clear
#define FLASH_MASK_ROW_INIT unary_bcast_init<BroadcastType::ROW>
#define FLASH_MASK_ROW_TILE unary_bcast<BroadcastType::ROW>
#define FLASH_MASK_ROW_UNINIT unary_bcast_uninit<BroadcastType::ROW>
#endif
