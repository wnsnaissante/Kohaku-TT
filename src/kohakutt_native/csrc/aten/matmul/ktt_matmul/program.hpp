// Kohaku-TT's matmul with the weight block resident per core: out [..., M, N] = a [...,
// M, K] @ w, every size a runtime argument (aten/matmul/ktt_matmul/{reader,compute,
// writer}.cpp).
#pragma once

#include <cstdint>
#include <optional>

#include <ttnn/tensor/tensor.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ktt::bridge::ktt_matmul {

    // a: TILE bf16 [..., M, K]; w: TILE bf16 / bfp8 [K, N] (w_nk false) or [N, K] (w_nk
    // true). Returns TILE bf16 [..., M, N] in `memory`.
    std::optional<ttnn::Tensor> run(
        const ttnn::Tensor& a,
        const ttnn::Tensor& w,
        bool w_nk,
        const tt::tt_metal::MemoryConfig& memory,
        const ttnn::ComputeKernelConfig& config,
        int64_t budget
    );

}  // namespace ktt::bridge::ktt_matmul
