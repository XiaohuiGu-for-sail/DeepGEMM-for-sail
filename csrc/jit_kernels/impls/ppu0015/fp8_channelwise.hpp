#pragma once

#include <torch/python.h>
#include <optional>
#include "cute/tensor.hpp"
#include <deep_gemm/impls/dense_fused_args.hpp>

#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/utils.hpp"
#include "cutlass/bfloat16.h"
#include "../../heuristics/ppu0010/common_int8.hpp"

namespace deep_gemm::fp8_channelwise {

static void check_input(const torch::Tensor& lhs, const torch::Tensor* row_bias, std::optional<int64_t> row_stride) {
    TORCH_CHECK(is_ppu1v5_device() && lhs.scalar_type() == torch::kFloat8_e4m3fn,
                "Specialized channelwise GEMM requires FP8 on PPU 1.5");
    TORCH_CHECK(!row_bias || !row_stride, "Segmented channelwise GEMM does not support row bias");
}

struct Dense {
    static constexpr const char* extra_header = "";
    static constexpr const char* epilogue = "CollectiveEpilogue";
    static constexpr const char* mainloop = "CollectiveMainloop";
    static constexpr const char* adapter = "";
};

struct RowBias : Dense {
    static constexpr const char* extra_header = "#include <deep_gemm/impls/fp8_bias_epilogue.cuh>\n";
    static constexpr const char* epilogue = "Fp8RowBiasEpilogue<CollectiveEpilogue, true>";
};

struct Segmented : Dense {
    static bool supports_tile(int k, int block_k) {
        using dense_fused::segmented_fp8_config::kSegmentK;
        return k <= kSegmentK || (block_k > 0 && kSegmentK % block_k == 0);
    }

    static constexpr const char* extra_header =
        "#define DG_SEGMENTED_LAYOUT_ONLY\n"
        "#include <deep_gemm/experimental/fp8_gemm_nt_segmented_k.cuh>\n"
        "#undef DG_SEGMENTED_LAYOUT_ONLY\n";
    static constexpr const char* mainloop = "DenseMainloop";
    static constexpr const char* adapter =
        "\nusing CollectiveMainloop = dense_fused::SegmentedFp8Mainloop<DenseMainloop>;";
};

// Each include set needs its own LaunchRuntime hash. The kernel arguments
// and the tile-dependent part of the compile key are shared with dense A8W8.
template <typename Native, typename Path>
struct Runtime final : LaunchRuntime<Runtime<Native, Path>> {
    using Args = typename Native::Args;

    static auto compile_key(const Args& args) {
        return Native::compile_key(args);
    }

    static std::string generate_impl(const Args& args) {
        return Native::template generate_impl<Path>(args);
    }
};

template <typename Native>
static auto build(typename Native::Args& args, const torch::Tensor* row_bias, std::optional<int64_t> row_stride) {
    auto& name = args.launch_info.kernel_name;
    if (row_bias) {
        args.kernel_params.collective_epilogue_params.ptr_C =
            reinterpret_cast<cutlass::bfloat16_t*>(row_bias->data_ptr<at::BFloat16>());
        name = "ppu0015_fp8_dense_row_bias";
        return compiler->build_cached<Runtime<Native, RowBias>>(name, args);
    }
    if (row_stride) {
        // Even a single K256 segment can have padding between physical rows.
        const auto& shape = args.kernel_params.problem_shape;
        auto& stride = args.kernel_params.collective_mainloop_params.stride_A;
        const auto pitch = row_stride.value();
        cute::get<0>(stride) = pitch;
        cute::get<2>(stride) = cute::get<0>(shape) * pitch;
        if (cute::get<2>(shape) > dense_fused::segmented_fp8_config::kSegmentK) {
            name = "ppu0015_fp8_dense_gemm_segmented_a";
            return compiler->build_cached<Runtime<Native, Segmented>>(name, args);
        }
    }
    return compiler->build_cached<Native>(name, args);
}

// Apply the register-pressure fallback only to automatically selected K256 tiles.
template <typename Config>
static void refine_segmented_tile(const torch::Tensor& rhs, int m, int n, int k, int num_sms, Config& config) {
    const auto& [ns, bm, bn, bk, wm, wn, warp_k, stages, dense_s2_opt, smem_config] = config;
    using namespace dense_fused::segmented_fp8_config;
    constexpr int kResultRegistersPerAtom = 8;
    constexpr int kFp8RegistersPerFragment = 4;
    constexpr int kFragmentBuffers = 2;
    constexpr int kMaxRegistersPerLane = 256;
    constexpr int kRequiredAddressRegisters = 16;
    const int warp_rows = ceil_div(wm, kMmaRows);
    const int warp_columns = ceil_div(wn, kMmaColumns);
    const int registers = warp_rows * warp_columns * kResultRegistersPerAtom +
        kFragmentBuffers * kFp8RegistersPerFragment * (warp_rows + warp_columns);
    constexpr int kRows = 128;
    constexpr int kWarpRows = 64, kWarpColumns = 32, kStages = 2;
    constexpr int kColumnWarpTiles = 11;
    constexpr int kColumns = kColumnWarpTiles * kWarpColumns;
    constexpr int kMinColumnPanelsPerCu = 1;
    const auto prop = device_runtime->get_prop();
    // Leave space for addresses and loop state. A smaller warp tile
    // still covers M in one CTA and copies all of a K256 segment.
    if (registers + kRequiredAddressRegisters > kMaxRegistersPerLane &&
        m <= kRows && bm >= m && n % kMmaColumns == 0 &&
        n / kColumns >= kMinColumnPanelsPerCu * num_sms &&
        k % kSegmentK == 0 && k / kSegmentK >= 2 * kStages &&
        num_sms == prop->multiProcessorCount && rhs.nbytes() > prop->l2CacheSize) {
        const auto smem = deep_gemm_int8::get_smem_config(kStages, k, kRows, kColumns, kSegmentK, 1);
        if (std::get<0>(smem) <= prop->sharedMemPerMultiprocessor)
            config = Config{num_sms, kRows, kColumns, kSegmentK, kWarpRows, kWarpColumns,
                            kSegmentK, kStages, dense_s2_opt, smem};
    }
}

} // namespace deep_gemm::fp8_channelwise
