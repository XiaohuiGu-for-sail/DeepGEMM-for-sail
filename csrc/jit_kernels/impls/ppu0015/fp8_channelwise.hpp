#pragma once

#include <torch/python.h>

#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/utils.hpp"
#include "cutlass/bfloat16.h"

namespace deep_gemm::fp8_channelwise {

static void check_input(const torch::Tensor& lhs) {
    TORCH_CHECK(is_ppu1v5_device() && lhs.scalar_type() == torch::kFloat8_e4m3fn,
                "Specialized channelwise GEMM requires FP8 on PPU 1.5");
}

struct Dense {
    static constexpr const char* extra_header = "";
    static constexpr const char* epilogue = "CollectiveEpilogue";
};

struct RowBias : Dense {
    static constexpr const char* extra_header = "#include <deep_gemm/impls/fp8_bias_epilogue.cuh>\n";
    static constexpr const char* epilogue = "Fp8RowBiasEpilogue<CollectiveEpilogue, true>";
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
static auto build(typename Native::Args& args, const torch::Tensor* row_bias) {
    auto& name = args.launch_info.kernel_name;
    if (row_bias) {
        args.kernel_params.collective_epilogue_params.ptr_C =
            reinterpret_cast<cutlass::bfloat16_t*>(row_bias->data_ptr<at::BFloat16>());
        name = "ppu0015_fp8_dense_row_bias";
        return compiler->build_cached<Runtime<Native, RowBias>>(name, args);
    }
    return compiler->build_cached<Native>(name, args);
}

} // namespace deep_gemm::fp8_channelwise
