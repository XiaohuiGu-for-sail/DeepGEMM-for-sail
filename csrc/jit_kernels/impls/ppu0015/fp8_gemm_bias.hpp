#pragma once

#include "fp8_gemm.hpp"

namespace deep_gemm {

template <class Native, bool RowFirst>
struct Fp8BiasRuntime final : LaunchRuntime<Fp8BiasRuntime<Native, RowFirst>> {
    using Args = typename Native::Args;

    static auto compile_key(const Args& args) {
        return Native::compile_key(args);
    }

    static std::string generate_impl(const Args& args) {
        Fp8KernelComponents components;
        components.epilogue = RowFirst ? "Fp8RowBiasEpilogue<DefaultEpilogueNoTsm, true>"
                                       : "Fp8RowBiasEpilogue<DefaultEpilogueNoTsm>";
        components.mainloop = "cute::conditional_t<BLOCK_K == 128 && SHAPE_K >= STAGES * 128 && !kUseNStageKernel, "
            "cutlass::gemm::collective::BiasPipeline<CollectiveMainloop, (SHAPE_K + 127) / 128>, CollectiveMainloop>";
        return Native::generate_impl(args, "deep_gemm/impls/fp8_bias_pipeline.cuh",
                                     "DeepGemmUniversal", "cute::_128", components);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        Native::launch_impl(kernel, config, args);
    }
};

static ConfigTuple fp8_bias_config(int m, int n, int k, int num_sms, const torch::Tensor& out) {
    constexpr int kScaleBlock = 128;
    constexpr int kCompactWarpRows = 48;
    constexpr int kCompactTileRows = 2 * kCompactWarpRows;
    constexpr int kWideTileRows = 4 * kCompactWarpRows;
    constexpr int kSingleTileBaseRows = kScaleBlock;
    constexpr int kColsPerTile = 2 * kScaleBlock;
    constexpr int kWideStages = 4;
    constexpr int kPipelineRings = 2;
    const int64_t column_tiles = n / kColsPerTile;
    std::optional<ConfigTuple> configs;
    // A wider row tile removes the second read of B and of the bias
    // once the column tiles can keep a full device wave occupied.
    if (n % kColsPerTile == 0 && column_tiles >= num_sms &&
        k / kScaleBlock >= kPipelineRings * kWideStages) {
        if (m > kSingleTileBaseRows && m <= kWideTileRows) {
            configs = deep_gemm_fp8_common::make_config_result(
                num_sms, k, kWideTileRows, kColsPerTile, kScaleBlock, kCompactWarpRows, 64, kWideStages);
        } else if (m > kSingleTileBaseRows / 2 && m <= kCompactTileRows) {
            configs = deep_gemm_fp8_common::make_config_result(
                num_sms, k, kCompactTileRows, kColsPerTile, kScaleBlock, kCompactWarpRows, 32, kWideStages);
        }
        if (configs && std::get<0>(std::get<7>(*configs)) >
                device_runtime->get_prop()->sharedMemPerMultiprocessor)
            configs.reset();
    }
    auto selected_config = fp8_config(m, n, k, num_sms, configs);
    constexpr int kDecodeRows = 16, kDecodeColumns = 64, kDecodeWarpColumns = 16;
    constexpr int kDecodeK = 128, kDecodeStages = 4, kMinRings = 2;
    const auto props = device_runtime->get_prop();
    const bool full_device = num_sms == props->multiProcessorCount;
    const bool adaptive = !configs && full_device && get_ppu_arch() == AC_PPU0015;
    // Decode fits in one row tile. A narrower column tile can fill idle
    // CUs without rereading the weights across multiple row tiles.
    if (adaptive && m <= kDecodeRows && n % kDecodeColumns == 0 && n / kDecodeColumns >= num_sms &&
        k % kDecodeK == 0 && k / kDecodeK >= kMinRings * kDecodeStages) {
        const int64_t cache = props->l2CacheSize;
        const int64_t scales = (int64_t(m) + ceil_div(n, kDecodeK)) * (k / kDecodeK) * sizeof(float);
        const int64_t inputs = (int64_t(m) + n) * k;
        const int64_t output = out.nbytes() + n * out.element_size();
        const bool resident = inputs + scales + output <= cache;
        const bool underfilled = std::get<0>(selected_config) < num_sms &&
            int64_t(n) * k >= 2 * cache && n / kDecodeColumns >= 2 * num_sms;
        if (resident || underfilled) {
            selected_config = deep_gemm_fp8_common::make_config_result(
                num_sms, k, kDecodeRows, kDecodeColumns, kDecodeK, kDecodeRows, kDecodeWarpColumns, kDecodeStages);
        }
    }

    // When a partial K panel follows a full ring, double the N span
    // to amortize the final panel and bias loads over a wider tile.
    if (adaptive && k % 128 && k >= 512 && n % 256 == 0 &&
        int64_t(m / 192) * (n / 256) >= num_sms) {
        selected_config = deep_gemm_fp8_common::make_config_result(
            num_sms, k, 192, 256, 128, 48, 64, 4);
    }
    constexpr int kBlockM = 96, kBlockN = 128, kBlockK = 128;
    constexpr int kWarpM = 48, kWarpN = 32;
    constexpr int kStages = 2, kTailStages = 3, kWaves = 2;
    const int panels = ceil_div(k, kBlockK);
    const bool partial_k = k % kBlockK != 0;
    const int stages = partial_k ? kTailStages : kStages;
    const int64_t tiles = int64_t(ceil_div(m, kBlockM)) * (n / kBlockN);
    // Issue the partial last K panel together with the full panels.
    // A complete reduction can instead reuse two stages for two rings.
    // Keep enough resident blocks to overlap the row stores with loads.
    if (adaptive && n % kBlockN == 0 && panels <= (partial_k ? kTailStages : 2 * kStages)) {
        const auto storage = deep_gemm_fp8_common::get_smem_config(stages, k, kBlockM, kBlockN, kBlockK);
        const int smem = std::get<0>(storage);
        const int capacity = props->sharedMemPerMultiprocessor;
        const int resident = smem > 0 ? capacity / smem : 0;
        if (resident && tiles >= int64_t(kWaves) * resident * num_sms)
            selected_config = ConfigTuple{num_sms, kBlockM, kBlockN, kBlockK, kWarpM, kWarpN, stages, storage};
    }
    return selected_config;
}

template <bool ScaleAKMajor>
static void fp8_gemm_bias(const torch::Tensor& lhs, const torch::Tensor& lhs_scales, const torch::Tensor& rhs,
                          const torch::Tensor& rhs_scales, const torch::Tensor& out, int m, int n, int k,
                          const torch::Tensor& bias) {
    using Native = PPU0015_FP8GemmRuntimeT<ScaleAKMajor>;
    const auto scale_a = fp8_scale_a<ScaleAKMajor>(lhs_scales);
    const auto selected_config = fp8_bias_config(m, n, k, get_num_sms(), out);
    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    auto SMSIZE = std::get<0>(smem_config);
    uint32_t kNumGroups = 1;

    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(num_sms_new);
    auto gemm_args = make_fp8_dense_gemm_args<Native>(lhs, scale_a, rhs, rhs_scales, out, m, n, k, num_sms_new);
    gemm_args.epilogueargs.callback.beta = 1;
    gemm_args.epilogueargs.ptr_C = reinterpret_cast<cutlass::bfloat16_t*>(bias.data_ptr<at::BFloat16>());
    gemm_args.epilogueargs.stride_C = {0, cute::Int<1>{}, 0};
    const auto params = Native::to_underlying_arguments_rtc(gemm_args, nullptr);

    constexpr int kMaxRingsForRowStore = 2;
    // Favor consecutive column stores when K is short enough for the
    // epilogue to matter and most CTAs have an unmasked M tile.
    const bool row_first_store = m >= 2 * block_m &&
        n % block_n == 0 && k % block_k == 0 && k / block_k <= kMaxRingsForRowStore * num_stages;
    const char* kernel_name = row_first_store ? "ppu0015_fp8_deep_gemm_row_bias_row_first" : "ppu0015_fp8_deep_gemm_row_bias";
    auto args = typename Native::Args{.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                                                     "Normal", "Default", kernel_name, false},
                                     .launch_args = {grid, block, SMSIZE},
                                     .kernel_params = params};

    if (row_first_store)
        launch_fp8<Fp8BiasRuntime<Native, true>>(args);
    else
        launch_fp8<Fp8BiasRuntime<Native, false>>(args);
}

}  // namespace deep_gemm
