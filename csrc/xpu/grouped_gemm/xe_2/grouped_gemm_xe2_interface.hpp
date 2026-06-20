/***************************************************************************************************
 * Copyright (c) 2025 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief CUTLASS Intel BMG MoE API example based on sycl-tla Group GEMM

*/
#include <torch/all.h>
#include "csrc/utils.h"

#include <cute/tensor.hpp>
#include <random>

#include <cute/util/compat.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>

#include "cutlass/kernel_hardware_info.h"
#include "cutlass/platform/platform.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/util/GPU_Clock.hpp"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/reference/device/gemm_complex.h"
#include "cutlass/util/reference/device/tensor_compare.h"
#include "cutlass/util/reference/host/tensor_fill.h"

#include "gemm_xe2_policy.hpp"
#include "grouped_gemm_xe2.hpp"

#pragma clang diagnostic ignored "-Wpass-failed"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace MoE {
using namespace cute;

static inline int parse_w8a8_grouped_gemm_policy_override(
    const char* env_val) {
  if (env_val == nullptr) {
    return 0;
  }
  const std::string value(env_val);
  if (value == "m8" || value == "M8" || value == "8") {
    return 8;
  }
  if (value == "m16" || value == "M16" || value == "16") {
    return 16;
  }
  if (value == "m32" || value == "M32" || value == "32") {
    return 32;
  }
  if (value == "base" || value == "BASE" || value == "w8a8" ||
      value == "W8A8") {
    return 128;
  }
  return 0;
}

static inline int get_w8a8_grouped_gemm_policy_override(
    const int gemm_n,
    const int gemm_k) {
  const char* shape_env = nullptr;
  if (gemm_n < gemm_k) {
    shape_env = std::getenv("VLLM_XPU_W8A8_GROUPED_GEMM_N_LT_K_POLICY");
  } else if (gemm_n > gemm_k) {
    shape_env = std::getenv("VLLM_XPU_W8A8_GROUPED_GEMM_N_GT_K_POLICY");
  }
  int shape_override = parse_w8a8_grouped_gemm_policy_override(shape_env);
  if (gemm_n > gemm_k && shape_override == 8) {
    return 0;
  }
  if (shape_override != 0) {
    return shape_override;
  }
  int override = parse_w8a8_grouped_gemm_policy_override(
      std::getenv("VLLM_XPU_W8A8_GROUPED_GEMM_POLICY"));
  if (gemm_n > gemm_k && override == 8) {
    return 0;
  }
  return override;
}

// type tag to define a unique sycl kernel name
template <typename, typename, typename, typename, char, char, class>
class GemmCuteName;

template <typename, typename, typename, typename, char, char, class>
class GemmCuteNameOffsets;

template <typename, typename, typename, typename, char, char, class>
class GemmCuteNameActiveOffsets;

template <typename, class>
class GemmCuteNameTopK8Gather;

template <typename, class>
class GemmCuteNameTopK8Gemm1;

template <
    char layoutA,
    char layoutB,
    class policy,
    typename ElementA,
    typename ElementB,
    typename ElementS,
    typename ElementBI,
    typename ElementD>
void MoEGEMMLauncher(
    sycl::queue& stream,
    const ElementA* activations,
    const ElementB* weights,
    const ElementS* scales,
    const float* activation_scales,
    const ElementBI* bias,
    ElementD* outputs,
    const int gemm_n,
    const int gemm_k,
    const int* rows_per_expert,
    const int num_experts,
    const int group_size,
  int32_t* atomic_buffer) {
  using ElementA_non_CV = cutlass::platform::remove_cv_t<ElementA>;
  using ElementB_non_CV = cutlass::platform::remove_cv_t<ElementB>;
  static constexpr bool is_w8a8_int8 =
      std::is_same_v<ElementA_non_CV, int8_t> &&
      std::is_same_v<ElementB_non_CV, int8_t>;
  using MmaInput = std::conditional_t<is_w8a8_int8, int8_t, ElementA_non_CV>;
  using MmaAccum = std::conditional_t<is_w8a8_int8, int32_t, float>;
  auto op = XE_DPAS_TT<8, MmaAccum, MmaInput>{};

  using WGTile = typename policy::WGTile;
  using SGLayout = typename policy::SGLayout;
  using MMA = typename TiledMMAHelper<
      MMA_Atom<decltype(op)>,
      Layout<WGTile>,
      SGLayout>::TiledMMA;
  auto mma = MMA{};

  int sm_count =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  auto MaxThreadsPerWorkgroup = size(mma);

  static constexpr int MaxThreadsPerSM = 512;

  TORCH_CHECK(
      MaxThreadsPerSM % MaxThreadsPerWorkgroup == 0,
      "MaxThreadsPerSM must be divisible by MaxThreadsPerWorkgroup")

  sycl::range<3> local(1, 1, MaxThreadsPerWorkgroup);
  sycl::range<3> global(
      1, sm_count * MaxThreadsPerSM / MaxThreadsPerWorkgroup, 1);

  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

  syclex::properties kernel_props{
      syclex::sub_group_size<16>, intelex::grf_size<256>};

  using GmemTiledCopyA = typename policy::GmemTiledCopyA;
  using GmemTiledCopyB = typename policy::GmemTiledCopyB;
  using GmemTiledCopyD = typename policy::GmemTiledCopyD;

  stream.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<int32_t, 1> local_mem(sycl::range<1>(1), cgh);
    cgh.parallel_for<GemmCuteName<
        ElementA,
        ElementB,
        ElementS,
        ElementD,
        layoutA,
        layoutB,
        policy>>(
        sycl::nd_range<3>{global * local, local}, kernel_props, [=](auto) {
          MoE::MoEGEMM<
              false,
              false,
              GmemTiledCopyA,
              GmemTiledCopyB,
              GmemTiledCopyD,
              layoutA,
              layoutB,
              'R'>(
              activations,
              weights,
              scales,
              activation_scales,
              bias,
              outputs,
              mma,
              rows_per_expert,
              nullptr,
              nullptr,
              num_experts,
              0,
              group_size,
              gemm_n,
              gemm_k,
              atomic_buffer,
              local_mem);
        });
  });
}

template <
    char layoutA,
    char layoutB,
    class policy,
    typename ElementA,
    typename ElementB,
    typename ElementS,
    typename ElementBI,
    typename ElementD>
void MoEGEMMLauncherOffsets(
    sycl::queue& stream,
    const ElementA* activations,
    const ElementB* weights,
    const ElementS* scales,
    const float* activation_scales,
    const ElementBI* bias,
    ElementD* outputs,
    const int gemm_n,
    const int gemm_k,
    const int64_t* expert_first_token_offset,
    const int num_experts,
    const int group_size,
    int32_t* atomic_buffer) {
  using ElementA_non_CV = cutlass::platform::remove_cv_t<ElementA>;
  using ElementB_non_CV = cutlass::platform::remove_cv_t<ElementB>;
  static constexpr bool is_w8a8_int8 =
      std::is_same_v<ElementA_non_CV, int8_t> &&
      std::is_same_v<ElementB_non_CV, int8_t>;
  using MmaInput = std::conditional_t<is_w8a8_int8, int8_t, ElementA_non_CV>;
  using MmaAccum = std::conditional_t<is_w8a8_int8, int32_t, float>;
  auto op = XE_DPAS_TT<8, MmaAccum, MmaInput>{};

  using WGTile = typename policy::WGTile;
  using SGLayout = typename policy::SGLayout;
  using MMA = typename TiledMMAHelper<
      MMA_Atom<decltype(op)>,
      Layout<WGTile>,
      SGLayout>::TiledMMA;
  auto mma = MMA{};

  int sm_count =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  auto MaxThreadsPerWorkgroup = size(mma);

  static constexpr int MaxThreadsPerSM = 512;

  TORCH_CHECK(
      MaxThreadsPerSM % MaxThreadsPerWorkgroup == 0,
      "MaxThreadsPerSM must be divisible by MaxThreadsPerWorkgroup")

  sycl::range<3> local(1, 1, MaxThreadsPerWorkgroup);
  sycl::range<3> global(
      1, sm_count * MaxThreadsPerSM / MaxThreadsPerWorkgroup, 1);

  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

  syclex::properties kernel_props{
      syclex::sub_group_size<16>, intelex::grf_size<256>};

  using GmemTiledCopyA = typename policy::GmemTiledCopyA;
  using GmemTiledCopyB = typename policy::GmemTiledCopyB;
  using GmemTiledCopyD = typename policy::GmemTiledCopyD;

  stream.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<int32_t, 1> local_mem(sycl::range<1>(1), cgh);
    cgh.parallel_for<GemmCuteNameOffsets<
        ElementA,
        ElementB,
        ElementS,
        ElementD,
        layoutA,
        layoutB,
        policy>>(
        sycl::nd_range<3>{global * local, local}, kernel_props, [=](auto) {
          MoE::MoEGEMM<
              true,
              false,
              GmemTiledCopyA,
              GmemTiledCopyB,
              GmemTiledCopyD,
              layoutA,
              layoutB,
              'R'>(
              activations,
              weights,
              scales,
              activation_scales,
              bias,
              outputs,
              mma,
              nullptr,
              expert_first_token_offset,
              nullptr,
              num_experts,
              0,
              group_size,
              gemm_n,
              gemm_k,
              atomic_buffer,
              local_mem);
        });
  });
}

template <
    char layoutA,
    char layoutB,
    class policy,
    typename ElementA,
    typename ElementB,
    typename ElementS,
    typename ElementBI,
    typename ElementD>
void MoEGEMMLauncherActiveOffsets(
    sycl::queue& stream,
    const ElementA* activations,
    const ElementB* weights,
    const ElementS* scales,
    const float* activation_scales,
    const ElementBI* bias,
    ElementD* outputs,
    const int gemm_n,
    const int gemm_k,
    const int64_t* expert_first_token_offset,
    const int32_t* active_expert_ids,
    const int num_experts,
    const int num_active_experts,
    const int group_size,
    int32_t* atomic_buffer) {
  using ElementA_non_CV = cutlass::platform::remove_cv_t<ElementA>;
  using ElementB_non_CV = cutlass::platform::remove_cv_t<ElementB>;
  static constexpr bool is_w8a8_int8 =
      std::is_same_v<ElementA_non_CV, int8_t> &&
      std::is_same_v<ElementB_non_CV, int8_t>;
  using MmaInput = std::conditional_t<is_w8a8_int8, int8_t, ElementA_non_CV>;
  using MmaAccum = std::conditional_t<is_w8a8_int8, int32_t, float>;
  auto op = XE_DPAS_TT<8, MmaAccum, MmaInput>{};

  using WGTile = typename policy::WGTile;
  using SGLayout = typename policy::SGLayout;
  using MMA = typename TiledMMAHelper<
      MMA_Atom<decltype(op)>,
      Layout<WGTile>,
      SGLayout>::TiledMMA;
  auto mma = MMA{};

  int sm_count =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  auto MaxThreadsPerWorkgroup = size(mma);

  static constexpr int MaxThreadsPerSM = 512;

  TORCH_CHECK(
      MaxThreadsPerSM % MaxThreadsPerWorkgroup == 0,
      "MaxThreadsPerSM must be divisible by MaxThreadsPerWorkgroup")

  sycl::range<3> local(1, 1, MaxThreadsPerWorkgroup);
  sycl::range<3> global(
      1, sm_count * MaxThreadsPerSM / MaxThreadsPerWorkgroup, 1);

  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

  syclex::properties kernel_props{
      syclex::sub_group_size<16>, intelex::grf_size<256>};

  using GmemTiledCopyA = typename policy::GmemTiledCopyA;
  using GmemTiledCopyB = typename policy::GmemTiledCopyB;
  using GmemTiledCopyD = typename policy::GmemTiledCopyD;

  stream.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<int32_t, 1> local_mem(sycl::range<1>(1), cgh);
    cgh.parallel_for<GemmCuteNameActiveOffsets<
        ElementA,
        ElementB,
        ElementS,
        ElementD,
        layoutA,
        layoutB,
        policy>>(
        sycl::nd_range<3>{global * local, local}, kernel_props, [=](auto) {
          MoE::MoEGEMM<
              true,
              true,
              GmemTiledCopyA,
              GmemTiledCopyB,
              GmemTiledCopyD,
              layoutA,
              layoutB,
              'R'>(
              activations,
              weights,
              scales,
              activation_scales,
              bias,
              outputs,
              mma,
              nullptr,
              expert_first_token_offset,
              active_expert_ids,
              num_experts,
              num_active_experts,
              group_size,
              gemm_n,
              gemm_k,
              atomic_buffer,
              local_mem);
        });
  });
}

at::Tensor cutlass_grouped_gemm_xe2_impl(
    at::Tensor& ptr_A,
    at::Tensor& ptr_B,
    const c10::optional<at::Tensor>& ptr_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    at::Tensor& ptr_D,
    at::Tensor& rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    bool is_B_int4,
    bool is_B_mxfp4) {
  auto& dpcpp_queue =
      at::xpu::getCurrentXPUStream(ptr_A.device().index()).queue();
  auto A_dtype = ptr_A.dtype();
  auto B_dtype = ptr_B.dtype();
  bool is_weight_fp8 =
      ((B_dtype == at::kFloat8_e4m3fn) || (B_dtype == at::kFloat8_e5m2));

  TORCH_CHECK(N % 32 == 0, "N must be divisible by 32");

  TORCH_CHECK(ptr_A.dim() == 2, "ptr_A must be 2D [Total_M, K]");
  TORCH_CHECK(ptr_B.dim() == 3, "ptr_B must be 3D [num_experts, K, N]");
  TORCH_CHECK(ptr_D.dim() == 2, "ptr_D must be 2D [Total_M, N]");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dim() == 2, "ptr_bias must be 2D [num_experts, N]");
  }

  TORCH_CHECK(ptr_A.is_contiguous(), "ptr_A must be contiguous");
  TORCH_CHECK(ptr_B.is_contiguous(), "ptr_B must be contiguous");
  TORCH_CHECK(ptr_D.is_contiguous(), "ptr_D must be contiguous");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->is_contiguous(), "ptr_bias must be contiguous");
  }

  int A_total_M = ptr_A.size(0);
  int A_K = ptr_A.size(1);

  int B_E = ptr_B.size(0);
  int B_K = ptr_B.size(1);
  int B_N = ptr_B.size(2);
  if (is_B_int4 || is_B_mxfp4) {
    B_K = ptr_B.size(2) * 2;
    B_N = ptr_B.size(1);
  }

  int D_total_M = ptr_D.size(0);
  int D_N = ptr_D.size(1);
  int group_size = -1;
  int A_avg_M = A_total_M / num_experts;

  TORCH_CHECK(B_E == num_experts, "ptr_B.size(0) must match num_experts");
  TORCH_CHECK(A_total_M == D_total_M, "ptr_A.size(0) must match ptr_D.size(0)");
  TORCH_CHECK(A_K == B_K && B_K == K, "ptr_A.size(1) must match ptr_B.size(1)");
  TORCH_CHECK(B_N == D_N && D_N == N, "ptr_B.size(2) must match ptr_D.size(1)");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(
        ptr_bias->size(0) == num_experts,
        "ptr_bias.size(0) must match num_experts");
    TORCH_CHECK(ptr_bias->size(1) == N, "ptr_bias.size(1) must match N");
  }

  at::Tensor atomic_buffer =
      at::empty({static_cast<long>(1)}, ptr_A.options().dtype(at::kInt));
  const float* activation_scales = nullptr;

#define MoEGEMMLauncherCallER(                                                \
    LayoutA, LayoutB, Policy, ElementA, ElementB, ElementS, ElementBI,         \
    ElementD)                                                                 \
  MoEGEMMLauncher<LayoutA, LayoutB, Policy>(                                  \
      dpcpp_queue,                                                            \
      reinterpret_cast<ElementA*>(ptr_A.data_ptr()),                          \
      reinterpret_cast<ElementB*>(ptr_B.data_ptr()),                          \
      ptr_scales.has_value()                                                  \
          ? reinterpret_cast<ElementS*>(ptr_scales->data_ptr())               \
          : static_cast<ElementS*>(nullptr),                                  \
      activation_scales,                                                      \
      ptr_bias.has_value() ? reinterpret_cast<ElementBI*>(ptr_bias->data_ptr())\
                           : static_cast<ElementBI*>(nullptr),                \
      reinterpret_cast<ElementD*>(ptr_D.data_ptr()),                          \
      N,                                                                      \
      K,                                                                      \
      reinterpret_cast<int*>(rows_per_expert.data_ptr()),                     \
      num_experts,                                                            \
      group_size,                                                             \
      static_cast<int*>(atomic_buffer.data_ptr()));

  if (is_B_int4 || is_B_mxfp4) {
    TORCH_CHECK(ptr_scales.has_value(), "w8a16 grouped gemm must have scales");
    TORCH_CHECK(ptr_scales->is_contiguous(), "ptr_scales must be contiguous");
    TORCH_CHECK(
        ptr_scales->dim() == 3,
        "ptr_scales of int4 must be 3D [num_experts, group_num, N]");
    TORCH_CHECK(
        ptr_scales->size(0) == num_experts,
        "ptr_scales.size(0) of int4 must match num_experts");
    TORCH_CHECK(
        K % ptr_scales->size(2) == 0,
        "ptr_scales.size(2) of int4 must be divisible by K");
    TORCH_CHECK(
        ptr_scales->size(1) == N, "ptr_scales.size(1) of int4 must match N");
    int group_num = ptr_scales->size(2);
    group_size = K / group_num;

    TORCH_CHECK(
        group_size == 32 || group_size == 64 || group_size == 128 ||
            group_size == 256,
        "group_size must be 32, 64, 128 or 256");

#define W4A16LauncherCallER(policy)                                         \
  if (is_B_int4) {                                                          \
    if (A_dtype == at::kBFloat16) {                                         \
      using scalar_t = bfloat16_t;                                          \
      MoEGEMMLauncherCallER(                                                \
          'R', 'C', policy, scalar_t, uint8_t, scalar_t, scalar_t,          \
          scalar_t);                                                        \
    } else if (A_dtype == at::kHalf) {                                      \
      using scalar_t = half_t;                                              \
      MoEGEMMLauncherCallER(                                                \
          'R', 'C', policy, scalar_t, uint8_t, scalar_t, scalar_t,          \
          scalar_t);                                                        \
    }                                                                       \
  } else if (is_B_mxfp4) {                                                  \
    if (A_dtype == at::kBFloat16) {                                         \
      using scalar_t = bfloat16_t;                                          \
      MoEGEMMLauncherCallER(                                                \
          'R', 'C', policy, scalar_t, uint8_t, uint8_t, scalar_t, scalar_t);\
    } else if (A_dtype == at::kHalf) {                                      \
      using scalar_t = half_t;                                              \
      MoEGEMMLauncherCallER(                                                \
          'R', 'C', policy, scalar_t, uint8_t, uint8_t, scalar_t, scalar_t);\
    }                                                                       \
  }

    if (A_avg_M <= 4) {
      using policy = w4a16_policy_m_8;
      W4A16LauncherCallER(policy);
    } else if (A_avg_M <= 8) {
      using policy = w4a16_policy_m_16;
      W4A16LauncherCallER(policy);
    } else if (A_avg_M <= 128) {
      using policy = w4a16_policy_m_32;
      W4A16LauncherCallER(policy);
    } else {
      using policy = w4a16_policy;
      W4A16LauncherCallER(policy);
    }
#undef W4A16LauncherCallER
  } else if (is_weight_fp8) {
    TORCH_CHECK(ptr_scales.has_value(), "w8a16 grouped gemm must have scales");
    TORCH_CHECK(ptr_scales->is_contiguous(), "ptr_scales must be contiguous");
    TORCH_CHECK(
        ptr_scales->dim() == 1, "ptr_scales of fp8 must be 1D [num_experts]");
    TORCH_CHECK(
        ptr_scales->size(0) == num_experts,
        "ptr_scales.size(0) of fp8 must match num_experts");
    TORCH_CHECK(ptr_scales->dtype() == at::kFloat, "ptr_scales must be float");

#define W8A16LauncherCallER(policy)                                         \
  if (B_dtype == at::kFloat8_e4m3fn && A_dtype == at::kHalf) {              \
    using scalar_t = half_t;                                                \
    MoEGEMMLauncherCallER(                                                  \
        'R', 'R', policy, scalar_t, float_e4m3_t, float, scalar_t,          \
        scalar_t);                                                          \
  } else if (B_dtype == at::kFloat8_e5m2 && A_dtype == at::kHalf) {         \
    using scalar_t = half_t;                                                \
    MoEGEMMLauncherCallER(                                                  \
        'R', 'R', policy, scalar_t, float_e5m2_t, float, scalar_t,          \
        scalar_t);                                                          \
  } else if (B_dtype == at::kFloat8_e4m3fn && A_dtype == at::kBFloat16) {   \
    using scalar_t = bfloat16_t;                                            \
    MoEGEMMLauncherCallER(                                                  \
        'R', 'R', policy, scalar_t, float_e4m3_t, float, scalar_t,          \
        scalar_t);                                                          \
  } else if (B_dtype == at::kFloat8_e5m2 && A_dtype == at::kBFloat16) {     \
    using scalar_t = bfloat16_t;                                            \
    MoEGEMMLauncherCallER(                                                  \
        'R', 'R', policy, scalar_t, float_e5m2_t, float, scalar_t,          \
        scalar_t);                                                          \
  }

    if (A_avg_M <= 8) {
      using policy = w8a16_policy_m_16;
      W8A16LauncherCallER(policy);
    } else if (A_avg_M <= 32) {
      using policy = w8a16_policy_m_32;
      W8A16LauncherCallER(policy);
    } else {
      using policy = w8a16_policy;
      W8A16LauncherCallER(policy);
    }
#undef W8A16LauncherCallER
  } else {
    TORCH_CHECK(
        !ptr_scales.has_value(), "w16a16 grouped gemm must not have scales");

#define W16A16LauncherCallER(policy)                                       \
  if (A_dtype == at::kBFloat16) {                                          \
    using scalar_t = bfloat16_t;                                           \
    MoEGEMMLauncherCallER(                                                 \
        'R', 'R', policy, scalar_t, scalar_t, scalar_t, scalar_t,          \
        scalar_t);                                                         \
  } else if (A_dtype == at::kHalf) {                                       \
    using scalar_t = half_t;                                               \
    MoEGEMMLauncherCallER(                                                 \
        'R', 'R', policy, scalar_t, scalar_t, scalar_t, scalar_t,          \
        scalar_t);                                                         \
  }

    if (A_avg_M <= 8) {
      using policy = w16a16_policy_m_16;
      W16A16LauncherCallER(policy);
    } else if (A_avg_M <= 16) {
      using policy = w16a16_policy_m_32;
      W16A16LauncherCallER(policy);
    } else {
      if (B_N <= 64) {
        using policy = w16a16_policy_n_64;
        W16A16LauncherCallER(policy);
      } else if (B_N <= 512) {
        using policy = w16a16_policy_n_128;
        W16A16LauncherCallER(policy);
      } else {
        using policy = w16a16_policy;
        W16A16LauncherCallER(policy);
      }
    }
#undef W16A16LauncherCallER
  }
#undef MoEGEMMLauncherCallER
  return ptr_D;
}

at::Tensor cutlass_grouped_gemm_w8a8_int8_xe2_impl(
    at::Tensor& ptr_A,
    at::Tensor& ptr_A_scales,
    at::Tensor& ptr_B,
    at::Tensor& ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    at::Tensor& ptr_D,
    at::Tensor& rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts) {
  auto& dpcpp_queue =
      at::xpu::getCurrentXPUStream(ptr_A.device().index()).queue();
  auto A_dtype = ptr_A.dtype();
  auto B_dtype = ptr_B.dtype();
  auto D_dtype = ptr_D.dtype();

  TORCH_CHECK(N % 32 == 0, "N must be divisible by 32");
  TORCH_CHECK(A_dtype == at::kChar, "ptr_A must be int8");
  TORCH_CHECK(B_dtype == at::kChar, "ptr_B must be int8");
  TORCH_CHECK(
      D_dtype == at::kBFloat16 || D_dtype == at::kHalf,
      "ptr_D must be bfloat16 or float16");
  TORCH_CHECK(ptr_A_scales.dtype() == at::kFloat, "ptr_A_scales must be float");
  TORCH_CHECK(ptr_B_scales.dtype() == at::kFloat, "ptr_B_scales must be float");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dtype() == at::kFloat, "ptr_bias must be float");
  }

  TORCH_CHECK(ptr_A.dim() == 2, "ptr_A must be 2D [Total_M, K]");
  TORCH_CHECK(ptr_B.dim() == 3, "ptr_B must be 3D [num_experts, K, N]");
  TORCH_CHECK(ptr_D.dim() == 2, "ptr_D must be 2D [Total_M, N]");
  TORCH_CHECK(
      ptr_A_scales.dim() == 1 ||
          (ptr_A_scales.dim() == 2 && ptr_A_scales.size(1) == 1),
      "ptr_A_scales must be 1D [Total_M] or 2D [Total_M, 1]");
  TORCH_CHECK(
      ptr_B_scales.dim() == 2,
      "ptr_B_scales must be 2D [num_experts, N]");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dim() == 2, "ptr_bias must be 2D [num_experts, N]");
  }

  TORCH_CHECK(ptr_A.is_contiguous(), "ptr_A must be contiguous");
  TORCH_CHECK(ptr_A_scales.is_contiguous(), "ptr_A_scales must be contiguous");
  TORCH_CHECK(ptr_B.is_contiguous(), "ptr_B must be contiguous");
  TORCH_CHECK(ptr_B_scales.is_contiguous(), "ptr_B_scales must be contiguous");
  TORCH_CHECK(ptr_D.is_contiguous(), "ptr_D must be contiguous");
  TORCH_CHECK(rows_per_expert.is_contiguous(), "rows_per_expert must be contiguous");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->is_contiguous(), "ptr_bias must be contiguous");
  }

  int A_total_M = ptr_A.size(0);
  int A_K = ptr_A.size(1);
  int B_E = ptr_B.size(0);
  int B_K = ptr_B.size(1);
  int B_N = ptr_B.size(2);
  int D_total_M = ptr_D.size(0);
  int D_N = ptr_D.size(1);
  int A_avg_M = A_total_M / num_experts;
  int group_size = -1;

  TORCH_CHECK(B_E == num_experts, "ptr_B.size(0) must match num_experts");
  TORCH_CHECK(A_total_M == D_total_M, "ptr_A.size(0) must match ptr_D.size(0)");
  TORCH_CHECK(A_K == B_K && B_K == K, "ptr_A.size(1) must match ptr_B.size(1)");
  TORCH_CHECK(B_N == D_N && D_N == N, "ptr_B.size(2) must match ptr_D.size(1)");
  TORCH_CHECK(
      ptr_A_scales.size(0) == A_total_M,
      "ptr_A_scales.size(0) must match ptr_A.size(0)");
  TORCH_CHECK(
      ptr_B_scales.size(0) == num_experts,
      "ptr_B_scales.size(0) must match num_experts");
  TORCH_CHECK(
      ptr_B_scales.size(1) == N, "ptr_B_scales.size(1) must match N");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(
        ptr_bias->size(0) == num_experts,
        "ptr_bias.size(0) must match num_experts");
    TORCH_CHECK(ptr_bias->size(1) == N, "ptr_bias.size(1) must match N");
  }

  at::Tensor atomic_buffer =
      at::empty({static_cast<long>(1)}, ptr_A.options().dtype(at::kInt));

#define W8A8MoEGEMMLauncherCallER(Policy, ElementD)                         \
  MoEGEMMLauncher<'R', 'R', Policy>(                                         \
      dpcpp_queue,                                                           \
      reinterpret_cast<int8_t*>(ptr_A.data_ptr()),                           \
      reinterpret_cast<int8_t*>(ptr_B.data_ptr()),                           \
      reinterpret_cast<float*>(ptr_B_scales.data_ptr()),                     \
      reinterpret_cast<float*>(ptr_A_scales.data_ptr()),                     \
      ptr_bias.has_value() ? reinterpret_cast<float*>(ptr_bias->data_ptr())  \
                           : static_cast<float*>(nullptr),                  \
      reinterpret_cast<ElementD*>(ptr_D.data_ptr()),                         \
      N,                                                                     \
      K,                                                                     \
      reinterpret_cast<int*>(rows_per_expert.data_ptr()),                    \
      num_experts,                                                           \
      group_size,                                                            \
      static_cast<int*>(atomic_buffer.data_ptr()));

#define W8A8LauncherCallER(policy)             \
  if (D_dtype == at::kBFloat16) {              \
    using out_t = bfloat16_t;                  \
    W8A8MoEGEMMLauncherCallER(policy, out_t);  \
  } else if (D_dtype == at::kHalf) {           \
    using out_t = half_t;                      \
    W8A8MoEGEMMLauncherCallER(policy, out_t);  \
  }

  const int policy_override =
      get_w8a8_grouped_gemm_policy_override(N, K);
  if (policy_override == 8) {
    using policy = w8a16_policy_m_8;
    W8A8LauncherCallER(policy);
  } else if (policy_override == 16) {
    using policy = w8a16_policy_m_16;
    W8A8LauncherCallER(policy);
  } else if (policy_override == 32) {
    using policy = w8a16_policy_m_32;
    W8A8LauncherCallER(policy);
  } else if (policy_override == 128) {
    using policy = w8a8_policy;
    W8A8LauncherCallER(policy);
  } else {
    if (A_avg_M <= 8) {
      using policy = w8a16_policy_m_16;
      W8A8LauncherCallER(policy);
    } else if (A_avg_M <= 32) {
      using policy = w8a16_policy_m_32;
      W8A8LauncherCallER(policy);
    } else {
      using policy = w8a8_policy;
      W8A8LauncherCallER(policy);
    }
  }
#undef W8A8LauncherCallER
#undef W8A8MoEGEMMLauncherCallER

  return ptr_D;
}

at::Tensor cutlass_grouped_gemm_w8a8_int8_xe2_offsets_impl(
    at::Tensor& ptr_A,
    at::Tensor& ptr_A_scales,
    at::Tensor& ptr_B,
    at::Tensor& ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    at::Tensor& ptr_D,
    at::Tensor& expert_first_token_offset,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    int* external_atomic_buffer = nullptr) {
  auto& dpcpp_queue =
      at::xpu::getCurrentXPUStream(ptr_A.device().index()).queue();
  auto A_dtype = ptr_A.dtype();
  auto B_dtype = ptr_B.dtype();
  auto D_dtype = ptr_D.dtype();

  TORCH_CHECK(N % 32 == 0, "N must be divisible by 32");
  TORCH_CHECK(A_dtype == at::kChar, "ptr_A must be int8");
  TORCH_CHECK(B_dtype == at::kChar, "ptr_B must be int8");
  TORCH_CHECK(
      D_dtype == at::kBFloat16 || D_dtype == at::kHalf,
      "ptr_D must be bfloat16 or float16");
  TORCH_CHECK(ptr_A_scales.dtype() == at::kFloat, "ptr_A_scales must be float");
  TORCH_CHECK(ptr_B_scales.dtype() == at::kFloat, "ptr_B_scales must be float");
  TORCH_CHECK(
      expert_first_token_offset.dtype() == at::kLong,
      "expert_first_token_offset must be int64");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dtype() == at::kFloat, "ptr_bias must be float");
  }

  TORCH_CHECK(ptr_A.dim() == 2, "ptr_A must be 2D [Total_M, K]");
  TORCH_CHECK(ptr_B.dim() == 3, "ptr_B must be 3D [num_experts, K, N]");
  TORCH_CHECK(ptr_D.dim() == 2, "ptr_D must be 2D [Total_M, N]");
  TORCH_CHECK(
      ptr_A_scales.dim() == 1 ||
          (ptr_A_scales.dim() == 2 && ptr_A_scales.size(1) == 1),
      "ptr_A_scales must be 1D [Total_M] or 2D [Total_M, 1]");
  TORCH_CHECK(
      ptr_B_scales.dim() == 2,
      "ptr_B_scales must be 2D [num_experts, N]");
  TORCH_CHECK(
      expert_first_token_offset.dim() == 1,
      "expert_first_token_offset must be 1D [num_experts + 1]");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dim() == 2, "ptr_bias must be 2D [num_experts, N]");
  }

  TORCH_CHECK(ptr_A.is_contiguous(), "ptr_A must be contiguous");
  TORCH_CHECK(ptr_A_scales.is_contiguous(), "ptr_A_scales must be contiguous");
  TORCH_CHECK(ptr_B.is_contiguous(), "ptr_B must be contiguous");
  TORCH_CHECK(ptr_B_scales.is_contiguous(), "ptr_B_scales must be contiguous");
  TORCH_CHECK(ptr_D.is_contiguous(), "ptr_D must be contiguous");
  TORCH_CHECK(
      expert_first_token_offset.is_contiguous(),
      "expert_first_token_offset must be contiguous");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->is_contiguous(), "ptr_bias must be contiguous");
  }

  int A_total_M = ptr_A.size(0);
  int A_K = ptr_A.size(1);
  int B_E = ptr_B.size(0);
  int B_K = ptr_B.size(1);
  int B_N = ptr_B.size(2);
  int D_total_M = ptr_D.size(0);
  int D_N = ptr_D.size(1);
  int A_avg_M = A_total_M / num_experts;
  int group_size = -1;

  TORCH_CHECK(B_E == num_experts, "ptr_B.size(0) must match num_experts");
  TORCH_CHECK(A_total_M == D_total_M, "ptr_A.size(0) must match ptr_D.size(0)");
  TORCH_CHECK(A_K == B_K && B_K == K, "ptr_A.size(1) must match ptr_B.size(1)");
  TORCH_CHECK(B_N == D_N && D_N == N, "ptr_B.size(2) must match ptr_D.size(1)");
  TORCH_CHECK(
      ptr_A_scales.size(0) == A_total_M,
      "ptr_A_scales.size(0) must match ptr_A.size(0)");
  TORCH_CHECK(
      ptr_B_scales.size(0) == num_experts,
      "ptr_B_scales.size(0) must match num_experts");
  TORCH_CHECK(
      ptr_B_scales.size(1) == N, "ptr_B_scales.size(1) must match N");
  TORCH_CHECK(
      expert_first_token_offset.size(0) == num_experts + 1,
      "expert_first_token_offset must be [num_experts + 1]");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(
        ptr_bias->size(0) == num_experts,
        "ptr_bias.size(0) must match num_experts");
    TORCH_CHECK(ptr_bias->size(1) == N, "ptr_bias.size(1) must match N");
  }

  at::Tensor owned_atomic_buffer;
  int* atomic_buffer_ptr = external_atomic_buffer;
  if (atomic_buffer_ptr == nullptr) {
    owned_atomic_buffer =
        at::empty({static_cast<long>(1)}, ptr_A.options().dtype(at::kInt));
    atomic_buffer_ptr = static_cast<int*>(owned_atomic_buffer.data_ptr());
  }

#define W8A8MoEGEMMLauncherOffsetsCallER(Policy, ElementD)                  \
  MoEGEMMLauncherOffsets<'R', 'R', Policy>(                                  \
      dpcpp_queue,                                                           \
      reinterpret_cast<int8_t*>(ptr_A.data_ptr()),                           \
      reinterpret_cast<int8_t*>(ptr_B.data_ptr()),                           \
      reinterpret_cast<float*>(ptr_B_scales.data_ptr()),                     \
      reinterpret_cast<float*>(ptr_A_scales.data_ptr()),                     \
      ptr_bias.has_value() ? reinterpret_cast<float*>(ptr_bias->data_ptr())  \
                           : static_cast<float*>(nullptr),                   \
      reinterpret_cast<ElementD*>(ptr_D.data_ptr()),                         \
      N,                                                                     \
      K,                                                                     \
      reinterpret_cast<int64_t*>(expert_first_token_offset.data_ptr()),      \
      num_experts,                                                           \
      group_size,                                                            \
      atomic_buffer_ptr);

#define W8A8OffsetsLauncherCallER(policy)       \
  if (D_dtype == at::kBFloat16) {               \
    using out_t = bfloat16_t;                   \
    W8A8MoEGEMMLauncherOffsetsCallER(policy, out_t); \
  } else if (D_dtype == at::kHalf) {            \
    using out_t = half_t;                       \
    W8A8MoEGEMMLauncherOffsetsCallER(policy, out_t); \
  }

  const int policy_override =
      get_w8a8_grouped_gemm_policy_override(N, K);
  if (policy_override == 8) {
    using policy = w8a16_policy_m_8;
    W8A8OffsetsLauncherCallER(policy);
  } else if (policy_override == 16) {
    using policy = w8a16_policy_m_16;
    W8A8OffsetsLauncherCallER(policy);
  } else if (policy_override == 32) {
    using policy = w8a16_policy_m_32;
    W8A8OffsetsLauncherCallER(policy);
  } else if (policy_override == 128) {
    using policy = w8a8_policy;
    W8A8OffsetsLauncherCallER(policy);
  } else {
    if (A_avg_M <= 8) {
      using policy = w8a16_policy_m_16;
      W8A8OffsetsLauncherCallER(policy);
    } else if (A_avg_M <= 32) {
      using policy = w8a16_policy_m_32;
      W8A8OffsetsLauncherCallER(policy);
    } else {
      using policy = w8a8_policy;
      W8A8OffsetsLauncherCallER(policy);
    }
  }
#undef W8A8OffsetsLauncherCallER
#undef W8A8MoEGEMMLauncherOffsetsCallER

  return ptr_D;
}

at::Tensor cutlass_grouped_gemm_w8a8_int8_xe2_active_offsets_impl(
    at::Tensor& ptr_A,
    at::Tensor& ptr_A_scales,
    at::Tensor& ptr_B,
    at::Tensor& ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    at::Tensor& ptr_D,
    at::Tensor& expert_first_token_offset,
    at::Tensor& active_expert_ids,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    int64_t num_active_experts) {
  auto& dpcpp_queue =
      at::xpu::getCurrentXPUStream(ptr_A.device().index()).queue();
  auto A_dtype = ptr_A.dtype();
  auto B_dtype = ptr_B.dtype();
  auto D_dtype = ptr_D.dtype();

  TORCH_CHECK(N % 32 == 0, "N must be divisible by 32");
  TORCH_CHECK(A_dtype == at::kChar, "ptr_A must be int8");
  TORCH_CHECK(B_dtype == at::kChar, "ptr_B must be int8");
  TORCH_CHECK(
      D_dtype == at::kBFloat16 || D_dtype == at::kHalf,
      "ptr_D must be bfloat16 or float16");
  TORCH_CHECK(ptr_A_scales.dtype() == at::kFloat, "ptr_A_scales must be float");
  TORCH_CHECK(ptr_B_scales.dtype() == at::kFloat, "ptr_B_scales must be float");
  TORCH_CHECK(
      expert_first_token_offset.dtype() == at::kLong,
      "expert_first_token_offset must be int64");
  TORCH_CHECK(
      active_expert_ids.dtype() == at::kInt,
      "active_expert_ids must be int32");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dtype() == at::kFloat, "ptr_bias must be float");
  }

  TORCH_CHECK(ptr_A.dim() == 2, "ptr_A must be 2D [Total_M, K]");
  TORCH_CHECK(ptr_B.dim() == 3, "ptr_B must be 3D [num_experts, K, N]");
  TORCH_CHECK(ptr_D.dim() == 2, "ptr_D must be 2D [Total_M, N]");
  TORCH_CHECK(
      ptr_A_scales.dim() == 1 ||
          (ptr_A_scales.dim() == 2 && ptr_A_scales.size(1) == 1),
      "ptr_A_scales must be 1D [Total_M] or 2D [Total_M, 1]");
  TORCH_CHECK(
      ptr_B_scales.dim() == 2,
      "ptr_B_scales must be 2D [num_experts, N]");
  TORCH_CHECK(
      expert_first_token_offset.dim() == 1,
      "expert_first_token_offset must be 1D [num_experts + 1]");
  TORCH_CHECK(active_expert_ids.dim() == 1, "active_expert_ids must be 1D");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dim() == 2, "ptr_bias must be 2D [num_experts, N]");
  }

  TORCH_CHECK(ptr_A.is_contiguous(), "ptr_A must be contiguous");
  TORCH_CHECK(ptr_A_scales.is_contiguous(), "ptr_A_scales must be contiguous");
  TORCH_CHECK(ptr_B.is_contiguous(), "ptr_B must be contiguous");
  TORCH_CHECK(ptr_B_scales.is_contiguous(), "ptr_B_scales must be contiguous");
  TORCH_CHECK(ptr_D.is_contiguous(), "ptr_D must be contiguous");
  TORCH_CHECK(
      expert_first_token_offset.is_contiguous(),
      "expert_first_token_offset must be contiguous");
  TORCH_CHECK(active_expert_ids.is_contiguous(), "active_expert_ids must be contiguous");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->is_contiguous(), "ptr_bias must be contiguous");
  }

  int A_total_M = ptr_A.size(0);
  int A_K = ptr_A.size(1);
  int B_E = ptr_B.size(0);
  int B_K = ptr_B.size(1);
  int B_N = ptr_B.size(2);
  int D_total_M = ptr_D.size(0);
  int D_N = ptr_D.size(1);
  int A_avg_M = A_total_M / num_experts;
  int group_size = -1;

  TORCH_CHECK(num_active_experts >= 0, "num_active_experts must be non-negative");
  TORCH_CHECK(
      active_expert_ids.size(0) >= num_active_experts,
      "active_expert_ids size must cover num_active_experts");
  TORCH_CHECK(B_E == num_experts, "ptr_B.size(0) must match num_experts");
  TORCH_CHECK(A_total_M == D_total_M, "ptr_A.size(0) must match ptr_D.size(0)");
  TORCH_CHECK(A_K == B_K && B_K == K, "ptr_A.size(1) must match ptr_B.size(1)");
  TORCH_CHECK(B_N == D_N && D_N == N, "ptr_B.size(2) must match ptr_D.size(1)");
  TORCH_CHECK(
      ptr_A_scales.size(0) == A_total_M,
      "ptr_A_scales.size(0) must match ptr_A.size(0)");
  TORCH_CHECK(
      ptr_B_scales.size(0) == num_experts,
      "ptr_B_scales.size(0) must match num_experts");
  TORCH_CHECK(
      ptr_B_scales.size(1) == N, "ptr_B_scales.size(1) must match N");
  TORCH_CHECK(
      expert_first_token_offset.size(0) == num_experts + 1,
      "expert_first_token_offset must be [num_experts + 1]");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(
        ptr_bias->size(0) == num_experts,
        "ptr_bias.size(0) must match num_experts");
    TORCH_CHECK(ptr_bias->size(1) == N, "ptr_bias.size(1) must match N");
  }

  at::Tensor atomic_buffer =
      at::empty({static_cast<long>(1)}, ptr_A.options().dtype(at::kInt));

#define W8A8MoEGEMMLauncherActiveOffsetsCallER(Policy, ElementD)            \
  MoEGEMMLauncherActiveOffsets<'R', 'R', Policy>(                            \
      dpcpp_queue,                                                           \
      reinterpret_cast<int8_t*>(ptr_A.data_ptr()),                           \
      reinterpret_cast<int8_t*>(ptr_B.data_ptr()),                           \
      reinterpret_cast<float*>(ptr_B_scales.data_ptr()),                     \
      reinterpret_cast<float*>(ptr_A_scales.data_ptr()),                     \
      ptr_bias.has_value() ? reinterpret_cast<float*>(ptr_bias->data_ptr())  \
                           : static_cast<float*>(nullptr),                   \
      reinterpret_cast<ElementD*>(ptr_D.data_ptr()),                         \
      N,                                                                     \
      K,                                                                     \
      reinterpret_cast<int64_t*>(expert_first_token_offset.data_ptr()),      \
      reinterpret_cast<int32_t*>(active_expert_ids.data_ptr()),              \
      num_experts,                                                           \
      num_active_experts,                                                    \
      group_size,                                                            \
      static_cast<int*>(atomic_buffer.data_ptr()));

#define W8A8ActiveOffsetsLauncherCallER(policy)       \
  if (D_dtype == at::kBFloat16) {                     \
    using out_t = bfloat16_t;                         \
    W8A8MoEGEMMLauncherActiveOffsetsCallER(policy, out_t); \
  } else if (D_dtype == at::kHalf) {                  \
    using out_t = half_t;                             \
    W8A8MoEGEMMLauncherActiveOffsetsCallER(policy, out_t); \
  }

  const int policy_override =
      get_w8a8_grouped_gemm_policy_override(N, K);
  if (policy_override == 8) {
    using policy = w8a16_policy_m_8;
    W8A8ActiveOffsetsLauncherCallER(policy);
  } else if (policy_override == 16) {
    using policy = w8a16_policy_m_16;
    W8A8ActiveOffsetsLauncherCallER(policy);
  } else if (policy_override == 32) {
    using policy = w8a16_policy_m_32;
    W8A8ActiveOffsetsLauncherCallER(policy);
  } else if (policy_override == 128) {
    using policy = w8a8_policy;
    W8A8ActiveOffsetsLauncherCallER(policy);
  } else {
    if (A_avg_M <= 8) {
      using policy = w8a16_policy_m_16;
      W8A8ActiveOffsetsLauncherCallER(policy);
    } else if (A_avg_M <= 32) {
      using policy = w8a16_policy_m_32;
      W8A8ActiveOffsetsLauncherCallER(policy);
    } else {
      using policy = w8a8_policy;
      W8A8ActiveOffsetsLauncherCallER(policy);
    }
  }
#undef W8A8ActiveOffsetsLauncherCallER
#undef W8A8MoEGEMMLauncherActiveOffsetsCallER

  return ptr_D;
}

template <class policy, typename ElementD>
void MoEGEMMTopK8GatherLauncher(
    sycl::queue& stream,
    const int8_t* activations,
    const int8_t* weights,
    const float* scales,
    const float* activation_scales,
    const float* bias,
    ElementD* outputs,
    const int64_t* topk_ids,
    const float* topk_weights,
    const int* unpermuted_row_to_permuted_row,
    const int gemm_n,
    const int gemm_k) {
  auto op = XE_DPAS_TT<8, int32_t, int8_t>{};

  using WGTile = typename policy::WGTile;
  using SGLayout = typename policy::SGLayout;
  using MMA = typename TiledMMAHelper<
      MMA_Atom<decltype(op)>,
      Layout<WGTile>,
      SGLayout>::TiledMMA;
  auto mma = MMA{};

  auto MaxThreadsPerWorkgroup = size(mma);

  static constexpr int MaxThreadsPerSM = 512;

  TORCH_CHECK(
      MaxThreadsPerSM % MaxThreadsPerWorkgroup == 0,
      "MaxThreadsPerSM must be divisible by MaxThreadsPerWorkgroup")

  const int wg_tile_n = get<1>(mma.tile_mnk());
  const int n_tiles = (gemm_n + wg_tile_n - 1) / wg_tile_n;
  sycl::range<3> local(1, 1, MaxThreadsPerWorkgroup);
  sycl::range<3> global(1, n_tiles, 1);

  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

  syclex::properties kernel_props{
      syclex::sub_group_size<16>, intelex::grf_size<256>};

  using GmemTiledCopyA = typename policy::GmemTiledCopyA;
  using GmemTiledCopyB = typename policy::GmemTiledCopyB;
  using GmemTiledCopyD = typename policy::GmemTiledCopyD;

  stream.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<GemmCuteNameTopK8Gather<ElementD, policy>>(
        sycl::nd_range<3>{global * local, local}, kernel_props, [=](auto) {
          xe_gemm_w8a8_topk8_gather<
              GmemTiledCopyA,
              GmemTiledCopyB,
              GmemTiledCopyD>(
              activations,
              weights,
              scales,
              activation_scales,
              bias,
              outputs,
              topk_ids,
              topk_weights,
              unpermuted_row_to_permuted_row,
              gemm_n,
              gemm_k,
              mma);
        });
  });
}

template <class policy, typename ElementD>
void MoEGEMMTopK8Gemm1Launcher(
    sycl::queue& stream,
    const int8_t* activations,
    const int8_t* weights,
    const float* scales,
    const float* activation_scales,
    const float* bias,
    ElementD* outputs,
    const int64_t* topk_ids,
    const int* unpermuted_row_to_permuted_row,
    const int gemm_n,
    const int gemm_k) {
  auto op = XE_DPAS_TT<8, int32_t, int8_t>{};

  using WGTile = typename policy::WGTile;
  using SGLayout = typename policy::SGLayout;
  using MMA = typename TiledMMAHelper<
      MMA_Atom<decltype(op)>,
      Layout<WGTile>,
      SGLayout>::TiledMMA;
  auto mma = MMA{};

  auto MaxThreadsPerWorkgroup = size(mma);

  static constexpr int MaxThreadsPerSM = 512;

  TORCH_CHECK(
      MaxThreadsPerSM % MaxThreadsPerWorkgroup == 0,
      "MaxThreadsPerSM must be divisible by MaxThreadsPerWorkgroup")

  const int wg_tile_n = get<1>(mma.tile_mnk());
  const int n_tiles = (gemm_n + wg_tile_n - 1) / wg_tile_n;
  sycl::range<3> local(1, 1, MaxThreadsPerWorkgroup);
  sycl::range<3> global(8, n_tiles, 1);

  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

  syclex::properties kernel_props{
      syclex::sub_group_size<16>, intelex::grf_size<256>};

  using GmemTiledCopyA = typename policy::GmemTiledCopyA;
  using GmemTiledCopyB = typename policy::GmemTiledCopyB;
  using GmemTiledCopyD = typename policy::GmemTiledCopyD;

  stream.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<GemmCuteNameTopK8Gemm1<ElementD, policy>>(
        sycl::nd_range<3>{global * local, local}, kernel_props, [=](auto) {
          xe_gemm_w8a8_topk8_gemm1<
              GmemTiledCopyA,
              GmemTiledCopyB,
              GmemTiledCopyD>(
              activations,
              weights,
              scales,
              activation_scales,
              bias,
              outputs,
              topk_ids,
              unpermuted_row_to_permuted_row,
              gemm_n,
              gemm_k,
              mma);
        });
  });
}

at::Tensor cutlass_grouped_gemm_w8a8_int8_xe2_topk8_gather_impl(
    at::Tensor& ptr_A,
    at::Tensor& ptr_A_scales,
    at::Tensor& ptr_B,
    at::Tensor& ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    at::Tensor& ptr_D,
    at::Tensor& topk_ids,
    at::Tensor& topk_weights,
    at::Tensor& unpermuted_row_to_permuted_row,
    int64_t N,
    int64_t K,
    int64_t num_experts) {
  auto& dpcpp_queue =
      at::xpu::getCurrentXPUStream(ptr_A.device().index()).queue();
  auto A_dtype = ptr_A.dtype();
  auto B_dtype = ptr_B.dtype();
  auto D_dtype = ptr_D.dtype();

  TORCH_CHECK(N % 32 == 0, "N must be divisible by 32");
  TORCH_CHECK(A_dtype == at::kChar, "ptr_A must be int8");
  TORCH_CHECK(B_dtype == at::kChar, "ptr_B must be int8");
  TORCH_CHECK(
      D_dtype == at::kBFloat16 || D_dtype == at::kHalf,
      "ptr_D must be bfloat16 or float16");
  TORCH_CHECK(ptr_A_scales.dtype() == at::kFloat, "ptr_A_scales must be float");
  TORCH_CHECK(ptr_B_scales.dtype() == at::kFloat, "ptr_B_scales must be float");
  TORCH_CHECK(topk_ids.dtype() == at::kLong, "topk_ids must be int64");
  TORCH_CHECK(topk_weights.dtype() == at::kFloat, "topk_weights must be float");
  TORCH_CHECK(
      unpermuted_row_to_permuted_row.dtype() == at::kInt,
      "unpermuted_row_to_permuted_row must be int32");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dtype() == at::kFloat, "ptr_bias must be float");
  }

  TORCH_CHECK(ptr_A.dim() == 2, "ptr_A must be 2D [Total_M, K]");
  TORCH_CHECK(ptr_A.size(0) >= 8, "ptr_A must contain at least topk rows");
  TORCH_CHECK(ptr_A.size(1) == K, "ptr_A.size(1) must match K");
  TORCH_CHECK(ptr_B.dim() == 3, "ptr_B must be 3D [num_experts, K, N]");
  TORCH_CHECK(ptr_D.dim() == 2, "ptr_D must be 2D [1, N]");
  TORCH_CHECK(ptr_D.size(0) == 1, "ptr_D first dim must be one token");
  TORCH_CHECK(ptr_D.size(1) == N, "ptr_D.size(1) must match N");
  TORCH_CHECK(
      ptr_A_scales.dim() == 1 ||
          (ptr_A_scales.dim() == 2 && ptr_A_scales.size(1) == 1),
      "ptr_A_scales must be 1D [Total_M] or 2D [Total_M, 1]");
  TORCH_CHECK(
      ptr_A_scales.size(0) >= 8,
      "ptr_A_scales must contain at least topk rows");
  TORCH_CHECK(
      ptr_B_scales.dim() == 2,
      "ptr_B_scales must be 2D [num_experts, N]");
  TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be 2D [1, 8]");
  TORCH_CHECK(topk_ids.size(0) == 1, "topk_ids first dim must be one token");
  TORCH_CHECK(topk_ids.size(1) == 8, "topk_ids second dim must be topk=8");
  TORCH_CHECK(
      topk_weights.sizes() == topk_ids.sizes(),
      "topk_weights shape must match topk_ids");
  TORCH_CHECK(
      unpermuted_row_to_permuted_row.numel() >= 8,
      "unpermuted_row_to_permuted_row must cover topk=8");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dim() == 2, "ptr_bias must be 2D [num_experts, N]");
  }

  TORCH_CHECK(ptr_A.is_contiguous(), "ptr_A must be contiguous");
  TORCH_CHECK(ptr_A_scales.is_contiguous(), "ptr_A_scales must be contiguous");
  TORCH_CHECK(ptr_B.is_contiguous(), "ptr_B must be contiguous");
  TORCH_CHECK(ptr_B_scales.is_contiguous(), "ptr_B_scales must be contiguous");
  TORCH_CHECK(ptr_D.is_contiguous(), "ptr_D must be contiguous");
  TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids must be contiguous");
  TORCH_CHECK(topk_weights.is_contiguous(), "topk_weights must be contiguous");
  TORCH_CHECK(
      unpermuted_row_to_permuted_row.is_contiguous(),
      "unpermuted_row_to_permuted_row must be contiguous");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->is_contiguous(), "ptr_bias must be contiguous");
  }

  TORCH_CHECK(ptr_B.size(0) == num_experts, "ptr_B.size(0) mismatch");
  TORCH_CHECK(ptr_B.size(1) == K, "ptr_B.size(1) mismatch");
  TORCH_CHECK(ptr_B.size(2) == N, "ptr_B.size(2) mismatch");
  TORCH_CHECK(
      ptr_B_scales.size(0) == num_experts,
      "ptr_B_scales.size(0) must match num_experts");
  TORCH_CHECK(ptr_B_scales.size(1) == N, "ptr_B_scales.size(1) mismatch");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(
        ptr_bias->size(0) == num_experts,
        "ptr_bias.size(0) must match num_experts");
    TORCH_CHECK(ptr_bias->size(1) == N, "ptr_bias.size(1) mismatch");
  }

#define W8A8TopK8GatherLauncherCallER(Policy, ElementDType)                 \
  MoEGEMMTopK8GatherLauncher<Policy, ElementDType>(                         \
      dpcpp_queue,                                                          \
      reinterpret_cast<int8_t*>(ptr_A.data_ptr()),                          \
      reinterpret_cast<int8_t*>(ptr_B.data_ptr()),                          \
      reinterpret_cast<float*>(ptr_B_scales.data_ptr()),                    \
      reinterpret_cast<float*>(ptr_A_scales.data_ptr()),                    \
      ptr_bias.has_value() ? reinterpret_cast<float*>(ptr_bias->data_ptr()) \
                           : static_cast<float*>(nullptr),                  \
      reinterpret_cast<ElementDType*>(ptr_D.data_ptr()),                    \
      reinterpret_cast<int64_t*>(topk_ids.data_ptr()),                      \
      reinterpret_cast<float*>(topk_weights.data_ptr()),                    \
      reinterpret_cast<int*>(unpermuted_row_to_permuted_row.data_ptr()),    \
      N,                                                                    \
      K);

#define W8A8TopK8GatherDispatch(policy)            \
  if (D_dtype == at::kBFloat16) {                  \
    using out_t = bfloat16_t;                      \
    W8A8TopK8GatherLauncherCallER(policy, out_t);  \
  } else if (D_dtype == at::kHalf) {               \
    using out_t = half_t;                          \
    W8A8TopK8GatherLauncherCallER(policy, out_t);  \
  }

  const char* ntile_env =
      std::getenv("VLLM_XPU_MOE_W8A8_DPAS_GEMM2_GATHER_NTILE");
  if (ntile_env != nullptr && std::string(ntile_env) == "16") {
    using policy = w8a8_topk8_policy_n_16;
    W8A8TopK8GatherDispatch(policy);
  } else if (ntile_env != nullptr && std::string(ntile_env) == "32") {
    using policy = w8a8_topk8_policy_n_32;
    W8A8TopK8GatherDispatch(policy);
  } else {
    using policy = w8a16_policy_m_8;
    W8A8TopK8GatherDispatch(policy);
  }

#undef W8A8TopK8GatherDispatch
#undef W8A8TopK8GatherLauncherCallER

  return ptr_D;
}

at::Tensor cutlass_grouped_gemm_w8a8_int8_xe2_topk8_gemm1_impl(
    at::Tensor& ptr_A,
    at::Tensor& ptr_A_scales,
    at::Tensor& ptr_B,
    at::Tensor& ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    at::Tensor& ptr_D,
    at::Tensor& topk_ids,
    at::Tensor& unpermuted_row_to_permuted_row,
    int64_t N,
    int64_t K,
    int64_t num_experts) {
  auto& dpcpp_queue =
      at::xpu::getCurrentXPUStream(ptr_A.device().index()).queue();
  auto A_dtype = ptr_A.dtype();
  auto B_dtype = ptr_B.dtype();
  auto D_dtype = ptr_D.dtype();

  TORCH_CHECK(N % 32 == 0, "N must be divisible by 32");
  TORCH_CHECK(A_dtype == at::kChar, "ptr_A must be int8");
  TORCH_CHECK(B_dtype == at::kChar, "ptr_B must be int8");
  TORCH_CHECK(
      D_dtype == at::kBFloat16 || D_dtype == at::kHalf,
      "ptr_D must be bfloat16 or float16");
  TORCH_CHECK(ptr_A_scales.dtype() == at::kFloat, "ptr_A_scales must be float");
  TORCH_CHECK(ptr_B_scales.dtype() == at::kFloat, "ptr_B_scales must be float");
  TORCH_CHECK(topk_ids.dtype() == at::kLong, "topk_ids must be int64");
  TORCH_CHECK(
      unpermuted_row_to_permuted_row.dtype() == at::kInt,
      "unpermuted_row_to_permuted_row must be int32");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dtype() == at::kFloat, "ptr_bias must be float");
  }

  TORCH_CHECK(ptr_A.dim() == 2, "ptr_A must be 2D [Total_M, K]");
  TORCH_CHECK(ptr_A.size(0) >= 8, "ptr_A must contain at least topk rows");
  TORCH_CHECK(ptr_A.size(1) == K, "ptr_A.size(1) must match K");
  TORCH_CHECK(ptr_B.dim() == 3, "ptr_B must be 3D [num_experts, K, N]");
  TORCH_CHECK(ptr_D.dim() == 2, "ptr_D must be 2D [Total_M, N]");
  TORCH_CHECK(ptr_D.size(0) >= 8, "ptr_D must contain at least topk rows");
  TORCH_CHECK(ptr_D.size(1) == N, "ptr_D.size(1) must match N");
  TORCH_CHECK(
      ptr_A_scales.dim() == 1 ||
          (ptr_A_scales.dim() == 2 && ptr_A_scales.size(1) == 1),
      "ptr_A_scales must be 1D [Total_M] or 2D [Total_M, 1]");
  TORCH_CHECK(
      ptr_A_scales.size(0) >= 8,
      "ptr_A_scales must contain at least topk rows");
  TORCH_CHECK(
      ptr_B_scales.dim() == 2,
      "ptr_B_scales must be 2D [num_experts, N]");
  TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be 2D [1, 8]");
  TORCH_CHECK(topk_ids.size(0) == 1, "topk_ids first dim must be one token");
  TORCH_CHECK(topk_ids.size(1) == 8, "topk_ids second dim must be topk=8");
  TORCH_CHECK(
      unpermuted_row_to_permuted_row.numel() >= 8,
      "unpermuted_row_to_permuted_row must cover topk=8");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->dim() == 2, "ptr_bias must be 2D [num_experts, N]");
  }

  TORCH_CHECK(ptr_A.is_contiguous(), "ptr_A must be contiguous");
  TORCH_CHECK(ptr_A_scales.is_contiguous(), "ptr_A_scales must be contiguous");
  TORCH_CHECK(ptr_B.is_contiguous(), "ptr_B must be contiguous");
  TORCH_CHECK(ptr_B_scales.is_contiguous(), "ptr_B_scales must be contiguous");
  TORCH_CHECK(ptr_D.is_contiguous(), "ptr_D must be contiguous");
  TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids must be contiguous");
  TORCH_CHECK(
      unpermuted_row_to_permuted_row.is_contiguous(),
      "unpermuted_row_to_permuted_row must be contiguous");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(ptr_bias->is_contiguous(), "ptr_bias must be contiguous");
  }

  TORCH_CHECK(ptr_B.size(0) == num_experts, "ptr_B.size(0) mismatch");
  TORCH_CHECK(ptr_B.size(1) == K, "ptr_B.size(1) mismatch");
  TORCH_CHECK(ptr_B.size(2) == N, "ptr_B.size(2) mismatch");
  TORCH_CHECK(
      ptr_B_scales.size(0) == num_experts,
      "ptr_B_scales.size(0) must match num_experts");
  TORCH_CHECK(ptr_B_scales.size(1) == N, "ptr_B_scales.size(1) mismatch");
  if (ptr_bias.has_value()) {
    TORCH_CHECK(
        ptr_bias->size(0) == num_experts,
        "ptr_bias.size(0) must match num_experts");
    TORCH_CHECK(ptr_bias->size(1) == N, "ptr_bias.size(1) mismatch");
  }

#define W8A8TopK8Gemm1LauncherCallER(Policy, ElementDType)                  \
  MoEGEMMTopK8Gemm1Launcher<Policy, ElementDType>(                          \
      dpcpp_queue,                                                          \
      reinterpret_cast<int8_t*>(ptr_A.data_ptr()),                          \
      reinterpret_cast<int8_t*>(ptr_B.data_ptr()),                          \
      reinterpret_cast<float*>(ptr_B_scales.data_ptr()),                    \
      reinterpret_cast<float*>(ptr_A_scales.data_ptr()),                    \
      ptr_bias.has_value() ? reinterpret_cast<float*>(ptr_bias->data_ptr()) \
                           : static_cast<float*>(nullptr),                  \
      reinterpret_cast<ElementDType*>(ptr_D.data_ptr()),                    \
      reinterpret_cast<int64_t*>(topk_ids.data_ptr()),                      \
      reinterpret_cast<int*>(unpermuted_row_to_permuted_row.data_ptr()),    \
      N,                                                                    \
      K);

#define W8A8TopK8Gemm1Dispatch(policy)             \
  if (D_dtype == at::kBFloat16) {                  \
    using out_t = bfloat16_t;                      \
    W8A8TopK8Gemm1LauncherCallER(policy, out_t);   \
  } else if (D_dtype == at::kHalf) {               \
    using out_t = half_t;                          \
    W8A8TopK8Gemm1LauncherCallER(policy, out_t);   \
  }

  const char* mtile_env =
      std::getenv("VLLM_XPU_MOE_W8A8_ROUTE_GEMM1_MTILE");
  if (mtile_env != nullptr && std::string(mtile_env) == "8") {
    using policy = w8a16_policy_m_8;
    W8A8TopK8Gemm1Dispatch(policy);
  } else if (mtile_env != nullptr && std::string(mtile_env) == "32") {
    using policy = w8a16_policy_m_32;
    W8A8TopK8Gemm1Dispatch(policy);
  } else {
    using policy = w8a16_policy_m_16;
    W8A8TopK8Gemm1Dispatch(policy);
  }

#undef W8A8TopK8Gemm1Dispatch
#undef W8A8TopK8Gemm1LauncherCallER

  return ptr_D;
}
}  // namespace MoE
