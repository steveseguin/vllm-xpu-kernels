/***************************************************************************************************
 * Copyright 2025 Intel corporation. All rights reserved.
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
#pragma once

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/platform/platform.h"
#include "gemm_xe2.hpp"
#include <cute/util/compat.hpp>

#pragma clang diagnostic ignored "-Wpass-failed"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace MoE {
using namespace cute;

template <typename T, char LayoutKind>
CUTE_DEVICE auto make_moe_tensor(T* ptr, int r, int c) {
  auto shape = make_shape(r, c);
  if constexpr (LayoutKind == 'C')
    return make_tensor(
        make_gmem_ptr(ptr), make_layout(shape, make_stride(_1{}, r)));
  else
    return make_tensor(
        make_gmem_ptr(ptr), make_layout(shape, make_stride(c, _1{})));
}

template <
    class GmemTiledCopyA,
    class GmemTiledCopyB,
    class GmemTiledCopyD,
    class TiledMMA,
    typename ElementD>
CUTE_DEVICE void xe_gemm_w8a8_topk8_gather(
    const int8_t* Activations,
    const int8_t* Weights,
    const float* Scales,
    const float* ActivationScales,
    const float* Bias,
    ElementD* Outputs,
    const int64_t* TopkIds,
    const float* TopkWeights,
    const int* UnpermutedRowToPermutedRow,
    const int32_t gemm_n,
    const int32_t gemm_k,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int wg_n = item.get_group(1);
  const int local_id = item.get_local_linear_id();

  auto C_tensor = make_moe_tensor<ElementD, 'R'>(Outputs, 1, gemm_n);
  Tensor cC = make_identity_tensor(C_tensor.shape());
  auto wg_tile = mma.tile_mnk();
  auto wg_coord = make_coord(0, wg_n, 0);
  Tensor gC =
      local_tile(cC, wg_tile, wg_coord, Step<_1, _1, X>{});  // (1,BLK_N)

  auto copy_c = get_block_2d_copy_D<GmemTiledCopyD>(mma, C_tensor);
  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_c = copy_c.get_slice(local_id);
  auto tCrC_template = thr_mma.partition_sg_fragment_C(gC);
  auto tCrAccum = make_subgroup_tensor(
      make_tensor_like<float>(tCrC_template.tensor()),
      tCrC_template.tv_layout());
  auto tCrC_out = thr_copy_c.partition_sg_fragment_S(gC);
  auto tCgC = thr_copy_c.partition_D(gC);
  clear(tCrAccum);

  static constexpr auto ATOM_M =
      get<1>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr auto ATOM_N =
      get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape());

  auto sg_local_m_coord = cutlass::get_sub_group_id() / ATOM_N;
  auto sg_local_n_coord = cutlass::get_sub_group_id() % ATOM_N;

  static constexpr auto tile_m = get<0>(wg_tile);
  static constexpr auto tile_n = get<1>(wg_tile);
  static constexpr auto SG_M = tile_m / ATOM_M;
  static constexpr auto SG_N = tile_n / ATOM_N;
  const int sg_local_id = cutlass::get_sub_group_local_id();
  static constexpr int sg_local_range = 16;

  const int m_sg_start = sg_local_m_coord * SG_M;
  const int n_tile_start = wg_n * tile_n;
  const int n_sg_start = sg_local_n_coord * SG_N;

  CUTE_UNROLL
  for (int topk_idx = 0; topk_idx < 8; ++topk_idx) {
    const int permuted_row = UnpermutedRowToPermutedRow[topk_idx];
    const int64_t expert = TopkIds[topk_idx];
    const float route_weight = TopkWeights[topk_idx];

    auto A_tensor = make_moe_tensor<int8_t, 'R'>(
        const_cast<int8_t*>(Activations) + permuted_row * gemm_k,
        1,
        gemm_k);
    auto B_tensor = make_moe_tensor<int8_t, 'C'>(
        const_cast<int8_t*>(Weights) +
            expert * static_cast<int64_t>(gemm_n) *
                static_cast<int64_t>(gemm_k),
        gemm_n,
        gemm_k);

    Tensor cA = make_identity_tensor(A_tensor.shape());
    Tensor cB = make_identity_tensor(B_tensor.shape());
    Tensor gA = local_tile(
        cA, select<0, 2>(wg_tile), make_coord(0, _));  // (BLK_M,BLK_K,k)
    Tensor gB = local_tile(
        cB, select<1, 2>(wg_tile), make_coord(wg_n, _));  // (BLK_N,BLK_K,k)

    auto copy_a = get_block_2d_copy_A<GmemTiledCopyA>(mma, A_tensor);
    auto copy_b = get_block_2d_copy_B<GmemTiledCopyB>(mma, B_tensor);
    auto thr_copy_a = copy_a.get_slice(local_id);
    auto thr_copy_b = copy_b.get_slice(local_id);

    auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
    auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
    auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
    auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
    Tensor tAgA = thr_copy_a.partition_S(gA);
    Tensor tBgB = thr_copy_b.partition_S(gB);
    auto tCrC = thr_mma.partition_sg_fragment_C(gC);

    auto prefetch_a = make_block_2d_prefetch(copy_a);
    auto prefetch_b = make_block_2d_prefetch(copy_b);
    auto thr_prefetch_A = prefetch_a.get_slice(local_id);
    auto thr_prefetch_B = prefetch_b.get_slice(local_id);
    auto pAgA = thr_prefetch_A.partition_S(gA);
    auto pBgB = thr_prefetch_B.partition_S(gB);

    constexpr int prefetch_dist = 3;
    constexpr int barrier_scope = 2;
    const int k_tile_count = ceil_div(shape<1>(A_tensor), get<2>(wg_tile));
    int k_tile_prefetch = 0;
    clear(tCrC);

    CUTE_UNROLL
    for (; k_tile_prefetch < prefetch_dist; k_tile_prefetch++) {
      prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
    }

    for (int k_tile = 0; k_tile < k_tile_count;
         k_tile++, k_tile_prefetch++) {
      barrier_arrive(barrier_scope);

      copy(copy_a, tAgA(_, _, _, k_tile), tArA);
      copy(copy_b, tBgB(_, _, _, k_tile), tBrB);

      if (k_tile_prefetch < k_tile_count) {
        prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
        prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
      }

      reorder(tArA, tCrA);
      reorder(tBrB, tCrB);

      cute::gemm(mma, tCrA, tCrB, tCrC);

      barrier_wait(barrier_scope);
    }

    CUTLASS_PRAGMA_UNROLL
    for (int sn = 0; sn < SG_N / sg_local_range; ++sn) {
      const int sg_local_n = sn * sg_local_range + sg_local_id;
      const int col = n_tile_start + n_sg_start + sg_local_n;
      const float b_scale =
          (Scales != nullptr && col < gemm_n)
              ? Scales[expert * static_cast<int64_t>(gemm_n) + col]
              : 1.0f;
      const float b_float =
          (Bias != nullptr && col < gemm_n)
              ? Bias[expert * static_cast<int64_t>(gemm_n) + col]
              : 0.0f;
      CUTLASS_PRAGMA_UNROLL
      for (int sm = 0; sm < SG_M; ++sm) {
        const int idx = sn * SG_M + sm;
        const int row = m_sg_start + sm;
        if (row == 0 && col < gemm_n) {
          const float a_scale =
              ActivationScales != nullptr ? ActivationScales[permuted_row]
                                          : 1.0f;
          const float value =
              static_cast<float>(tCrC(idx)) * a_scale * b_scale + b_float;
          const ElementD rounded = static_cast<ElementD>(value);
          tCrAccum(idx) += static_cast<float>(rounded) * route_weight;
        }
      }
    }
  }

  reorder(tCrAccum, tCrC_out);
  copy(copy_c, tCrC_out, tCgC);
}

template <
    class GmemTiledCopyA,
    class GmemTiledCopyB,
    class GmemTiledCopyD,
    class TiledMMA,
    typename ElementD>
CUTE_DEVICE void xe_gemm_w8a8_topk8_gemm1(
    const int8_t* Activations,
    const int8_t* Weights,
    const float* Scales,
    const float* ActivationScales,
    const float* Bias,
    ElementD* Outputs,
    const int64_t* TopkIds,
    const int* UnpermutedRowToPermutedRow,
    const int32_t gemm_n,
    const int32_t gemm_k,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int topk_idx = item.get_group(0);
  const int wg_n = item.get_group(1);
  const int local_id = item.get_local_linear_id();
  const int permuted_row = UnpermutedRowToPermutedRow[topk_idx];
  const int64_t expert = TopkIds[topk_idx];

  auto A_tensor = make_moe_tensor<int8_t, 'R'>(
      const_cast<int8_t*>(Activations) + permuted_row * gemm_k, 1, gemm_k);
  auto B_tensor = make_moe_tensor<int8_t, 'C'>(
      const_cast<int8_t*>(Weights) +
          expert * static_cast<int64_t>(gemm_n) *
              static_cast<int64_t>(gemm_k),
      gemm_n,
      gemm_k);
  auto D_tensor = make_moe_tensor<ElementD, 'R'>(
      Outputs + permuted_row * gemm_n, 1, gemm_n);

  Tensor cA = make_identity_tensor(A_tensor.shape());
  Tensor cB = make_identity_tensor(B_tensor.shape());
  Tensor cD = make_identity_tensor(D_tensor.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gA =
      local_tile(cA, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor gB =
      local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  Tensor gD =
      local_tile(cD, wg_tile, make_coord(0, wg_n, 0), Step<_1, _1, X>{});

  auto copy_a = get_block_2d_copy_A<GmemTiledCopyA>(mma, A_tensor);
  auto copy_b = get_block_2d_copy_B<GmemTiledCopyB>(mma, B_tensor);
  auto copy_d = get_block_2d_copy_D<GmemTiledCopyD>(mma, D_tensor);
  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);
  auto thr_copy_d = copy_d.get_slice(local_id);

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB = thr_copy_b.partition_S(gB);
  auto tCrC = thr_mma.partition_sg_fragment_C(gD);
  auto tCrD_template = thr_mma.partition_sg_fragment_C(gD);
  auto tCrD_float = make_subgroup_tensor(
      make_tensor_like<float>(tCrD_template.tensor()),
      tCrD_template.tv_layout());
  auto tDrD = thr_copy_d.partition_sg_fragment_S(gD);
  auto tDgD = thr_copy_d.partition_D(gD);

  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto prefetch_b = make_block_2d_prefetch(copy_b);
  auto thr_prefetch_A = prefetch_a.get_slice(local_id);
  auto thr_prefetch_B = prefetch_b.get_slice(local_id);
  auto pAgA = thr_prefetch_A.partition_S(gA);
  auto pBgB = thr_prefetch_B.partition_S(gB);

  constexpr int prefetch_dist = 3;
  constexpr int barrier_scope = 2;
  const int k_tile_count = ceil_div(shape<1>(A_tensor), get<2>(wg_tile));
  int k_tile_prefetch = 0;
  clear(tCrC);
  clear(tCrD_float);

  CUTE_UNROLL
  for (; k_tile_prefetch < prefetch_dist; k_tile_prefetch++) {
    prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
  }

  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
    barrier_arrive(barrier_scope);

    copy(copy_a, tAgA(_, _, _, k_tile), tArA);
    copy(copy_b, tBgB(_, _, _, k_tile), tBrB);

    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
    }

    reorder(tArA, tCrA);
    reorder(tBrB, tCrB);

    cute::gemm(mma, tCrA, tCrB, tCrC);

    barrier_wait(barrier_scope);
  }

  static constexpr auto ATOM_M =
      get<1>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr auto ATOM_N =
      get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  auto sg_local_m_coord = cutlass::get_sub_group_id() / ATOM_N;
  auto sg_local_n_coord = cutlass::get_sub_group_id() % ATOM_N;
  static constexpr auto tile_m = get<0>(wg_tile);
  static constexpr auto tile_n = get<1>(wg_tile);
  static constexpr auto SG_M = tile_m / ATOM_M;
  static constexpr auto SG_N = tile_n / ATOM_N;
  const int sg_local_id = cutlass::get_sub_group_local_id();
  static constexpr int sg_local_range = 16;
  const int m_sg_start = sg_local_m_coord * SG_M;
  const int n_tile_start = wg_n * tile_n;
  const int n_sg_start = sg_local_n_coord * SG_N;
  const float a_scale =
      ActivationScales != nullptr ? ActivationScales[permuted_row] : 1.0f;

  CUTLASS_PRAGMA_UNROLL
  for (int sn = 0; sn < SG_N / sg_local_range; ++sn) {
    const int sg_local_n = sn * sg_local_range + sg_local_id;
    const int col = n_tile_start + n_sg_start + sg_local_n;
    const float b_scale =
        (Scales != nullptr && col < gemm_n)
            ? Scales[expert * static_cast<int64_t>(gemm_n) + col]
            : 1.0f;
    const float b_float =
        (Bias != nullptr && col < gemm_n)
            ? Bias[expert * static_cast<int64_t>(gemm_n) + col]
            : 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int sm = 0; sm < SG_M; ++sm) {
      const int idx = sn * SG_M + sm;
      const int row = m_sg_start + sm;
      if (row == 0 && col < gemm_n) {
        tCrD_float(idx) =
            static_cast<float>(tCrC(idx)) * a_scale * b_scale + b_float;
      }
    }
  }

  reorder(tCrD_float, tDrD);
  copy(copy_d, tDrD, tDgD);
}

template <
    bool UseOffsets,
    bool UseActiveExpertList,
    class GmemTiledCopyA,
    class GmemTiledCopyB,
    class GmemTiledCopyD,
    char LayoutKindA,
    char LayoutKindB,
    char LayoutKindD,
    class TiledMMA,
    typename ElementA,
    typename ElementB,
    typename ElementS,
    typename ElementBI,
    typename ElementD>
CUTE_DEVICE void MoEGEMM(
    const ElementA* Activations,
    const ElementB* Weights,
    const ElementS* Scales,
    const float* ActivationScales,
    const ElementBI* Bias,
    ElementD* Outputs,
    TiledMMA const& mma,
    const int* rows_per_expert,
    const int64_t* expert_first_token_offset,
    const int32_t* active_expert_ids,
    const int32_t num_experts,
    const int32_t num_active_experts,
    const int32_t group_size,
    const int32_t gemm_n,
    const int32_t gemm_k,
    int32_t* atomic_buffer,
    const sycl::local_accessor<int32_t, 1>& slm_mem_const) {
  constexpr char actual_layout_of_B = LayoutKindB ^ ('R' ^ 'C');
  static constexpr bool is_B_int4 = (std::is_same_v<ElementB, uint8_t>) &&
                                    (!std::is_same_v<ElementS, uint8_t>);
  static constexpr bool is_B_mxfp4 = (std::is_same_v<ElementB, uint8_t>) &&
                                     (std::is_same_v<ElementS, uint8_t>);
  static constexpr bool is_B_4bits = std::is_same_v<ElementB, uint8_t>;
  static constexpr bool is_w8a8_int8 =
      std::is_same_v<ElementA, int8_t> && std::is_same_v<ElementB, int8_t>;

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto wg_tile = mma.tile_mnk();
  auto wg_tile_m = get<0>(wg_tile);
  auto wg_tile_n = get<1>(wg_tile);

  int group_id = item.get_group_linear_id();
  int gemm_n_pad = (gemm_n + wg_tile_n - 1) / wg_tile_n * wg_tile_n;
  int group_m_id = (group_id * wg_tile_n) / gemm_n_pad;
  int group_range = item.get_group_range(1);
  int local_id = item.get_local_linear_id();

  if (group_id == 0 && local_id == 0) {
    auto atm = sycl::atomic_ref<
        int,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>(atomic_buffer[0]);
    atm.store(0);
  }

  int pre_rows = 0;
  int pre_tiles = 0;

  int32_t* slm_mem = static_cast<int32_t*>(
      slm_mem_const.template get_multi_ptr<sycl::access::decorated::no>()
          .get());

  const int expert_loop_count =
      UseActiveExpertList ? num_active_experts : num_experts;
  for (int loop_i = 0; loop_i < expert_loop_count; ++loop_i) {
    int i = loop_i;
    if constexpr (UseActiveExpertList) {
      i = active_expert_ids[loop_i];
    }
    int gemm_m;
    int cumsum_rows_for_experts;
    if constexpr (UseOffsets) {
      int64_t start = expert_first_token_offset[i];
      int64_t end = expert_first_token_offset[i + 1];
      pre_rows = static_cast<int>(start);
      gemm_m = static_cast<int>(end - start);
      cumsum_rows_for_experts = static_cast<int>(end);
    } else {
      gemm_m = rows_per_expert[i];
      cumsum_rows_for_experts = pre_rows + gemm_m;
    }
    int cumsum_tiles_for_experts =
        (gemm_m + wg_tile_m - 1) / wg_tile_m + pre_tiles;

    if (group_m_id >= cumsum_tiles_for_experts) {
      pre_rows = cumsum_rows_for_experts;
      pre_tiles = cumsum_tiles_for_experts;
      continue;
    }

    int expert_id = i;
    int64_t B_offset = static_cast<int64_t>(expert_id) *
                       static_cast<int64_t>(gemm_n) *
                       static_cast<int64_t>(gemm_k);
    if constexpr (is_B_4bits) {
      B_offset /= 2;
    }
    ElementA* ptr_A_curr_batch =
        const_cast<ElementA*>(Activations) + pre_rows * gemm_k;
    const float* ptr_ActivationScales_curr_batch =
        ActivationScales == nullptr ? nullptr : ActivationScales + pre_rows;
    ElementB* ptr_B_curr_batch = const_cast<ElementB*>(Weights) + B_offset;
    ElementD* ptr_D_curr_batch = Outputs + pre_rows * gemm_n;
    ElementS* ptr_Scales_curr_batch = nullptr;
    if (Scales != nullptr) {
      ptr_Scales_curr_batch = const_cast<ElementS*>(Scales) + expert_id;
      if constexpr (is_B_4bits) {
        ptr_Scales_curr_batch =
            const_cast<ElementS*>(Scales) + B_offset * 2 / group_size;
      } else if constexpr (is_w8a8_int8) {
        ptr_Scales_curr_batch =
            const_cast<ElementS*>(Scales) + expert_id * gemm_n;
      }
    }
    ElementBI* ptr_Bias_curr_batch = nullptr;
    if (Bias != static_cast<ElementBI*>(nullptr)) {
      ptr_Bias_curr_batch = const_cast<ElementBI*>(Bias) + expert_id * gemm_n;
    }

    auto A_tensor = make_moe_tensor<ElementA, LayoutKindA>(
        ptr_A_curr_batch, gemm_m, gemm_k);
    auto B_tensor = [&]() {
      if constexpr (is_B_int4) {
        return make_moe_tensor<int4_t, actual_layout_of_B>(
            reinterpret_cast<int4_t*>(ptr_B_curr_batch), gemm_n, gemm_k);
      } else if constexpr (is_B_mxfp4) {
        return make_moe_tensor<float_e2m1_t, actual_layout_of_B>(
            reinterpret_cast<float_e2m1_t*>(ptr_B_curr_batch), gemm_n, gemm_k);
      } else {
        return make_moe_tensor<ElementB, actual_layout_of_B>(
            ptr_B_curr_batch, gemm_n, gemm_k);
      }
    }();
    auto D_tensor = make_moe_tensor<ElementD, LayoutKindD>(
        ptr_D_curr_batch, gemm_m, gemm_n);

    while (group_m_id < cumsum_tiles_for_experts) {
      int n_coord = (group_id * wg_tile_n) % gemm_n_pad / wg_tile_n;
      int m_coord = (group_m_id - pre_tiles);
      auto tile_coord = make_coord(m_coord, n_coord, _, 0);

      if constexpr (is_B_4bits) {
#define XE_GEMM_4BITS_CALLER(GroupSize)                                     \
  xe_gemm_4bits<GmemTiledCopyA, GmemTiledCopyB, GmemTiledCopyD, GroupSize>( \
      A_tensor,                                                             \
      B_tensor,                                                             \
      ptr_Scales_curr_batch,                                                \
      ptr_Bias_curr_batch,                                                  \
      D_tensor,                                                             \
      tile_coord,                                                           \
      mma);
        if (group_size == 32) {
          XE_GEMM_4BITS_CALLER(32)
        } else if (group_size == 64) {
          XE_GEMM_4BITS_CALLER(64)
        } else if (group_size == 128) {
          XE_GEMM_4BITS_CALLER(128)
        } else if (group_size == 256) {
          XE_GEMM_4BITS_CALLER(256)
        }
#undef XE_GEMM_4BITS_CALLER
      } else {
        xe_gemm<GmemTiledCopyA, GmemTiledCopyB, GmemTiledCopyD>(
            A_tensor,
            B_tensor,
            ptr_Scales_curr_batch,
            ptr_ActivationScales_curr_batch,
            ptr_Bias_curr_batch,
            D_tensor,
            tile_coord,
            mma);
      }

      if (local_id == 0) {
        slm_mem[0] = cutlass::atomicAdd(atomic_buffer, 1);
      }
      item.barrier(sycl::access::fence_space::local_space);
      group_id = group_range + slm_mem[0];
      group_m_id = (group_id * wg_tile_n) / gemm_n_pad;
    }
    pre_rows = cumsum_rows_for_experts;
    pre_tiles = cumsum_tiles_for_experts;
  }
}

}  // namespace MoE
