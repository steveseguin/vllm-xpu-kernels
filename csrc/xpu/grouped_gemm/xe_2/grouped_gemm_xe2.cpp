#include <torch/all.h>
#include "grouped_gemm_xe2.h"
#include "grouped_gemm_xe2_interface.hpp"

torch::Tensor cutlass_grouped_gemm_xe2(
    torch::Tensor ptr_A,
    torch::Tensor ptr_B,
    const c10::optional<at::Tensor>& ptr_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    bool is_B_int4,
    bool is_B_mxfp4) {
  return MoE::cutlass_grouped_gemm_xe2_impl(
      ptr_A,
      ptr_B,
      ptr_scales,
      ptr_bias,
      ptr_D,
      rows_per_expert,
      N,
      K,
      num_experts,
      is_B_int4,
      is_B_mxfp4);
}

torch::Tensor cutlass_grouped_gemm_w8a8_int8_xe2(
    torch::Tensor ptr_A,
    torch::Tensor ptr_A_scales,
    torch::Tensor ptr_B,
    torch::Tensor ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts) {
  return MoE::cutlass_grouped_gemm_w8a8_int8_xe2_impl(
      ptr_A,
      ptr_A_scales,
      ptr_B,
      ptr_B_scales,
      ptr_bias,
      ptr_D,
      rows_per_expert,
      N,
      K,
      num_experts);
}

torch::Tensor cutlass_grouped_gemm_w8a8_int8_xe2_offsets(
    torch::Tensor ptr_A,
    torch::Tensor ptr_A_scales,
    torch::Tensor ptr_B,
    torch::Tensor ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor expert_first_token_offset,
    int64_t N,
    int64_t K,
    int64_t num_experts) {
  return MoE::cutlass_grouped_gemm_w8a8_int8_xe2_offsets_impl(
      ptr_A,
      ptr_A_scales,
      ptr_B,
      ptr_B_scales,
      ptr_bias,
      ptr_D,
      expert_first_token_offset,
      N,
      K,
      num_experts);
}

torch::Tensor cutlass_grouped_gemm_w8a8_int8_xe2_offsets_atomic(
    torch::Tensor ptr_A,
    torch::Tensor ptr_A_scales,
    torch::Tensor ptr_B,
    torch::Tensor ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor expert_first_token_offset,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    int* atomic_buffer) {
  return MoE::cutlass_grouped_gemm_w8a8_int8_xe2_offsets_impl(
      ptr_A,
      ptr_A_scales,
      ptr_B,
      ptr_B_scales,
      ptr_bias,
      ptr_D,
      expert_first_token_offset,
      N,
      K,
      num_experts,
      atomic_buffer);
}

torch::Tensor cutlass_grouped_gemm_w8a8_int8_xe2_active_offsets(
    torch::Tensor ptr_A,
    torch::Tensor ptr_A_scales,
    torch::Tensor ptr_B,
    torch::Tensor ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor expert_first_token_offset,
    torch::Tensor active_expert_ids,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    int64_t num_active_experts) {
  return MoE::cutlass_grouped_gemm_w8a8_int8_xe2_active_offsets_impl(
      ptr_A,
      ptr_A_scales,
      ptr_B,
      ptr_B_scales,
      ptr_bias,
      ptr_D,
      expert_first_token_offset,
      active_expert_ids,
      N,
      K,
      num_experts,
      num_active_experts);
}

torch::Tensor cutlass_grouped_gemm_w8a8_int8_xe2_topk8_gather(
    torch::Tensor ptr_A,
    torch::Tensor ptr_A_scales,
    torch::Tensor ptr_B,
    torch::Tensor ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor unpermuted_row_to_permuted_row,
    int64_t N,
    int64_t K,
    int64_t num_experts) {
  return MoE::cutlass_grouped_gemm_w8a8_int8_xe2_topk8_gather_impl(
      ptr_A,
      ptr_A_scales,
      ptr_B,
      ptr_B_scales,
      ptr_bias,
      ptr_D,
      topk_ids,
      topk_weights,
      unpermuted_row_to_permuted_row,
      N,
      K,
      num_experts);
}

torch::Tensor cutlass_grouped_gemm_w8a8_int8_xe2_topk8_gemm1(
    torch::Tensor ptr_A,
    torch::Tensor ptr_A_scales,
    torch::Tensor ptr_B,
    torch::Tensor ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor topk_ids,
    torch::Tensor unpermuted_row_to_permuted_row,
    int64_t N,
    int64_t K,
    int64_t num_experts) {
  return MoE::cutlass_grouped_gemm_w8a8_int8_xe2_topk8_gemm1_impl(
      ptr_A,
      ptr_A_scales,
      ptr_B,
      ptr_B_scales,
      ptr_bias,
      ptr_D,
      topk_ids,
      unpermuted_row_to_permuted_row,
      N,
      K,
      num_experts);
}
