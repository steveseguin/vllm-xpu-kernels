#include <torch/all.h>

torch::Tensor cutlass_grouped_gemm_interface(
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
    bool is_B_mxfp4);

torch::Tensor cutlass_grouped_gemm_w8a8_int8_interface(
    torch::Tensor ptr_A,
    torch::Tensor ptr_A_scales,
    torch::Tensor ptr_B,
    torch::Tensor ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts);

torch::Tensor cutlass_grouped_gemm_w8a8_int8_offsets_interface(
    torch::Tensor ptr_A,
    torch::Tensor ptr_A_scales,
    torch::Tensor ptr_B,
    torch::Tensor ptr_B_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor expert_first_token_offset,
    int64_t N,
    int64_t K,
    int64_t num_experts);

torch::Tensor cutlass_grouped_gemm_w8a8_int8_offsets_atomic_interface(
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
    int* atomic_buffer);

torch::Tensor cutlass_grouped_gemm_w8a8_int8_active_offsets_interface(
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
    int64_t num_active_experts);

torch::Tensor cutlass_grouped_gemm_w8a8_int8_topk8_gather_interface(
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
    int64_t num_experts);

torch::Tensor cutlass_grouped_gemm_w8a8_int8_topk8_gemm1_interface(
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
    int64_t num_experts);
