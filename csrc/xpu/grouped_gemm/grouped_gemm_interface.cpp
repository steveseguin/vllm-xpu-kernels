#include "csrc/utils.h"
#include "grouped_gemm_interface.h"
#include <stdio.h>

#ifdef VLLM_XPU_ENABLE_XE2
  #include "xe_2/grouped_gemm_xe2.h"
#endif
#ifdef VLLM_XPU_ENABLE_XE_DEFAULT
  #include "xe_default/grouped_gemm_xe_default.h"
#endif

torch::Tensor cutlass_grouped_gemm_interface(
    torch::Tensor ptr_A,
    const c10::optional<at::Tensor>& ptr_A_scale,
    torch::Tensor ptr_B,
    const c10::optional<at::Tensor>& ptr_B_scale,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts) {
  if (vllm::xpu::force_xe_default_kernel()) {
#ifdef VLLM_XPU_ENABLE_XE_DEFAULT
    int64_t groups = num_experts;
    return cutlass_grouped_gemm_xe_default(
        ptr_A, ptr_B, ptr_bias, ptr_D, rows_per_expert, N, K, groups);
#else
    TORCH_CHECK(
        false,
        "XE default cutlass kernel is not enabled in this build, force use XE "
        "default kernel failed.");
#endif
  } else if (vllm::xpu::is_xe2_arch() || vllm::xpu::is_xe3_arch()) {
#ifdef VLLM_XPU_ENABLE_XE2
    // Xe2 grouped GEMM currently consumes high-precision A (W16A16 / W8A16).
    // When callers pass FP8 activations + ptr_A_scale, Python
    // (fused_moe_interface._apply_kernel) dequants A before this entry.
    // Device W8A8 with ptr_A_scale is not yet implemented here.
    (void)ptr_A_scale;
    return cutlass_grouped_gemm_xe2(
        ptr_A,
        ptr_B,
        ptr_B_scale,
        ptr_bias,
        ptr_D,
        rows_per_expert,
        N,
        K,
        num_experts);
#else
    TORCH_CHECK(false, "XE2 cutlass kernel is not enabled in this build.");
#endif
  } else {
#ifdef VLLM_XPU_ENABLE_XE_DEFAULT
    int64_t groups = num_experts;
    return cutlass_grouped_gemm_xe_default(
        ptr_A, ptr_B, ptr_bias, ptr_D, rows_per_expert, N, K, groups);
#else
    TORCH_CHECK(
        false, "XE default cutlass kernel is not enabled in this build.");
#endif
  }
}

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
    int64_t num_experts) {
  if (vllm::xpu::force_xe_default_kernel()) {
    TORCH_CHECK(
        false,
        "W8A8 INT8 grouped GEMM requires the XE2 cutlass kernel; XE default "
        "does not implement this path.");
  } else if (vllm::xpu::is_xe2_arch()) {
#ifdef VLLM_XPU_ENABLE_XE2
    return cutlass_grouped_gemm_w8a8_int8_xe2(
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
#else
    TORCH_CHECK(false, "XE2 cutlass kernel is not enabled in this build.");
#endif
  } else {
    TORCH_CHECK(
        false,
        "W8A8 INT8 grouped GEMM requires an XE2 XPU architecture.");
  }
}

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
    int64_t num_experts) {
  if (vllm::xpu::force_xe_default_kernel()) {
    TORCH_CHECK(
        false,
        "W8A8 INT8 grouped GEMM offsets requires the XE2 cutlass kernel; XE "
        "default does not implement this path.");
  } else if (vllm::xpu::is_xe2_arch()) {
#ifdef VLLM_XPU_ENABLE_XE2
    return cutlass_grouped_gemm_w8a8_int8_xe2_offsets(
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
#else
    TORCH_CHECK(false, "XE2 cutlass kernel is not enabled in this build.");
#endif
  } else {
    TORCH_CHECK(
        false,
        "W8A8 INT8 grouped GEMM offsets requires an XE2 XPU architecture.");
  }
}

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
    int* atomic_buffer) {
  if (vllm::xpu::force_xe_default_kernel()) {
    TORCH_CHECK(
        false,
        "W8A8 INT8 grouped GEMM offsets requires the XE2 cutlass kernel; XE "
        "default does not implement this path.");
  } else if (vllm::xpu::is_xe2_arch()) {
#ifdef VLLM_XPU_ENABLE_XE2
    return cutlass_grouped_gemm_w8a8_int8_xe2_offsets_atomic(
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
#else
    TORCH_CHECK(false, "XE2 cutlass kernel is not enabled in this build.");
#endif
  } else {
    TORCH_CHECK(
        false,
        "W8A8 INT8 grouped GEMM offsets requires an XE2 XPU architecture.");
  }
}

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
    int64_t num_active_experts) {
  if (vllm::xpu::force_xe_default_kernel()) {
    TORCH_CHECK(
        false,
        "W8A8 INT8 grouped GEMM active offsets requires the XE2 cutlass "
        "kernel; XE default does not implement this path.");
  } else if (vllm::xpu::is_xe2_arch()) {
#ifdef VLLM_XPU_ENABLE_XE2
    return cutlass_grouped_gemm_w8a8_int8_xe2_active_offsets(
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
#else
    TORCH_CHECK(false, "XE2 cutlass kernel is not enabled in this build.");
#endif
  } else {
    TORCH_CHECK(
        false,
        "W8A8 INT8 grouped GEMM active offsets requires an XE2 XPU "
        "architecture.");
  }
}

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
    int64_t num_experts) {
  if (vllm::xpu::force_xe_default_kernel()) {
    TORCH_CHECK(
        false,
        "W8A8 INT8 topk8 gather GEMM requires the XE2 cutlass kernel; XE "
        "default does not implement this path.");
  } else if (vllm::xpu::is_xe2_arch()) {
#ifdef VLLM_XPU_ENABLE_XE2
    return cutlass_grouped_gemm_w8a8_int8_xe2_topk8_gather(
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
#else
    TORCH_CHECK(false, "XE2 cutlass kernel is not enabled in this build.");
#endif
  } else {
    TORCH_CHECK(
        false,
        "W8A8 INT8 topk8 gather GEMM requires an XE2 XPU architecture.");
  }
}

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
    int64_t num_experts) {
  if (vllm::xpu::force_xe_default_kernel()) {
    TORCH_CHECK(
        false,
        "W8A8 INT8 topk8 GEMM1 requires the XE2 cutlass kernel; XE default "
        "does not implement this path.");
  } else if (vllm::xpu::is_xe2_arch()) {
#ifdef VLLM_XPU_ENABLE_XE2
    return cutlass_grouped_gemm_w8a8_int8_xe2_topk8_gemm1(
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
#else
    TORCH_CHECK(false, "XE2 cutlass kernel is not enabled in this build.");
#endif
  } else {
    TORCH_CHECK(
        false,
        "W8A8 INT8 topk8 GEMM1 requires an XE2 XPU architecture.");
  }
}
