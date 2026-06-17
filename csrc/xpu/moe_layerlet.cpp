#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "grouped_gemm/grouped_gemm_interface.h"
#include "ops.h"
#include "utils.h"

namespace {

class Qwen36RowsPerExpertOffsetsInt64Kernel;

void require_xpu_contiguous(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.defined(), name, " must be defined");
  TORCH_CHECK(tensor.is_xpu(), name, " must be an XPU tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void require_dtype(
    const torch::Tensor& tensor,
    const char* name,
    c10::ScalarType dtype) {
  TORCH_CHECK(
      tensor.scalar_type() == dtype,
      name,
      " dtype mismatch: expected ",
      dtype,
      " got ",
      tensor.scalar_type());
}

void require_same_device(
    const torch::Tensor& reference,
    const torch::Tensor& tensor,
    const char* name) {
  TORCH_CHECK(
      tensor.device() == reference.device(),
      name,
      " must be on the same device as gemm1_a");
}

void require_optional_same_device(
    const torch::Tensor& reference,
    const c10::optional<at::Tensor>& tensor,
    const char* name) {
  if (!tensor.has_value()) {
    return;
  }
  require_xpu_contiguous(tensor.value(), name);
  require_same_device(reference, tensor.value(), name);
}

}  // namespace

torch::Tensor qwen36_rows_per_expert_offsets_int64_out(
    torch::Tensor rows_per_expert,
    torch::Tensor offsets) {
  require_xpu_contiguous(rows_per_expert, "rows_per_expert");
  require_xpu_contiguous(offsets, "offsets");
  require_same_device(rows_per_expert, offsets, "offsets");
  require_dtype(rows_per_expert, "rows_per_expert", at::ScalarType::Int);
  require_dtype(offsets, "offsets", at::ScalarType::Long);
  TORCH_CHECK(rows_per_expert.dim() == 1, "rows_per_expert must be 1D");
  TORCH_CHECK(offsets.dim() == 1, "offsets must be 1D");
  TORCH_CHECK(
      offsets.numel() == rows_per_expert.numel() + 1,
      "offsets must have num_experts + 1 elements");

  const int* rows_ptr = rows_per_expert.data_ptr<int>();
  int64_t* offsets_ptr = offsets.data_ptr<int64_t>();
  const int64_t num_experts = rows_per_expert.numel();
  auto& queue = vllm::xpu::vllmGetQueue();

  queue.submit([&](sycl::handler& cgh) {
    cgh.single_task<Qwen36RowsPerExpertOffsetsInt64Kernel>([=]() {
      int64_t total = 0;
      offsets_ptr[0] = 0;
      for (int64_t expert = 0; expert < num_experts; ++expert) {
        total += static_cast<int64_t>(rows_ptr[expert]);
        offsets_ptr[expert + 1] = total;
      }
    });
  });

  return offsets;
}

torch::Tensor qwen36_moe_w8a8_middle_layerlet(
    torch::Tensor gemm1_a,
    torch::Tensor gemm1_a_scales,
    torch::Tensor w13,
    torch::Tensor w13_scales,
    const c10::optional<at::Tensor>& w13_bias,
    torch::Tensor gemm1_output,
    torch::Tensor gemm2_a,
    torch::Tensor gemm2_a_scales,
    torch::Tensor w2,
    torch::Tensor w2_scales,
    const c10::optional<at::Tensor>& w2_bias,
    torch::Tensor gemm2_output,
    torch::Tensor expert_first_token_offset,
    int64_t gemm1_n,
    int64_t gemm1_k,
    int64_t gemm2_n,
    int64_t gemm2_k,
    int64_t num_experts) {
  require_xpu_contiguous(gemm1_a, "gemm1_a");
  require_xpu_contiguous(gemm1_a_scales, "gemm1_a_scales");
  require_xpu_contiguous(w13, "w13");
  require_xpu_contiguous(w13_scales, "w13_scales");
  require_xpu_contiguous(gemm1_output, "gemm1_output");
  require_xpu_contiguous(gemm2_a, "gemm2_a");
  require_xpu_contiguous(gemm2_a_scales, "gemm2_a_scales");
  require_xpu_contiguous(w2, "w2");
  require_xpu_contiguous(w2_scales, "w2_scales");
  require_xpu_contiguous(gemm2_output, "gemm2_output");
  require_xpu_contiguous(expert_first_token_offset, "expert_first_token_offset");

  require_same_device(gemm1_a, gemm1_a_scales, "gemm1_a_scales");
  require_same_device(gemm1_a, w13, "w13");
  require_same_device(gemm1_a, w13_scales, "w13_scales");
  require_same_device(gemm1_a, gemm1_output, "gemm1_output");
  require_same_device(gemm1_a, gemm2_a, "gemm2_a");
  require_same_device(gemm1_a, gemm2_a_scales, "gemm2_a_scales");
  require_same_device(gemm1_a, w2, "w2");
  require_same_device(gemm1_a, w2_scales, "w2_scales");
  require_same_device(gemm1_a, gemm2_output, "gemm2_output");
  require_same_device(gemm1_a, expert_first_token_offset,
                      "expert_first_token_offset");
  require_optional_same_device(gemm1_a, w13_bias, "w13_bias");
  require_optional_same_device(gemm1_a, w2_bias, "w2_bias");

  require_dtype(gemm1_a, "gemm1_a", torch::kInt8);
  require_dtype(gemm1_a_scales, "gemm1_a_scales", torch::kFloat32);
  require_dtype(w13, "w13", torch::kInt8);
  require_dtype(w13_scales, "w13_scales", torch::kFloat32);
  require_dtype(gemm2_a, "gemm2_a", torch::kInt8);
  require_dtype(gemm2_a_scales, "gemm2_a_scales", torch::kFloat32);
  require_dtype(w2, "w2", torch::kInt8);
  require_dtype(w2_scales, "w2_scales", torch::kFloat32);
  require_dtype(expert_first_token_offset, "expert_first_token_offset",
                torch::kInt64);

  TORCH_CHECK(gemm1_a.dim() == 2, "gemm1_a must be 2D");
  TORCH_CHECK(gemm1_output.dim() == 2, "gemm1_output must be 2D");
  TORCH_CHECK(gemm2_a.dim() == 2, "gemm2_a must be 2D");
  TORCH_CHECK(gemm2_output.dim() == 2, "gemm2_output must be 2D");
  TORCH_CHECK(
      gemm1_output.size(0) == gemm1_a.size(0),
      "gemm1_output row count must match gemm1_a");
  TORCH_CHECK(
      gemm2_a.size(0) == gemm1_a.size(0),
      "gemm2_a row count must match gemm1_a");
  TORCH_CHECK(
      gemm2_output.size(0) == gemm1_a.size(0),
      "gemm2_output row count must match gemm1_a");
  TORCH_CHECK(
      gemm1_output.size(1) == gemm1_n,
      "gemm1_output last dim must match gemm1_n");
  TORCH_CHECK(
      gemm2_a.size(1) == gemm2_k,
      "gemm2_a last dim must match gemm2_k");
  TORCH_CHECK(
      gemm2_output.size(1) == gemm2_n,
      "gemm2_output last dim must match gemm2_n");
  TORCH_CHECK(
      gemm1_n == gemm2_k * 2,
      "middle layerlet currently requires SiLU gate/up layout: gemm1_n == 2 * gemm2_k");

  cutlass_grouped_gemm_w8a8_int8_offsets_interface(
      gemm1_a,
      gemm1_a_scales,
      w13,
      w13_scales,
      w13_bias,
      gemm1_output,
      expert_first_token_offset,
      gemm1_n,
      gemm1_k,
      num_experts);

  silu_and_mul_quant_int8_xpu_out(gemm1_output, gemm2_a, gemm2_a_scales);

  cutlass_grouped_gemm_w8a8_int8_offsets_interface(
      gemm2_a,
      gemm2_a_scales,
      w2,
      w2_scales,
      w2_bias,
      gemm2_output,
      expert_first_token_offset,
      gemm2_n,
      gemm2_k,
      num_experts);

  return gemm2_output;
}
