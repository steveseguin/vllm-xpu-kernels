#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "utils.h"

namespace {

template <typename scalar_t>
float to_float(scalar_t value) {
  return static_cast<float>(value);
}

template <typename scalar_t>
float roundtrip_output_dtype(float value) {
  return to_float(static_cast<scalar_t>(value));
}

template <typename scalar_t>
float silu_mul_value(scalar_t gate, scalar_t up) {
  const float gate_f = to_float(gate);
  const scalar_t silu =
      static_cast<scalar_t>(gate_f / (1.0f + sycl::exp(-gate_f)));
  return to_float(static_cast<scalar_t>(silu * up));
}

template <typename scalar_t>
void launch_per_token_quant_int8(
    const scalar_t* x,
    int8_t* q,
    float* scales,
    int64_t rows,
    int64_t cols) {
  constexpr int kBlockSize = 256;
  auto& queue = vllm::xpu::vllmGetQueue();
  sycl::range<1> local(kBlockSize);
  sycl::range<1> global(rows * kBlockSize);

  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> local_max(local, cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(global, local),
        [=](sycl::nd_item<1> item)
            [[sycl::reqd_sub_group_size(16)]] {
              const int64_t row = item.get_group(0);
              const int local_id = item.get_local_id(0);
              const int local_range = item.get_local_range(0);

              float thread_max = 0.0f;
              const int64_t row_offset = row * cols;
              for (int64_t col = local_id; col < cols; col += local_range) {
                const float value = to_float(x[row_offset + col]);
                thread_max = sycl::fmax(thread_max, sycl::fabs(value));
              }

              local_max[local_id] = thread_max;
              item.barrier(sycl::access::fence_space::local_space);

              for (int stride = local_range / 2; stride > 0; stride >>= 1) {
                if (local_id < stride) {
                  local_max[local_id] =
                      sycl::fmax(local_max[local_id],
                                 local_max[local_id + stride]);
                }
                item.barrier(sycl::access::fence_space::local_space);
              }

              const float absmax = sycl::fmax(local_max[0], 1.0e-10f);
              const float scale = absmax / 127.0f;
              if (local_id == 0) {
                scales[row] = scale;
              }

              const float inv_scale = 127.0f / absmax;
              for (int64_t col = local_id; col < cols; col += local_range) {
                float value = to_float(x[row_offset + col]) * inv_scale;
                value = sycl::round(value);
                value = sycl::fmin(127.0f, sycl::fmax(-127.0f, value));
                q[row_offset + col] = static_cast<int8_t>(value);
              }
            });
  });
}

template <typename scalar_t>
void launch_silu_and_mul_quant_int8(
    const scalar_t* x,
    int8_t* q,
    float* scales,
    int64_t rows,
    int64_t cols) {
  constexpr int kBlockSize = 256;
  auto& queue = vllm::xpu::vllmGetQueue();
  sycl::range<1> local(kBlockSize);
  sycl::range<1> global(rows * kBlockSize);

  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> local_max(local, cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(global, local),
        [=](sycl::nd_item<1> item)
            [[sycl::reqd_sub_group_size(16)]] {
              const int64_t row = item.get_group(0);
              const int local_id = item.get_local_id(0);
              const int local_range = item.get_local_range(0);
              const int64_t input_row_offset = row * cols * 2;
              const int64_t output_row_offset = row * cols;

              float thread_max = 0.0f;
              for (int64_t col = local_id; col < cols; col += local_range) {
                const scalar_t gate = x[input_row_offset + col];
                const scalar_t up = x[input_row_offset + cols + col];
                const float value = silu_mul_value(gate, up);
                thread_max = sycl::fmax(thread_max, sycl::fabs(value));
              }

              local_max[local_id] = thread_max;
              item.barrier(sycl::access::fence_space::local_space);

              for (int stride = local_range / 2; stride > 0; stride >>= 1) {
                if (local_id < stride) {
                  local_max[local_id] =
                      sycl::fmax(local_max[local_id],
                                 local_max[local_id + stride]);
                }
                item.barrier(sycl::access::fence_space::local_space);
              }

              const float absmax = sycl::fmax(local_max[0], 1.0e-10f);
              const float scale = absmax / 127.0f;
              if (local_id == 0) {
                scales[row] = scale;
              }

              const float inv_scale = 127.0f / absmax;
              for (int64_t col = local_id; col < cols; col += local_range) {
                const scalar_t gate = x[input_row_offset + col];
                const scalar_t up = x[input_row_offset + cols + col];
                float value = silu_mul_value(gate, up);
                value = sycl::round(value * inv_scale);
                value = sycl::fmin(127.0f, sycl::fmax(-127.0f, value));
                q[output_row_offset + col] = static_cast<int8_t>(value);
              }
            });
  });
}

std::vector<int64_t> make_scale_shape(const torch::Tensor& x) {
  std::vector<int64_t> scale_shape;
  scale_shape.reserve(x.dim());
  for (int64_t i = 0; i < x.dim() - 1; ++i) {
    scale_shape.push_back(x.size(i));
  }
  scale_shape.push_back(1);
  return scale_shape;
}

bool shape_matches(
    const torch::Tensor& tensor,
    const std::vector<int64_t>& expected) {
  if (tensor.dim() != static_cast<int64_t>(expected.size())) {
    return false;
  }
  for (int64_t i = 0; i < tensor.dim(); ++i) {
    if (tensor.size(i) != expected[i]) {
      return false;
    }
  }
  return true;
}

void check_quant_input(const torch::Tensor& x, const char* op_name) {
  TORCH_CHECK(x.is_xpu(), "x must be an XPU tensor");
  TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dimensions");
  TORCH_CHECK(
      x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kFloat16 ||
          x.scalar_type() == torch::kBFloat16,
      op_name,
      " only supports fp32, fp16, and bf16 inputs, got ",
      x.scalar_type());
}

void check_out_tensor(
    const torch::Tensor& x,
    const torch::Tensor& tensor,
    const char* tensor_name,
    c10::ScalarType expected_dtype,
    const std::vector<int64_t>& expected_shape,
    const char* op_name) {
  TORCH_CHECK(tensor.is_xpu(), tensor_name, " must be an XPU tensor");
  TORCH_CHECK(
      tensor.device() == x.device(),
      tensor_name,
      " must be on the same XPU device as x");
  TORCH_CHECK(
      tensor.scalar_type() == expected_dtype,
      tensor_name,
      " has wrong dtype for ",
      op_name);
  TORCH_CHECK(
      tensor.is_contiguous(),
      tensor_name,
      " must be contiguous for ",
      op_name);
  TORCH_CHECK(
      shape_matches(tensor, expected_shape),
      tensor_name,
      " has wrong shape for ",
      op_name);
}

void check_quant_out_tensors(
    const torch::Tensor& x,
    const torch::Tensor& q,
    const torch::Tensor& scales,
    const std::vector<int64_t>& q_shape,
    const char* op_name) {
  TORCH_CHECK(
      x.is_contiguous(),
      op_name,
      " requires contiguous x to avoid hidden out-variant allocation");
  check_out_tensor(x, q, "q", torch::kInt8, q_shape, op_name);
  check_out_tensor(
      x, scales, "scales", torch::kFloat32, make_scale_shape(x), op_name);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> per_token_quant_int8_xpu(
    const torch::Tensor& x) {
  check_quant_input(x, "per_token_quant_int8_xpu");

  auto x_contig = x.contiguous();
  const int64_t cols = x_contig.size(-1);
  const int64_t rows = x_contig.numel() / cols;

  auto q = torch::empty_like(x_contig, x_contig.options().dtype(torch::kInt8));

  std::vector<int64_t> scale_shape = make_scale_shape(x_contig);
  auto scales = torch::empty(scale_shape, x_contig.options().dtype(torch::kFloat32));

  if (rows == 0 || cols == 0) {
    return {q, scales};
  }

  if (x_contig.scalar_type() == torch::kFloat32) {
    launch_per_token_quant_int8(
        x_contig.data_ptr<float>(), q.data_ptr<int8_t>(), scales.data_ptr<float>(),
        rows, cols);
  } else if (x_contig.scalar_type() == torch::kFloat16) {
    launch_per_token_quant_int8(
        reinterpret_cast<const sycl::half*>(x_contig.data_ptr()),
        q.data_ptr<int8_t>(),
        scales.data_ptr<float>(),
        rows,
        cols);
  } else {
    launch_per_token_quant_int8(
        reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(x_contig.data_ptr()),
        q.data_ptr<int8_t>(),
        scales.data_ptr<float>(),
        rows,
        cols);
  }

  return {q, scales};
}

std::tuple<torch::Tensor, torch::Tensor> per_token_quant_int8_xpu_out(
    const torch::Tensor& x,
    torch::Tensor& q,
    torch::Tensor& scales) {
  check_quant_input(x, "per_token_quant_int8_xpu_out");
  std::vector<int64_t> q_shape = x.sizes().vec();
  check_quant_out_tensors(x, q, scales, q_shape, "per_token_quant_int8_xpu_out");

  const int64_t cols = x.size(-1);
  const int64_t rows = x.numel() / cols;
  if (rows == 0 || cols == 0) {
    return {q, scales};
  }

  if (x.scalar_type() == torch::kFloat32) {
    launch_per_token_quant_int8(
        x.data_ptr<float>(), q.data_ptr<int8_t>(), scales.data_ptr<float>(),
        rows, cols);
  } else if (x.scalar_type() == torch::kFloat16) {
    launch_per_token_quant_int8(
        reinterpret_cast<const sycl::half*>(x.data_ptr()),
        q.data_ptr<int8_t>(),
        scales.data_ptr<float>(),
        rows,
        cols);
  } else {
    launch_per_token_quant_int8(
        reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(x.data_ptr()),
        q.data_ptr<int8_t>(),
        scales.data_ptr<float>(),
        rows,
        cols);
  }

  return {q, scales};
}

std::tuple<torch::Tensor, torch::Tensor> silu_and_mul_quant_int8_xpu(
    const torch::Tensor& x) {
  check_quant_input(x, "silu_and_mul_quant_int8_xpu");

  auto x_contig = x.contiguous();
  const int64_t input_cols = x_contig.size(-1);
  TORCH_CHECK(
      input_cols % 2 == 0,
      "silu_and_mul_quant_int8_xpu expects an even last dimension, got ",
      input_cols);
  const int64_t cols = input_cols / 2;
  const int64_t rows = x_contig.numel() / input_cols;

  std::vector<int64_t> q_shape;
  q_shape.reserve(x_contig.dim());
  for (int64_t i = 0; i < x_contig.dim() - 1; ++i) {
    q_shape.push_back(x_contig.size(i));
  }
  q_shape.push_back(cols);

  auto q = torch::empty(q_shape, x_contig.options().dtype(torch::kInt8));

  std::vector<int64_t> scale_shape = make_scale_shape(x_contig);
  auto scales = torch::empty(scale_shape, x_contig.options().dtype(torch::kFloat32));

  if (rows == 0 || cols == 0) {
    return {q, scales};
  }

  if (x_contig.scalar_type() == torch::kFloat32) {
    launch_silu_and_mul_quant_int8(
        x_contig.data_ptr<float>(), q.data_ptr<int8_t>(), scales.data_ptr<float>(),
        rows, cols);
  } else if (x_contig.scalar_type() == torch::kFloat16) {
    launch_silu_and_mul_quant_int8(
        reinterpret_cast<const sycl::half*>(x_contig.data_ptr()),
        q.data_ptr<int8_t>(),
        scales.data_ptr<float>(),
        rows,
        cols);
  } else {
    launch_silu_and_mul_quant_int8(
        reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(x_contig.data_ptr()),
        q.data_ptr<int8_t>(),
        scales.data_ptr<float>(),
        rows,
        cols);
  }

  return {q, scales};
}

std::tuple<torch::Tensor, torch::Tensor> silu_and_mul_quant_int8_xpu_out(
    const torch::Tensor& x,
    torch::Tensor& q,
    torch::Tensor& scales) {
  check_quant_input(x, "silu_and_mul_quant_int8_xpu_out");
  const int64_t input_cols = x.size(-1);
  TORCH_CHECK(
      input_cols % 2 == 0,
      "silu_and_mul_quant_int8_xpu_out expects an even last dimension, got ",
      input_cols);
  const int64_t cols = input_cols / 2;

  std::vector<int64_t> q_shape;
  q_shape.reserve(x.dim());
  for (int64_t i = 0; i < x.dim() - 1; ++i) {
    q_shape.push_back(x.size(i));
  }
  q_shape.push_back(cols);
  check_quant_out_tensors(
      x, q, scales, q_shape, "silu_and_mul_quant_int8_xpu_out");

  const int64_t rows = x.numel() / input_cols;
  if (rows == 0 || cols == 0) {
    return {q, scales};
  }

  if (x.scalar_type() == torch::kFloat32) {
    launch_silu_and_mul_quant_int8(
        x.data_ptr<float>(), q.data_ptr<int8_t>(), scales.data_ptr<float>(),
        rows, cols);
  } else if (x.scalar_type() == torch::kFloat16) {
    launch_silu_and_mul_quant_int8(
        reinterpret_cast<const sycl::half*>(x.data_ptr()),
        q.data_ptr<int8_t>(),
        scales.data_ptr<float>(),
        rows,
        cols);
  } else {
    launch_silu_and_mul_quant_int8(
        reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(x.data_ptr()),
        q.data_ptr<int8_t>(),
        scales.data_ptr<float>(),
        rows,
        cols);
  }

  return {q, scales};
}
