#include <array>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <c10/xpu/XPUStream.h>
#include <dnnl.hpp>
#include <torch/torch.h>

#include "onednn_runtime.h"
#include "../ops.h"

namespace {

void require_tensor(
    const torch::Tensor& tensor,
    const char* name,
    at::ScalarType dtype,
    int64_t dims,
    const at::Device& device) {
  TORCH_CHECK(tensor.defined(), name, " must be defined");
  TORCH_CHECK(tensor.device() == device, name, " must be on ", device);
  TORCH_CHECK(tensor.scalar_type() == dtype,
              name,
              " dtype mismatch: expected ",
              dtype,
              " got ",
              tensor.scalar_type());
  TORCH_CHECK(tensor.dim() == dims,
              name,
              " dim mismatch: expected ",
              dims,
              " got ",
              tensor.dim());
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void require_shape(
    const torch::Tensor& tensor,
    const char* name,
    std::initializer_list<int64_t> shape) {
  const auto actual = tensor.sizes().vec();
  const auto expected = std::vector<int64_t>(shape);
  TORCH_CHECK(actual == expected, name, " shape mismatch");
}

dnnl::memory::data_type dnnl_dst_dtype(const torch::Tensor& tensor) {
  if (tensor.scalar_type() == at::ScalarType::BFloat16) {
    return dnnl::memory::data_type::bf16;
  }
  if (tensor.scalar_type() == at::ScalarType::Half) {
    return dnnl::memory::data_type::f16;
  }
  TORCH_CHECK(false, "sidecar output tensors must be bf16 or f16");
}

struct SidecarMatmulStats {
  int64_t construct_us = 0;
  int64_t execute_wait_us = 0;
  int64_t cache_hit = 0;
};

struct SidecarMatmulCacheKey {
  int64_t device_index;
  int64_t m;
  int64_t k;
  int64_t n;
  int64_t num_experts;
  int64_t dst_dtype;
  int64_t weight_layout;

  bool operator==(const SidecarMatmulCacheKey& other) const {
    return device_index == other.device_index && m == other.m && k == other.k &&
        n == other.n && num_experts == other.num_experts &&
        dst_dtype == other.dst_dtype && weight_layout == other.weight_layout;
  }
};

struct SidecarMatmulCacheKeyHash {
  size_t operator()(const SidecarMatmulCacheKey& key) const {
    size_t h = 0;
    auto mix = [&h](int64_t value) {
      size_t v = std::hash<int64_t>{}(value);
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(key.device_index);
    mix(key.m);
    mix(key.k);
    mix(key.n);
    mix(key.num_experts);
    mix(key.dst_dtype);
    mix(key.weight_layout);
    return h;
  }
};

struct CachedSidecarMatmul {
  CachedSidecarMatmul(dnnl::memory::desc src_md,
                      dnnl::memory::desc weights_md,
                      dnnl::memory::desc dst_md,
                      dnnl::memory::desc src_scales_md,
                      dnnl::memory::desc weights_scales_md,
                      dnnl::matmul prim)
      : src_md(std::move(src_md)),
        weights_md(std::move(weights_md)),
        dst_md(std::move(dst_md)),
        src_scales_md(std::move(src_scales_md)),
        weights_scales_md(std::move(weights_scales_md)),
        prim(std::move(prim)) {}

  dnnl::memory::desc src_md;
  dnnl::memory::desc weights_md;
  dnnl::memory::desc dst_md;
  dnnl::memory::desc src_scales_md;
  dnnl::memory::desc weights_scales_md;
  dnnl::matmul prim;
};

std::mutex g_sidecar_matmul_cache_mutex;
std::unordered_map<SidecarMatmulCacheKey,
                   std::shared_ptr<CachedSidecarMatmul>,
                   SidecarMatmulCacheKeyHash>
    g_sidecar_matmul_cache;

int64_t sidecar_matmul_cache_size() {
  std::lock_guard<std::mutex> guard(g_sidecar_matmul_cache_mutex);
  return static_cast<int64_t>(g_sidecar_matmul_cache.size());
}

std::shared_ptr<CachedSidecarMatmul> get_cached_grouped_matmul(
    dnnl::engine& engine,
    int64_t device_index,
    const torch::Tensor& dst,
    int64_t m,
    int64_t k,
    int64_t n,
    int64_t num_experts,
    dnnl::memory::format_tag weight_layout,
    int64_t* cache_hit,
    int64_t* construct_us) {
  SidecarMatmulCacheKey key{
      device_index,
      m,
      k,
      n,
      num_experts,
      static_cast<int64_t>(dnnl_dst_dtype(dst)),
      static_cast<int64_t>(weight_layout),
  };

  {
    std::lock_guard<std::mutex> guard(g_sidecar_matmul_cache_mutex);
    auto it = g_sidecar_matmul_cache.find(key);
    if (it != g_sidecar_matmul_cache.end()) {
      *cache_hit = 1;
      *construct_us = 0;
      return it->second;
    }
  }

  const auto construct_start = std::chrono::steady_clock::now();
  auto src_md = dnnl::memory::desc::grouped(
      {m, k}, dnnl::memory::data_type::s8, 0, num_experts);
  auto dst_md = dnnl::memory::desc::grouped(
      {m, n}, dnnl_dst_dtype(dst), 0, num_experts);
  auto weights_md = dnnl::memory::desc(
      {num_experts, k, n}, dnnl::memory::data_type::s8, weight_layout);
  auto src_scales_md = dnnl::memory::desc(
      {m}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::a);
  auto weights_scales_md = dnnl::memory::desc(
      {num_experts, n}, dnnl::memory::data_type::f32,
      dnnl::memory::format_tag::ab);

  dnnl::primitive_attr attr;
  attr.set_scales_mask(DNNL_ARG_SRC, 1 << 0);
  attr.set_scales_mask(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 2));

  auto pd = dnnl::matmul::primitive_desc(engine, src_md, weights_md, dst_md, attr);
  auto cached = std::make_shared<CachedSidecarMatmul>(
      src_md,
      weights_md,
      dst_md,
      src_scales_md,
      weights_scales_md,
      dnnl::matmul(pd));
  const auto construct_end = std::chrono::steady_clock::now();

  {
    std::lock_guard<std::mutex> guard(g_sidecar_matmul_cache_mutex);
    auto inserted = g_sidecar_matmul_cache.emplace(key, cached);
    if (!inserted.second) {
      *cache_hit = 1;
      *construct_us = 0;
      return inserted.first->second;
    }
  }

  *cache_hit = 0;
  *construct_us = std::chrono::duration_cast<std::chrono::microseconds>(
      construct_end - construct_start).count();
  return cached;
}

SidecarMatmulStats execute_grouped_matmul(
    dnnl::engine& engine,
    dnnl::stream& engine_stream,
    const torch::Tensor& src,
    const torch::Tensor& src_scales,
    const torch::Tensor& weights,
    const torch::Tensor& weights_scales,
    const torch::Tensor& dst,
    const torch::Tensor& onednn_grouped_offsets,
    int64_t m,
    int64_t k,
    int64_t n,
    int64_t num_experts,
    dnnl::memory::format_tag weight_layout) {
  const dnnl::memory::dims src_dims = {m, k};
  const dnnl::memory::dims weights_dims = {num_experts, k, n};
  const dnnl::memory::dims dst_dims = {m, n};

  auto src_md = dnnl::memory::desc::grouped(
      src_dims, dnnl::memory::data_type::s8, 0, num_experts);
  auto dst_md = dnnl::memory::desc::grouped(
      dst_dims, dnnl_dst_dtype(dst), 0, num_experts);
  auto weights_md = dnnl::memory::desc(
      weights_dims, dnnl::memory::data_type::s8, weight_layout);

  dnnl::primitive_attr attr;
  attr.set_scales_mask(DNNL_ARG_SRC, 1 << 0);
  attr.set_scales_mask(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 2));

  const auto construct_start = std::chrono::steady_clock::now();
  auto pd = dnnl::matmul::primitive_desc(engine, src_md, weights_md, dst_md, attr);
  auto prim = dnnl::matmul(pd);

  std::vector<void*> src_handles = {
      const_cast<void*>(src.data_ptr()),
      const_cast<void*>(onednn_grouped_offsets.data_ptr())};
  std::vector<void*> dst_handles = {
      dst.data_ptr(),
      const_cast<void*>(onednn_grouped_offsets.data_ptr())};

  auto src_mem = dnnl::sycl_interop::make_memory(
      src_md, engine, dnnl::sycl_interop::memory_kind::usm, src_handles);
  auto dst_mem = dnnl::sycl_interop::make_memory(
      dst_md, engine, dnnl::sycl_interop::memory_kind::usm, dst_handles);
  auto weights_mem = oneDNN::make_onednn_memory(
      weights_md, engine, const_cast<void*>(weights.data_ptr()));
  auto src_scales_mem = oneDNN::make_onednn_memory(
      dnnl::memory::desc({m}, dnnl::memory::data_type::f32,
                         dnnl::memory::format_tag::a),
      engine,
      const_cast<void*>(src_scales.data_ptr()));
  auto weights_scales_mem = oneDNN::make_onednn_memory(
      dnnl::memory::desc({num_experts, n}, dnnl::memory::data_type::f32,
                         dnnl::memory::format_tag::ab),
      engine,
      const_cast<void*>(weights_scales.data_ptr()));
  const auto construct_end = std::chrono::steady_clock::now();

  std::unordered_map<int, dnnl::memory> args = {
      {DNNL_ARG_SRC, src_mem},
      {DNNL_ARG_WEIGHTS, weights_mem},
      {DNNL_ARG_DST, dst_mem},
      {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, src_scales_mem},
      {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, weights_scales_mem},
  };

  const auto execute_start = std::chrono::steady_clock::now();
  prim.execute(engine_stream, args);
  engine_stream.wait();
  const auto execute_end = std::chrono::steady_clock::now();

  return {
      std::chrono::duration_cast<std::chrono::microseconds>(
          construct_end - construct_start).count(),
      std::chrono::duration_cast<std::chrono::microseconds>(
          execute_end - execute_start).count(),
      0};
}

SidecarMatmulStats execute_cached_grouped_matmul(
    dnnl::engine& engine,
    dnnl::stream& engine_stream,
    int64_t device_index,
    const torch::Tensor& src,
    const torch::Tensor& src_scales,
    const torch::Tensor& weights,
    const torch::Tensor& weights_scales,
    const torch::Tensor& dst,
    const torch::Tensor& onednn_grouped_offsets,
    int64_t m,
    int64_t k,
    int64_t n,
    int64_t num_experts,
    dnnl::memory::format_tag weight_layout,
    bool wait_after_execute) {
  int64_t cache_hit = 0;
  int64_t construct_us = 0;
  auto cached = get_cached_grouped_matmul(engine,
                                          device_index,
                                          dst,
                                          m,
                                          k,
                                          n,
                                          num_experts,
                                          weight_layout,
                                          &cache_hit,
                                          &construct_us);

  std::vector<void*> src_handles = {
      const_cast<void*>(src.data_ptr()),
      const_cast<void*>(onednn_grouped_offsets.data_ptr())};
  std::vector<void*> dst_handles = {
      dst.data_ptr(),
      const_cast<void*>(onednn_grouped_offsets.data_ptr())};

  auto src_mem = dnnl::sycl_interop::make_memory(
      cached->src_md, engine, dnnl::sycl_interop::memory_kind::usm, src_handles);
  auto dst_mem = dnnl::sycl_interop::make_memory(
      cached->dst_md, engine, dnnl::sycl_interop::memory_kind::usm, dst_handles);
  auto weights_mem = oneDNN::make_onednn_memory(
      cached->weights_md, engine, const_cast<void*>(weights.data_ptr()));
  auto src_scales_mem = oneDNN::make_onednn_memory(
      cached->src_scales_md, engine, const_cast<void*>(src_scales.data_ptr()));
  auto weights_scales_mem = oneDNN::make_onednn_memory(
      cached->weights_scales_md,
      engine,
      const_cast<void*>(weights_scales.data_ptr()));

  std::unordered_map<int, dnnl::memory> args = {
      {DNNL_ARG_SRC, src_mem},
      {DNNL_ARG_WEIGHTS, weights_mem},
      {DNNL_ARG_DST, dst_mem},
      {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, src_scales_mem},
      {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, weights_scales_mem},
  };

  const auto execute_start = std::chrono::steady_clock::now();
  cached->prim.execute(engine_stream, args);
  if (wait_after_execute) {
    engine_stream.wait();
  }
  const auto execute_end = std::chrono::steady_clock::now();

  return {
      construct_us,
      std::chrono::duration_cast<std::chrono::microseconds>(
          execute_end - execute_start).count(),
      cache_hit};
}

void validate_grouped_pd_and_handles(
    dnnl::engine& engine,
    const torch::Tensor& src,
    const torch::Tensor& src_scales,
    const torch::Tensor& weights,
    const torch::Tensor& weights_scales,
    const torch::Tensor& dst,
    const c10::optional<at::Tensor>& onednn_grouped_offsets,
    int64_t m,
    int64_t k,
    int64_t n,
    int64_t num_experts,
    dnnl::memory::format_tag weight_layout,
    int64_t* handle_wrap_ok) {
  const dnnl::memory::dims src_dims = {m, k};
  const dnnl::memory::dims weights_dims = {num_experts, k, n};
  const dnnl::memory::dims dst_dims = {m, n};

  auto src_md = dnnl::memory::desc::grouped(
      src_dims, dnnl::memory::data_type::s8, 0, num_experts);
  auto dst_md = dnnl::memory::desc::grouped(
      dst_dims, dnnl_dst_dtype(dst), 0, num_experts);
  auto weights_md = dnnl::memory::desc(
      weights_dims, dnnl::memory::data_type::s8, weight_layout);

  dnnl::primitive_attr attr;
  attr.set_scales_mask(DNNL_ARG_SRC, 1 << 0);
  attr.set_scales_mask(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 2));

  auto pd = dnnl::matmul::primitive_desc(engine, src_md, weights_md, dst_md, attr);
  auto prim = dnnl::matmul(pd);
  (void)prim;

  if (onednn_grouped_offsets.has_value()) {
    std::vector<void*> src_handles = {
        const_cast<void*>(src.data_ptr()),
        const_cast<void*>(onednn_grouped_offsets.value().data_ptr())};
    std::vector<void*> dst_handles = {
        dst.data_ptr(),
        const_cast<void*>(onednn_grouped_offsets.value().data_ptr())};

    auto src_mem = dnnl::sycl_interop::make_memory(
        src_md, engine, dnnl::sycl_interop::memory_kind::usm, src_handles);
    auto dst_mem = dnnl::sycl_interop::make_memory(
        dst_md, engine, dnnl::sycl_interop::memory_kind::usm, dst_handles);
    (void)src_mem;
    (void)dst_mem;
    *handle_wrap_ok = 1;
  }

  auto weights_mem = oneDNN::make_onednn_memory(
      weights_md, engine, const_cast<void*>(weights.data_ptr()));
  auto src_scales_mem = oneDNN::make_onednn_memory(
      dnnl::memory::desc({m}, dnnl::memory::data_type::f32,
                         dnnl::memory::format_tag::a),
      engine,
      const_cast<void*>(src_scales.data_ptr()));
  auto weights_scales_mem = oneDNN::make_onednn_memory(
      dnnl::memory::desc({num_experts, n}, dnnl::memory::data_type::f32,
                         dnnl::memory::format_tag::ab),
      engine,
      const_cast<void*>(weights_scales.data_ptr()));

  TORCH_CHECK(src_scales_mem.get_desc().get_dims()[0] == m,
              "source scales descriptor changed");
  TORCH_CHECK(weights_scales_mem.get_desc().get_dims()[0] == num_experts,
              "weight scales descriptor changed");
  (void)weights_mem;
}

}  // namespace

torch::Tensor qwen36_moe_onednn_sidecar_probe(
    const torch::Tensor& hidden_states,
    const torch::Tensor& topk_weights,
    const torch::Tensor& topk_ids,
    const torch::Tensor& w13,
    const torch::Tensor& w13_scales,
    const torch::Tensor& w2,
    const torch::Tensor& w2_scales,
    const torch::Tensor& output,
    const torch::Tensor& remapped_hidden_states,
    const torch::Tensor& rows_per_expert,
    const torch::Tensor& unpermuted_row_to_permuted_row,
    const torch::Tensor& gemm1_a,
    const torch::Tensor& gemm1_a_scales,
    const torch::Tensor& gemm1_output,
    const torch::Tensor& act_output,
    const torch::Tensor& gemm2_a,
    const torch::Tensor& gemm2_a_scales,
    const torch::Tensor& gemm2_output,
    const c10::optional<at::Tensor>& onednn_grouped_offsets,
    int64_t layer_index,
    bool dry_create_descriptors,
    int64_t execute_mode) {
  const int64_t requested_execute_mode = execute_mode;
  const bool return_existing_output = execute_mode == 123 || execute_mode == 133;
  if (execute_mode == 123) {
    execute_mode = 23;
  } else if (execute_mode == 133) {
    execute_mode = 33;
  }

  TORCH_CHECK(hidden_states.defined(), "hidden_states must be defined");
  TORCH_CHECK(hidden_states.device().type() == at::kXPU,
              "hidden_states must be XPU");
  const at::Device device = hidden_states.device();
  const at::DeviceGuard device_guard(device);

  require_tensor(hidden_states, "hidden_states", at::ScalarType::BFloat16, 2, device);
  require_tensor(topk_weights, "topk_weights", at::ScalarType::Float, 2, device);
  require_tensor(topk_ids, "topk_ids", at::ScalarType::Int, 2, device);
  require_tensor(w13, "w13", at::ScalarType::Char, 3, device);
  require_tensor(w13_scales, "w13_scales", at::ScalarType::Float, 2, device);
  require_tensor(w2, "w2", at::ScalarType::Char, 3, device);
  require_tensor(w2_scales, "w2_scales", at::ScalarType::Float, 2, device);
  require_tensor(output, "output", at::ScalarType::BFloat16, 2, device);
  require_tensor(remapped_hidden_states,
                 "remapped_hidden_states",
                 at::ScalarType::Char,
                 2,
                 device);
  require_tensor(rows_per_expert, "rows_per_expert", at::ScalarType::Int, 1, device);
  require_tensor(unpermuted_row_to_permuted_row,
                 "unpermuted_row_to_permuted_row",
                 at::ScalarType::Int,
                 2,
                 device);
  require_tensor(gemm1_a, "gemm1_a", at::ScalarType::Char, 2, device);
  require_tensor(gemm1_a_scales, "gemm1_a_scales", at::ScalarType::Float, 2, device);
  require_tensor(gemm1_output, "gemm1_output", at::ScalarType::BFloat16, 2, device);
  require_tensor(act_output, "act_output", at::ScalarType::BFloat16, 2, device);
  require_tensor(gemm2_a, "gemm2_a", at::ScalarType::Char, 2, device);
  require_tensor(gemm2_a_scales, "gemm2_a_scales", at::ScalarType::Float, 2, device);
  require_tensor(gemm2_output, "gemm2_output", at::ScalarType::BFloat16, 2, device);
  if (onednn_grouped_offsets.has_value()) {
    require_tensor(onednn_grouped_offsets.value(),
                   "onednn_grouped_offsets",
                   at::ScalarType::Int,
                   1,
                   device);
  }

  const int64_t num_rows = hidden_states.size(0);
  const int64_t hidden_size = hidden_states.size(1);
  const int64_t topk = topk_weights.size(1);
  const int64_t num_moe_inputs = num_rows * topk;
  const int64_t num_experts = rows_per_expert.numel();
  const int64_t gemm1_n = gemm1_output.size(1);
  TORCH_CHECK(gemm1_n % 2 == 0, "GEMM1 output N must be gate/up paired");
  const int64_t inter_size = gemm1_n / 2;

  require_shape(topk_weights, "topk_weights", {num_rows, topk});
  require_shape(topk_ids, "topk_ids", {num_rows, topk});
  require_shape(output, "output", {num_rows, hidden_size});
  require_shape(unpermuted_row_to_permuted_row,
                "unpermuted_row_to_permuted_row",
                {num_rows, topk});
  require_shape(remapped_hidden_states,
                "remapped_hidden_states",
                {num_moe_inputs, hidden_size});
  require_shape(gemm1_a, "gemm1_a", {num_moe_inputs, hidden_size});
  require_shape(gemm1_a_scales, "gemm1_a_scales", {num_moe_inputs, 1});
  require_shape(w13, "w13", {num_experts, hidden_size, 2 * inter_size});
  require_shape(w13_scales, "w13_scales", {num_experts, 2 * inter_size});
  require_shape(gemm1_output, "gemm1_output", {num_moe_inputs, 2 * inter_size});
  require_shape(act_output, "act_output", {num_moe_inputs, inter_size});
  require_shape(gemm2_a, "gemm2_a", {num_moe_inputs, inter_size});
  require_shape(gemm2_a_scales, "gemm2_a_scales", {num_moe_inputs, 1});
  require_shape(w2, "w2", {num_experts, inter_size, hidden_size});
  require_shape(w2_scales, "w2_scales", {num_experts, hidden_size});
  require_shape(gemm2_output, "gemm2_output", {num_moe_inputs, hidden_size});
  if (onednn_grouped_offsets.has_value()) {
    require_shape(onednn_grouped_offsets.value(),
                  "onednn_grouped_offsets",
                  {num_experts});
  }

  int64_t descriptor_create_ok = 0;
  int64_t handle_wrap_ok = 0;
  int64_t execute_ok = 0;
  int64_t execute_construct_us = 0;
  int64_t execute_wait_us = 0;
  int64_t gemm1_cache_hit = 0;
  int64_t gemm1_construct_us = 0;
  int64_t gemm1_execute_us = 0;
  int64_t gemm2_cache_hit = 0;
  int64_t gemm2_construct_us = 0;
  int64_t gemm2_execute_us = 0;
  int64_t both_wall_us = 0;
  int64_t middle_activation_quant_us = 0;
  int64_t middle_wall_us = 0;
  int64_t gemm1_wait_after_execute = 1;
  int64_t gemm2_wait_after_execute = 1;
  int64_t cached_execution_path = 0;
  if (dry_create_descriptors) {
    const int dev_id = c10::xpu::getCurrentXPUStream().device_index();
    at::Device current_device(at::kXPU, dev_id);
    auto& engine = oneDNN::GpuEngineManager::Instance().get_engine(current_device);
    validate_grouped_pd_and_handles(engine,
                                    gemm1_a,
                                    gemm1_a_scales,
                                    w13,
                                    w13_scales,
                                    gemm1_output,
                                    onednn_grouped_offsets,
                                    num_moe_inputs,
                                    hidden_size,
                                    2 * inter_size,
                                    num_experts,
                                    dnnl::memory::format_tag::abc,
                                    &handle_wrap_ok);
    validate_grouped_pd_and_handles(engine,
                                    gemm2_a,
                                    gemm2_a_scales,
                                    w2,
                                    w2_scales,
                                    gemm2_output,
                                    onednn_grouped_offsets,
                                    num_moe_inputs,
                                    inter_size,
                                    hidden_size,
                                    num_experts,
                                    dnnl::memory::format_tag::abc,
                                    &handle_wrap_ok);
    descriptor_create_ok = 1;
  }

  if (execute_mode != 0) {
    TORCH_CHECK(onednn_grouped_offsets.has_value(),
                "oneDNN sidecar execution requires grouped offsets");
    const int dev_id = c10::xpu::getCurrentXPUStream().device_index();
    at::Device current_device(at::kXPU, dev_id);
    auto& engine = oneDNN::GpuEngineManager::Instance().get_engine(current_device);
    auto& stream = oneDNN::GpuStreamManager::Instance().get_stream(dev_id);
    SidecarMatmulStats exec_stats;
    if (execute_mode == 1 || execute_mode == 11) {
      gemm1_wait_after_execute = execute_mode == 1 ? 1 : 0;
      cached_execution_path = 1;
      exec_stats = execute_cached_grouped_matmul(engine,
                                                 stream,
                                                 dev_id,
                                                 gemm1_a,
                                                 gemm1_a_scales,
                                                 w13,
                                                 w13_scales,
                                                 gemm1_output,
                                                 onednn_grouped_offsets.value(),
                                                 num_moe_inputs,
                                                 hidden_size,
                                                 2 * inter_size,
                                                 num_experts,
                                                 dnnl::memory::format_tag::abc,
                                                 gemm1_wait_after_execute != 0);
      gemm1_cache_hit = exec_stats.cache_hit;
      gemm1_construct_us = exec_stats.construct_us;
      gemm1_execute_us = exec_stats.execute_wait_us;
    } else if (execute_mode == 2 || execute_mode == 12) {
      gemm2_wait_after_execute = execute_mode == 2 ? 1 : 0;
      cached_execution_path = 1;
      exec_stats = execute_cached_grouped_matmul(engine,
                                                 stream,
                                                 dev_id,
                                                 gemm2_a,
                                                 gemm2_a_scales,
                                                 w2,
                                                 w2_scales,
                                                 gemm2_output,
                                                 onednn_grouped_offsets.value(),
                                                 num_moe_inputs,
                                                 inter_size,
                                                 hidden_size,
                                                 num_experts,
                                                 dnnl::memory::format_tag::abc,
                                                 gemm2_wait_after_execute != 0);
      gemm2_cache_hit = exec_stats.cache_hit;
      gemm2_construct_us = exec_stats.construct_us;
      gemm2_execute_us = exec_stats.execute_wait_us;
    } else if (execute_mode == 3 || execute_mode == 13) {
      const auto both_start = std::chrono::steady_clock::now();
      gemm1_wait_after_execute = 0;
      gemm2_wait_after_execute = execute_mode == 3 ? 1 : 0;
      cached_execution_path = 1;
      auto gemm1_stats = execute_cached_grouped_matmul(engine,
                                                       stream,
                                                       dev_id,
                                                       gemm1_a,
                                                       gemm1_a_scales,
                                                       w13,
                                                       w13_scales,
                                                       gemm1_output,
                                                       onednn_grouped_offsets.value(),
                                                       num_moe_inputs,
                                                       hidden_size,
                                                       2 * inter_size,
                                                       num_experts,
                                                       dnnl::memory::format_tag::abc,
                                                       false);
      auto gemm2_stats = execute_cached_grouped_matmul(engine,
                                                       stream,
                                                       dev_id,
                                                       gemm2_a,
                                                       gemm2_a_scales,
                                                       w2,
                                                       w2_scales,
                                                       gemm2_output,
                                                       onednn_grouped_offsets.value(),
                                                       num_moe_inputs,
                                                       inter_size,
                                                       hidden_size,
                                                       num_experts,
                                                       dnnl::memory::format_tag::abc,
                                                       gemm2_wait_after_execute != 0);
      const auto both_end = std::chrono::steady_clock::now();
      gemm1_cache_hit = gemm1_stats.cache_hit;
      gemm1_construct_us = gemm1_stats.construct_us;
      gemm1_execute_us = gemm1_stats.execute_wait_us;
      gemm2_cache_hit = gemm2_stats.cache_hit;
      gemm2_construct_us = gemm2_stats.construct_us;
      gemm2_execute_us = gemm2_stats.execute_wait_us;
      exec_stats.construct_us = gemm1_stats.construct_us + gemm2_stats.construct_us;
      exec_stats.execute_wait_us = std::chrono::duration_cast<std::chrono::microseconds>(
          both_end - both_start).count();
      both_wall_us = exec_stats.execute_wait_us;
    } else if (execute_mode == 23 || execute_mode == 33) {
      const auto middle_start = std::chrono::steady_clock::now();
      gemm1_wait_after_execute = 0;
      gemm2_wait_after_execute = execute_mode == 23 ? 1 : 0;
      cached_execution_path = 1;
      auto gemm1_stats = execute_cached_grouped_matmul(engine,
                                                       stream,
                                                       dev_id,
                                                       gemm1_a,
                                                       gemm1_a_scales,
                                                       w13,
                                                       w13_scales,
                                                       gemm1_output,
                                                       onednn_grouped_offsets.value(),
                                                       num_moe_inputs,
                                                       hidden_size,
                                                       2 * inter_size,
                                                       num_experts,
                                                       dnnl::memory::format_tag::abc,
                                                       false);
      const auto activation_quant_start = std::chrono::steady_clock::now();
      torch::Tensor gemm2_a_mut = gemm2_a;
      torch::Tensor gemm2_a_scales_mut = gemm2_a_scales;
      silu_and_mul_quant_int8_xpu_out(gemm1_output,
                                      gemm2_a_mut,
                                      gemm2_a_scales_mut);
      const auto activation_quant_end = std::chrono::steady_clock::now();
      auto gemm2_stats = execute_cached_grouped_matmul(engine,
                                                       stream,
                                                       dev_id,
                                                       gemm2_a,
                                                       gemm2_a_scales,
                                                       w2,
                                                       w2_scales,
                                                       gemm2_output,
                                                       onednn_grouped_offsets.value(),
                                                       num_moe_inputs,
                                                       inter_size,
                                                       hidden_size,
                                                       num_experts,
                                                       dnnl::memory::format_tag::abc,
                                                       gemm2_wait_after_execute != 0);
      const auto middle_end = std::chrono::steady_clock::now();
      gemm1_cache_hit = gemm1_stats.cache_hit;
      gemm1_construct_us = gemm1_stats.construct_us;
      gemm1_execute_us = gemm1_stats.execute_wait_us;
      gemm2_cache_hit = gemm2_stats.cache_hit;
      gemm2_construct_us = gemm2_stats.construct_us;
      gemm2_execute_us = gemm2_stats.execute_wait_us;
      middle_activation_quant_us =
          std::chrono::duration_cast<std::chrono::microseconds>(
              activation_quant_end - activation_quant_start).count();
      middle_wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
          middle_end - middle_start).count();
      exec_stats.construct_us = gemm1_stats.construct_us + gemm2_stats.construct_us;
      exec_stats.execute_wait_us = middle_wall_us;
      both_wall_us = middle_wall_us;
    } else {
      TORCH_CHECK(false, "unknown oneDNN sidecar execute mode: ", execute_mode);
    }
    execute_ok = 1;
    execute_construct_us = exec_stats.construct_us;
    execute_wait_us = exec_stats.execute_wait_us;
  }

  if (return_existing_output) {
    return gemm2_output;
  }

  auto stats = torch::empty({40}, torch::dtype(torch::kInt64));
  auto* out = stats.data_ptr<int64_t>();
  out[0] = 1;
  out[1] = device.index();
  out[2] = layer_index;
  out[3] = num_rows;
  out[4] = topk;
  out[5] = num_moe_inputs;
  out[6] = hidden_size;
  out[7] = inter_size;
  out[8] = num_experts;
  out[9] = 2 * inter_size;
  out[10] = hidden_size;
  out[11] = static_cast<int64_t>(dry_create_descriptors);
  out[12] = descriptor_create_ok;
  out[13] = static_cast<int64_t>(onednn_grouped_offsets.has_value());
  out[14] = handle_wrap_ok;
  out[15] = static_cast<int64_t>(w13.stride(0));
  out[16] = static_cast<int64_t>(w13.stride(1));
  out[17] = static_cast<int64_t>(w13.stride(2));
  out[18] = static_cast<int64_t>(w2.stride(0));
  out[19] = static_cast<int64_t>(w2.stride(1));
  out[20] = requested_execute_mode;
  out[21] = execute_ok;
  out[22] = execute_construct_us;
  out[23] = execute_wait_us;
  out[24] = gemm1_cache_hit;
  out[25] = gemm1_construct_us;
  out[26] = gemm1_execute_us;
  out[27] = gemm2_cache_hit;
  out[28] = gemm2_construct_us;
  out[29] = gemm2_execute_us;
  out[30] = both_wall_us;
  out[31] = sidecar_matmul_cache_size();
  out[32] = gemm1_wait_after_execute;
  out[33] = gemm2_wait_after_execute;
  out[34] = cached_execution_path;
  out[35] = middle_activation_quant_us;
  out[36] = middle_wall_us;
  out[37] = 0;
  out[38] = 0;
  out[39] = 0;
  return stats;
}
