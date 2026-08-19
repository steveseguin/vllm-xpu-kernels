#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "utils.h"
#include "dispatch_utils.h"

#include "causal_conv1d.hpp"
#include "gated_delta_rule.hpp"
#include "spec_decode.hpp"
#ifdef VLLM_XPU_ENABLE_XE2
  #include "xe_2/chunk_causal_conv1d_xe2.hpp"
  #include "xe_2/chunk_gated_delta_rule_xe2.h"
#endif

namespace {

bool gdn_env_truthy(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr) {
    return false;
  }
  std::string value(raw);
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return value == "1" || value == "true" || value == "yes" || value == "on";
}

template <typename T>
void trace_conv_publish_once(
    sycl::queue& queue,
    const torch::Tensor& conv_state,
    const torch::Tensor& state_indices) {
  if (!gdn_env_truthy("VLLM_XPU_GDN_TRACE_CONV_PUBLISH_ONCE")) {
    return;
  }
  static std::once_flag trace_once;
  std::call_once(trace_once, [&] {
    TORCH_CHECK(state_indices.size(0) >= 1 && state_indices.size(1) >= 4);
    std::array<int, 4> slots{};
    const auto* state_ptr = reinterpret_cast<const int*>(state_indices.data_ptr());
    for (int col = 0; col < 4; ++col) {
      queue
          .memcpy(
              &slots[col],
              state_ptr + col * state_indices.stride(1),
              sizeof(int))
          .wait_and_throw();
    }

    const auto* conv_ptr = reinterpret_cast<const T*>(conv_state.data_ptr());
    for (int col = 0; col < 4; ++col) {
      std::array<T, 3> history{};
      for (int pos = 0; pos < 3; ++pos) {
        queue
            .memcpy(
                &history[pos],
                conv_ptr + static_cast<int64_t>(slots[col]) *
                               conv_state.stride(0) +
                    static_cast<int64_t>(pos) * conv_state.stride(1),
                sizeof(T))
            .wait_and_throw();
      }
      TORCH_WARN(
          "VLLM_XPU_GDN_TRACE_CONV_PUBLISH_ONCE col=",
          col,
          " slot=",
          slots[col],
          " channel0_history=[",
          static_cast<float>(history[0]),
          ",",
          static_cast<float>(history[1]),
          ",",
          static_cast<float>(history[2]),
          "]");
    }
  });
}

struct GdnSpecDecodeScratch {
  const void* owner_key{nullptr};
  c10::Device device{c10::DeviceType::CPU};
  at::ScalarType dtype{at::kFloat};
  int64_t num_spec_decodes{0};
  int64_t total_spec_tokens{0};
  int64_t conv_history_len{0};
  int64_t conv_dim{0};
  int64_t qkvz_dim{0};
  int64_t ba_dim{0};
  int64_t local_num_k_heads{0};
  int64_t local_num_v_heads{0};
  int64_t head_k_dim{0};
  int64_t head_v_dim{0};

  torch::Tensor accepted_state_indices;
  torch::Tensor running_state_indices;
  torch::Tensor base_conv_state;
  torch::Tensor compact_qkvz;
  torch::Tensor compact_ba;
  torch::Tensor compact_z;
  torch::Tensor has_initial_state;
  torch::Tensor q;
  torch::Tensor k;
  torch::Tensor v;
  torch::Tensor b;
  torch::Tensor a;
  torch::Tensor exact_core;
  torch::Tensor exact_query_start_loc;

  bool matches(
      const void* candidate_owner_key,
      const c10::Device& candidate_device,
      const at::ScalarType candidate_dtype,
      const int64_t candidate_num_spec_decodes,
      const int64_t candidate_total_spec_tokens,
      const int64_t candidate_conv_history_len,
      const int64_t candidate_conv_dim,
      const int64_t candidate_qkvz_dim,
      const int64_t candidate_ba_dim,
      const int64_t candidate_local_num_k_heads,
      const int64_t candidate_local_num_v_heads,
      const int64_t candidate_head_k_dim,
      const int64_t candidate_head_v_dim) const {
    return owner_key == candidate_owner_key && device == candidate_device &&
           dtype == candidate_dtype &&
           num_spec_decodes == candidate_num_spec_decodes &&
           total_spec_tokens == candidate_total_spec_tokens &&
           conv_history_len == candidate_conv_history_len &&
           conv_dim == candidate_conv_dim && qkvz_dim == candidate_qkvz_dim &&
           ba_dim == candidate_ba_dim &&
           local_num_k_heads == candidate_local_num_k_heads &&
           local_num_v_heads == candidate_local_num_v_heads &&
           head_k_dim == candidate_head_k_dim &&
           head_v_dim == candidate_head_v_dim;
  }
};

GdnSpecDecodeScratch& get_gdn_spec_decode_scratch(
    const void* owner_key,
    const c10::Device& device,
    const at::ScalarType dtype,
    const int64_t num_spec_decodes,
    const int64_t total_spec_tokens,
    const int64_t conv_history_len,
    const int64_t conv_dim,
    const int64_t qkvz_dim,
    const int64_t ba_dim,
    const int64_t local_num_k_heads,
    const int64_t local_num_v_heads,
    const int64_t head_k_dim,
    const int64_t head_v_dim) {
  // Process-lifetime ownership deliberately avoids freeing XPU tensors after
  // the Level Zero runtime has begun static teardown.
  static auto* mutex = new std::mutex();
  static auto* cache =
      new std::vector<std::unique_ptr<GdnSpecDecodeScratch>>();
  std::lock_guard<std::mutex> lock(*mutex);
  for (const auto& entry : *cache) {
    if (entry->matches(
            owner_key,
            device,
            dtype,
            num_spec_decodes,
            total_spec_tokens,
            conv_history_len,
            conv_dim,
            qkvz_dim,
            ba_dim,
            local_num_k_heads,
            local_num_v_heads,
            head_k_dim,
            head_v_dim)) {
      return *entry;
    }
  }

  auto options = torch::dtype(dtype).device(device).requires_grad(false);
  auto int_options =
      torch::dtype(at::kInt).device(device).requires_grad(false);
  auto bool_options =
      torch::dtype(at::kBool).device(device).requires_grad(false);
  auto entry = std::make_unique<GdnSpecDecodeScratch>();
  entry->owner_key = owner_key;
  entry->device = device;
  entry->dtype = dtype;
  entry->num_spec_decodes = num_spec_decodes;
  entry->total_spec_tokens = total_spec_tokens;
  entry->conv_history_len = conv_history_len;
  entry->conv_dim = conv_dim;
  entry->qkvz_dim = qkvz_dim;
  entry->ba_dim = ba_dim;
  entry->local_num_k_heads = local_num_k_heads;
  entry->local_num_v_heads = local_num_v_heads;
  entry->head_k_dim = head_k_dim;
  entry->head_v_dim = head_v_dim;
  // Zero-initialise every persistent scratch buffer. This scratch is cached
  // and reused across calls, so any element read before it is written returns
  // the previous call's residue, making results depend on request history. At
  // four verifier rows the whole region happened to be written; at five it is
  // not. Allocation happens once per shape, so the memset is not on the hot path.
  entry->accepted_state_indices = torch::zeros({num_spec_decodes}, int_options);
  entry->running_state_indices = torch::zeros({num_spec_decodes}, int_options);
  entry->base_conv_state =
      torch::zeros({num_spec_decodes, conv_history_len, conv_dim}, options);
  entry->compact_qkvz = torch::zeros({total_spec_tokens, qkvz_dim}, options);
  entry->compact_ba = torch::zeros({total_spec_tokens, ba_dim}, options);
  entry->compact_z = torch::zeros(
      {total_spec_tokens, local_num_v_heads, head_v_dim}, options);
  entry->has_initial_state = torch::ones({num_spec_decodes}, bool_options);
  entry->q = torch::zeros(
      {total_spec_tokens, local_num_k_heads, head_k_dim}, options);
  entry->k = torch::zeros_like(entry->q);
  entry->v = torch::zeros(
      {total_spec_tokens, local_num_v_heads, head_v_dim}, options);
  entry->b = torch::zeros({total_spec_tokens, local_num_v_heads}, options);
  entry->a = torch::zeros_like(entry->b);
  entry->exact_core = torch::zeros_like(entry->compact_z);
  entry->exact_query_start_loc = torch::arange(2, int_options);
  TORCH_WARN(
      "VLLM_XPU_GDN_SPEC_PERSISTENT_SCRATCH allocated on ",
      device,
      ": requests=",
      num_spec_decodes,
      ", owner=",
      owner_key,
      ", tokens=",
      total_spec_tokens,
      ", qkvz_dim=",
      qkvz_dim,
      ", ba_dim=",
      ba_dim);
  cache->push_back(std::move(entry));
  return *cache->back();
}

}  // namespace

void gdn_attention(
    torch::Tensor&
        core_attn_out,  // [total_seqlen, num_v_heads / tp_size, head_v_dim]
    torch::Tensor& z,   // [total_seqlen, num_v_heads / tp_size, head_v_dim]
    const torch::Tensor&
        projected_states_qkvz,  // [total_seqlen, num_k_heads / tp_size * (2 *
                                // head_k_dim + 2 * head_v_dim * num_v_heads /
                                // num_k_heads)]
    const torch::Tensor&
        projected_states_ba,  // [total_seqlen, num_k_heads / tp_size * (2 *
                              // num_v_heads / num_k_heads)]
    const int64_t num_k_heads,
    const int64_t num_v_heads,
    const int64_t head_k_dim,
    const int64_t head_v_dim,
    torch::Tensor&
        conv_state,  // [cache_batch_size, width - 1, num_k_heads / tp_size * (2
                     // * head_k_dim + head_v_dim * num_v_heads / num_k_heads)]
    torch::Tensor& ssm_state,  // [cache_batch_size, num_v_heads / tp_size,
                               // head_v_dim, head_k_dim]
    const torch::Tensor&
        conv_weights,  // [num_k_heads / tp_size * (2 * head_k_dim + head_v_dim
                       // * num_v_heads / num_k_heads), width]
    const std::optional<torch::Tensor>&
        conv_bias,  // [num_k_heads / tp_size * (2 * head_k_dim + head_v_dim *
                    // num_v_heads / num_k_heads)] or None
    const std::string& activation,
    const torch::Tensor& A_log,    // [num_v_heads / tp_size]
    const torch::Tensor& dt_bias,  // [num_v_heads / tp_size]
    const int64_t num_prefills,
    const int64_t num_decodes,
    const std::optional<torch::Tensor>&
        has_initial_state,                               // [batch_size] or None
    const torch::Tensor& non_spec_query_start_loc,       // [batch_size + 1]
    const torch::Tensor& non_spec_state_indices_tensor,  // [batch_size]
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const bool reorder_input) {
  TORCH_CHECK(
      core_attn_out.is_contiguous(), "core_attn_out must be contiguous");
  TORCH_CHECK(z.is_contiguous(), "z must be contiguous");
  TORCH_CHECK(
      projected_states_qkvz.is_contiguous(),
      "projected_states_qkvz must be contiguous");
  TORCH_CHECK(
      projected_states_ba.is_contiguous(),
      "projected_states_ba must be contiguous");
  TORCH_CHECK(
      conv_state[0].is_contiguous(),
      "conv_state of each batch must be contiguous");
  TORCH_CHECK(
      ssm_state[0].is_contiguous(),
      "ssm_state of each batch must be contiguous");
  TORCH_CHECK(conv_weights.is_contiguous(), "conv_weights must be contiguous");
  TORCH_CHECK(A_log.is_contiguous(), "A_log must be contiguous");
  TORCH_CHECK(dt_bias.is_contiguous(), "dt_bias must be contiguous");
  TORCH_CHECK(
      non_spec_query_start_loc.is_contiguous(),
      "non_spec_query_start_loc must be contiguous");
  TORCH_CHECK(
      non_spec_state_indices_tensor.is_contiguous(),
      "non_spec_state_indices_tensor must be contiguous");

  // check core_attn_out / z / projected_states_{qkvz,ba} shapes.
  // Callers running under torch.compile + cudagraph capture pad the leading
  // dim to the captured graph size while num_actual_tokens stays at the real
  // (unpadded) count, so accept size(0) >= num_actual_tokens and narrow to the
  // active prefix below.
  TORCH_CHECK(
      core_attn_out.size(0) >= num_actual_tokens,
      "core_attn_out.size(0) (",
      core_attn_out.size(0),
      ") must be >= num_actual_tokens (",
      num_actual_tokens,
      ")");
  TORCH_CHECK(core_attn_out.size(1) == num_v_heads / tp_size);
  TORCH_CHECK(core_attn_out.size(2) == head_v_dim);

  TORCH_CHECK(z.size(0) == core_attn_out.size(0));
  TORCH_CHECK(z.size(1) == core_attn_out.size(1));
  TORCH_CHECK(z.size(2) == core_attn_out.size(2));

  TORCH_CHECK(
      projected_states_qkvz.size(0) >= num_actual_tokens,
      "projected_states_qkvz.size(0) (",
      projected_states_qkvz.size(0),
      ") must be >= num_actual_tokens (",
      num_actual_tokens,
      ")");
  TORCH_CHECK(
      projected_states_qkvz.size(1) ==
      num_k_heads / tp_size *
          (2 * head_k_dim + 2 * head_v_dim * num_v_heads / num_k_heads));

  TORCH_CHECK(
      projected_states_ba.size(0) >= num_actual_tokens,
      "projected_states_ba.size(0) (",
      projected_states_ba.size(0),
      ") must be >= num_actual_tokens (",
      num_actual_tokens,
      ")");
  TORCH_CHECK(projected_states_ba.size(1) == 2 * num_v_heads / tp_size);

  // Narrowing dim 0 of a contiguous tensor yields a contiguous view that
  // shares storage with the original, so writes through core_attn_out_active
  // land in the caller's buffer at offsets [0, num_actual_tokens); padded
  // trailing slots are left untouched (matches the CUDA path in
  // gdn_linear_attn.py).
  auto core_attn_out_active = core_attn_out.narrow(0, 0, num_actual_tokens);
  auto z_active = z.narrow(0, 0, num_actual_tokens);
  auto projected_states_qkvz_active =
      projected_states_qkvz.narrow(0, 0, num_actual_tokens);
  auto projected_states_ba_active =
      projected_states_ba.narrow(0, 0, num_actual_tokens);

  auto& queue = vllm::xpu::vllmGetQueue();
  auto dtype = projected_states_qkvz.dtype();
  auto device = projected_states_qkvz.device();
  gdn::ActMode act_mode;

  if (activation == "silu") {
    act_mode = gdn::ActMode::silu;
  } else if (activation == "swish") {
    act_mode = gdn::ActMode::swish;
  } else {
    TORCH_CHECK(false);
  }
  const int pad_slot_id = -1;

#define NATIVE_LAUNCHER                                           \
  do {                                                            \
    torch::Tensor q = torch::empty(                               \
        {num_actual_tokens, num_k_heads / tp_size, head_k_dim},   \
        torch::dtype(dtype).device(device).requires_grad(false)); \
    torch::Tensor k = torch::empty(                               \
        {num_actual_tokens, num_k_heads / tp_size, head_k_dim},   \
        torch::dtype(dtype).device(device).requires_grad(false)); \
    torch::Tensor v = torch::empty(                               \
        {num_actual_tokens, num_v_heads / tp_size, head_v_dim},   \
        torch::dtype(dtype).device(device).requires_grad(false)); \
    torch::Tensor b = torch::empty(                               \
        {num_actual_tokens, num_v_heads / tp_size},               \
        torch::dtype(dtype).device(device).requires_grad(false)); \
    torch::Tensor a = torch::empty(                               \
        {num_actual_tokens, num_v_heads / tp_size},               \
        torch::dtype(dtype).device(device).requires_grad(false)); \
    gdn::causal_conv1d(                                           \
        queue,                                                    \
        q,                                                        \
        k,                                                        \
        v,                                                        \
        z_active,                                                 \
        b,                                                        \
        a,                                                        \
        projected_states_qkvz_active,                             \
        projected_states_ba_active,                               \
        conv_weights,                                             \
        conv_bias,                                                \
        conv_state,                                               \
        non_spec_query_start_loc,                                 \
        std::nullopt,                                             \
        non_spec_state_indices_tensor,                            \
        has_initial_state,                                        \
        std::nullopt,                                             \
        act_mode,                                                 \
        pad_slot_id,                                              \
        num_prefills,                                             \
        num_decodes,                                              \
        0,                                                        \
        reorder_input);                                           \
    gdn::gated_delta_rule(                                        \
        queue,                                                    \
        core_attn_out_active,                                     \
        q,                                                        \
        k,                                                        \
        v,                                                        \
        b,                                                        \
        a,                                                        \
        A_log,                                                    \
        dt_bias,                                                  \
        ssm_state,                                                \
        non_spec_query_start_loc,                                 \
        non_spec_state_indices_tensor,                            \
        has_initial_state,                                        \
        num_prefills,                                             \
        num_decodes);                                             \
  } while (0)

#ifdef VLLM_XPU_ENABLE_XE2
  if (num_prefills > 0) {
    int batch_size = non_spec_query_start_loc.size(0) - 1;
    int padding_size = batch_size * (gdn::chunk_size_xe2 - 1);

    torch::Tensor q = torch::zeros(
        {num_actual_tokens + padding_size, num_k_heads / tp_size, head_k_dim},
        torch::dtype(dtype).device(device).requires_grad(false));
    torch::Tensor k = torch::zeros(
        {num_actual_tokens + padding_size, num_k_heads / tp_size, head_k_dim},
        torch::dtype(dtype).device(device).requires_grad(false));
    torch::Tensor v = torch::zeros(
        {num_actual_tokens + padding_size, num_v_heads / tp_size, head_v_dim},
        torch::dtype(dtype).device(device).requires_grad(false));
    torch::Tensor b = torch::zeros(
        {num_v_heads / tp_size, num_actual_tokens + padding_size},
        torch::dtype(torch::kFloat32).device(device).requires_grad(false));
    torch::Tensor a = torch::zeros(
        {num_v_heads / tp_size, num_actual_tokens + padding_size},
        torch::dtype(torch::kFloat32).device(device).requires_grad(false));

    gdn::chunk_causal_conv1d_xe2(
        queue,
        q,
        k,
        v,
        z_active,
        b,
        a,
        projected_states_qkvz_active,
        projected_states_ba_active,
        conv_weights,
        conv_bias,
        conv_state,
        non_spec_query_start_loc,
        non_spec_state_indices_tensor,
        has_initial_state,
        act_mode,
        pad_slot_id,
        num_prefills,
        num_decodes,
        reorder_input);

    chunk_gated_delta_rule_xe2(
        queue,
        core_attn_out_active,
        q,
        k,
        v,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        non_spec_query_start_loc,
        non_spec_state_indices_tensor,
        has_initial_state,
        num_prefills,
        num_decodes);
  } else {
    NATIVE_LAUNCHER;
  }
#else
  NATIVE_LAUNCHER;
#endif
#undef NATIVE_LAUNCHER
}

namespace {

void gdn_attention_indexed_decode_impl(
    torch::Tensor&
        core_attn_out,  // [total_seqlen, num_v_heads / tp_size, head_v_dim]
    torch::Tensor& z,   // [total_seqlen, num_v_heads / tp_size, head_v_dim]
    const torch::Tensor&
        projected_states_qkvz,  // [total_seqlen, num_k_heads / tp_size * (2 *
                                // head_k_dim + 2 * head_v_dim * num_v_heads /
                                // num_k_heads)]
    const torch::Tensor&
        projected_states_ba,  // [total_seqlen, num_k_heads / tp_size * (2 *
                              // num_v_heads / num_k_heads)]
    const int64_t num_k_heads,
    const int64_t num_v_heads,
    const int64_t head_k_dim,
    const int64_t head_v_dim,
    torch::Tensor& conv_state,
    torch::Tensor& ssm_state,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    const std::string& activation,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& token_indices,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& source_state_indices,
    const int64_t num_decodes,
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const bool reorder_input,
    const bool loop_rows) {
  if (num_decodes == 0 || token_indices.numel() == 0) {
    return;
  }

  TORCH_CHECK(
      core_attn_out.is_contiguous(), "core_attn_out must be contiguous");
  TORCH_CHECK(z.is_contiguous(), "z must be contiguous");
  TORCH_CHECK(
      projected_states_qkvz.is_contiguous(),
      "projected_states_qkvz must be contiguous");
  TORCH_CHECK(
      projected_states_ba.is_contiguous(),
      "projected_states_ba must be contiguous");
  TORCH_CHECK(
      conv_state[0].is_contiguous(),
      "conv_state of each batch must be contiguous");
  TORCH_CHECK(
      ssm_state[0].is_contiguous(),
      "ssm_state of each batch must be contiguous");
  TORCH_CHECK(conv_weights.is_contiguous(), "conv_weights must be contiguous");
  TORCH_CHECK(A_log.is_contiguous(), "A_log must be contiguous");
  TORCH_CHECK(dt_bias.is_contiguous(), "dt_bias must be contiguous");
  TORCH_CHECK(token_indices.is_contiguous(), "token_indices must be contiguous");
  TORCH_CHECK(state_indices.is_contiguous(), "state_indices must be contiguous");
  TORCH_CHECK(token_indices.scalar_type() == at::kInt);
  TORCH_CHECK(state_indices.scalar_type() == at::kInt);
  TORCH_CHECK(token_indices.size(0) >= num_decodes);
  TORCH_CHECK(state_indices.size(0) >= num_decodes);
  if (source_state_indices.has_value()) {
    TORCH_CHECK(source_state_indices->is_contiguous());
    TORCH_CHECK(source_state_indices->scalar_type() == at::kInt);
    TORCH_CHECK(source_state_indices->size(0) >= num_decodes);
  }

  TORCH_CHECK(core_attn_out.size(0) >= num_actual_tokens);
  TORCH_CHECK(core_attn_out.size(1) == num_v_heads / tp_size);
  TORCH_CHECK(core_attn_out.size(2) == head_v_dim);
  TORCH_CHECK(z.size(0) == core_attn_out.size(0));
  TORCH_CHECK(z.size(1) == core_attn_out.size(1));
  TORCH_CHECK(z.size(2) == core_attn_out.size(2));
  TORCH_CHECK(projected_states_qkvz.size(0) >= num_actual_tokens);
  TORCH_CHECK(projected_states_ba.size(0) >= num_actual_tokens);
  TORCH_CHECK(
      A_log.scalar_type() == at::kFloat,
      "A_log dtype must be float32, but got ",
      A_log.scalar_type());
  TORCH_CHECK(
      dt_bias.scalar_type() == projected_states_qkvz.scalar_type(),
      "dt_bias dtype must match projected_states_qkvz dtype");

  const int64_t local_num_k_heads = num_k_heads / tp_size;
  const int64_t local_num_v_heads = num_v_heads / tp_size;
  TORCH_CHECK(num_v_heads % num_k_heads == 0);
  TORCH_CHECK(
      projected_states_qkvz.size(1) ==
      local_num_k_heads *
          (2 * head_k_dim + 2 * head_v_dim * num_v_heads / num_k_heads));
  TORCH_CHECK(projected_states_ba.size(1) == 2 * local_num_v_heads);
  TORCH_CHECK(
      conv_weights.size(0) ==
      local_num_k_heads *
          (2 * head_k_dim + head_v_dim * num_v_heads / num_k_heads));
  TORCH_CHECK(conv_state.size(1) >= conv_weights.size(1) - 1);
  TORCH_CHECK(conv_state.size(2) == conv_weights.size(0));
  TORCH_CHECK(ssm_state.size(1) == local_num_v_heads);
  TORCH_CHECK(ssm_state.size(2) == head_v_dim);
  TORCH_CHECK(ssm_state.size(3) == head_k_dim);
  TORCH_CHECK(head_k_dim % 32 == 0);

  auto& queue = vllm::xpu::vllmGetQueue();
  auto dtype = projected_states_qkvz.dtype();
  auto device = projected_states_qkvz.device();
  gdn::ActMode act_mode;

  if (activation == "silu") {
    act_mode = gdn::ActMode::silu;
  } else if (activation == "swish") {
    act_mode = gdn::ActMode::swish;
  } else {
    TORCH_CHECK(false, "Unsupported GDN activation: ", activation);
  }

  torch::Tensor q = torch::empty(
      {num_decodes, local_num_k_heads, head_k_dim},
      torch::dtype(dtype).device(device).requires_grad(false));
  torch::Tensor k = torch::empty(
      {num_decodes, local_num_k_heads, head_k_dim},
      torch::dtype(dtype).device(device).requires_grad(false));
  torch::Tensor v = torch::empty(
      {num_decodes, local_num_v_heads, head_v_dim},
      torch::dtype(dtype).device(device).requires_grad(false));
  torch::Tensor b = torch::empty(
      {num_decodes, local_num_v_heads},
      torch::dtype(dtype).device(device).requires_grad(false));
  torch::Tensor a = torch::empty(
      {num_decodes, local_num_v_heads},
      torch::dtype(dtype).device(device).requires_grad(false));

#define INDEXED_LAUNCHER(scalar_t, loop_rows_value)                     \
  do {                                                                  \
    gdn::spec_decode::causal_conv1d_indexed_decode<                     \
        scalar_t, loop_rows_value>(                                     \
        queue,                                                          \
        q,                                                              \
        k,                                                              \
        v,                                                              \
        z,                                                              \
        b,                                                              \
        a,                                                              \
        projected_states_qkvz,                                          \
        projected_states_ba,                                            \
        conv_weights,                                                   \
        conv_bias,                                                      \
        conv_state,                                                     \
        token_indices,                                                  \
        state_indices,                                                  \
        source_state_indices,                                           \
        act_mode,                                                       \
        num_decodes,                                                    \
        num_actual_tokens,                                              \
        reorder_input);                                                 \
    gdn::spec_decode::gated_delta_rule_indexed_decode<                  \
        scalar_t, loop_rows_value>(                                     \
        queue,                                                          \
        core_attn_out,                                                  \
        q,                                                              \
        k,                                                              \
        v,                                                              \
        b,                                                              \
        a,                                                              \
        A_log,                                                          \
        dt_bias,                                                        \
        ssm_state,                                                      \
        token_indices,                                                  \
        state_indices,                                                  \
        source_state_indices,                                           \
        num_decodes,                                                    \
        num_actual_tokens);                                             \
  } while (0)

  if (dtype == at::kBFloat16) {
    using scalar_t = sycl::ext::oneapi::bfloat16;
    if (loop_rows) {
      INDEXED_LAUNCHER(scalar_t, true);
    } else {
      INDEXED_LAUNCHER(scalar_t, false);
    }
  } else if (dtype == at::kHalf) {
    using scalar_t = sycl::half;
    if (loop_rows) {
      INDEXED_LAUNCHER(scalar_t, true);
    } else {
      INDEXED_LAUNCHER(scalar_t, false);
    }
  } else {
    using scalar_t = float;
    if (loop_rows) {
      INDEXED_LAUNCHER(scalar_t, true);
    } else {
      INDEXED_LAUNCHER(scalar_t, false);
    }
  }
#undef INDEXED_LAUNCHER
}

}  // namespace

void gdn_attention_indexed_decode(
    torch::Tensor& core_attn_out,
    torch::Tensor& z,
    const torch::Tensor& projected_states_qkvz,
    const torch::Tensor& projected_states_ba,
    const int64_t num_k_heads,
    const int64_t num_v_heads,
    const int64_t head_k_dim,
    const int64_t head_v_dim,
    torch::Tensor& conv_state,
    torch::Tensor& ssm_state,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    const std::string& activation,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& token_indices,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& source_state_indices,
    const int64_t num_decodes,
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const bool reorder_input) {
  gdn_attention_indexed_decode_impl(
      core_attn_out,
      z,
      projected_states_qkvz,
      projected_states_ba,
      num_k_heads,
      num_v_heads,
      head_k_dim,
      head_v_dim,
      conv_state,
      ssm_state,
      conv_weights,
      conv_bias,
      activation,
      A_log,
      dt_bias,
      token_indices,
      state_indices,
      source_state_indices,
      num_decodes,
      num_actual_tokens,
      tp_size,
      reorder_input,
      false);
}

void gdn_attention_tree_indexed_decode(
    torch::Tensor& core_attn_out,
    torch::Tensor& z,
    const torch::Tensor& projected_states_qkvz,
    const torch::Tensor& projected_states_ba,
    const int64_t num_k_heads,
    const int64_t num_v_heads,
    const int64_t head_k_dim,
    const int64_t head_v_dim,
    torch::Tensor& conv_state,
    torch::Tensor& ssm_state,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    const std::string& activation,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& token_indices,
    const torch::Tensor& state_indices,
    const torch::Tensor& source_state_indices,
    const int64_t num_decodes,
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const bool reorder_input) {
  gdn_attention_indexed_decode_impl(
      core_attn_out,
      z,
      projected_states_qkvz,
      projected_states_ba,
      num_k_heads,
      num_v_heads,
      head_k_dim,
      head_v_dim,
      conv_state,
      ssm_state,
      conv_weights,
      conv_bias,
      activation,
      A_log,
      dt_bias,
      token_indices,
      state_indices,
      source_state_indices,
      num_decodes,
      num_actual_tokens,
      tp_size,
      reorder_input,
      true);
}

void gdn_attention_spec_decode(
    torch::Tensor&
        core_attn_out,  // [total_seqlen, num_v_heads / tp_size, head_v_dim]
    torch::Tensor& z,   // [total_seqlen, num_v_heads / tp_size, head_v_dim]
    const torch::Tensor&
        projected_states_qkvz,  // [total_seqlen, num_k_heads / tp_size * (2 *
                                // head_k_dim + 2 * head_v_dim * num_v_heads /
                                // num_k_heads)]
    const torch::Tensor&
        projected_states_ba,  // [total_seqlen, num_k_heads / tp_size * (2 *
                              // num_v_heads / num_k_heads)]
    const int64_t num_k_heads,
    const int64_t num_v_heads,
    const int64_t head_k_dim,
    const int64_t head_v_dim,
    torch::Tensor&
        conv_state,  // [cache_batch_size, width - 1, num_k_heads / tp_size * (2
                     // * head_k_dim + head_v_dim * num_v_heads / num_k_heads)]
    torch::Tensor& ssm_state,  // [cache_batch_size, num_v_heads / tp_size,
                               // head_v_dim, head_k_dim]
    const torch::Tensor&
        conv_weights,  // [num_k_heads / tp_size * (2 * head_k_dim + head_v_dim
                       // * num_v_heads / num_k_heads), width]
    const std::optional<torch::Tensor>&
        conv_bias,  // [num_k_heads / tp_size * (2 * head_k_dim + head_v_dim *
                    // num_v_heads / num_k_heads)] or None
    const std::string& activation,
    const torch::Tensor& A_log,    // [num_v_heads / tp_size]
    const torch::Tensor& dt_bias,  // [num_v_heads / tp_size]
    const torch::Tensor& spec_query_start_loc,       // [num_spec_decodes + 1]
    const torch::Tensor& spec_state_indices_tensor,  // [batch, num_spec + 1]
    const torch::Tensor& spec_token_indices,         // [num_spec_tokens]
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int64_t num_spec_decodes,
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const bool reorder_input) {
  if (num_spec_decodes == 0 || spec_token_indices.numel() == 0) {
    return;
  }

  TORCH_CHECK(
      core_attn_out.is_contiguous(), "core_attn_out must be contiguous");
  TORCH_CHECK(z.is_contiguous(), "z must be contiguous");
  TORCH_CHECK(
      projected_states_qkvz.is_contiguous(),
      "projected_states_qkvz must be contiguous");
  TORCH_CHECK(
      projected_states_ba.is_contiguous(),
      "projected_states_ba must be contiguous");
  TORCH_CHECK(
      conv_state[0].is_contiguous(),
      "conv_state of each batch must be contiguous");
  TORCH_CHECK(
      ssm_state[0].is_contiguous(),
      "ssm_state of each batch must be contiguous");
  TORCH_CHECK(conv_weights.is_contiguous(), "conv_weights must be contiguous");
  TORCH_CHECK(A_log.is_contiguous(), "A_log must be contiguous");
  TORCH_CHECK(dt_bias.is_contiguous(), "dt_bias must be contiguous");
  TORCH_CHECK(
      spec_query_start_loc.is_contiguous(),
      "spec_query_start_loc must be contiguous");
  TORCH_CHECK(
      spec_state_indices_tensor.is_contiguous(),
      "spec_state_indices_tensor must be contiguous");
  TORCH_CHECK(
      spec_token_indices.is_contiguous(),
      "spec_token_indices must be contiguous");
  if (num_accepted_tokens.has_value()) {
    TORCH_CHECK(
        num_accepted_tokens->is_contiguous(),
        "num_accepted_tokens must be contiguous");
    TORCH_CHECK(
        num_accepted_tokens->scalar_type() == at::kInt,
        "num_accepted_tokens must be int32");
    TORCH_CHECK(
        num_accepted_tokens->size(0) >= num_spec_decodes,
        "num_accepted_tokens must have at least num_spec_decodes entries");
  }

  TORCH_CHECK(
      core_attn_out.size(0) >= num_actual_tokens,
      "core_attn_out.size(0) must be >= num_actual_tokens");
  TORCH_CHECK(core_attn_out.size(1) == num_v_heads / tp_size);
  TORCH_CHECK(core_attn_out.size(2) == head_v_dim);
  TORCH_CHECK(z.size(0) == core_attn_out.size(0));
  TORCH_CHECK(z.size(1) == core_attn_out.size(1));
  TORCH_CHECK(z.size(2) == core_attn_out.size(2));
  TORCH_CHECK(projected_states_qkvz.size(0) >= num_actual_tokens);
  TORCH_CHECK(projected_states_ba.size(0) >= num_actual_tokens);
  TORCH_CHECK(spec_query_start_loc.size(0) >= num_spec_decodes + 1);
  TORCH_CHECK(spec_state_indices_tensor.size(0) >= num_spec_decodes);
  TORCH_CHECK(spec_state_indices_tensor.size(1) > 0);
  TORCH_CHECK(spec_token_indices.scalar_type() == at::kInt);
  TORCH_CHECK(spec_query_start_loc.scalar_type() == at::kInt);
  TORCH_CHECK(spec_state_indices_tensor.scalar_type() == at::kInt);
  TORCH_CHECK(
      A_log.scalar_type() == at::kFloat,
      "A_log dtype must be float32, but got ",
      A_log.scalar_type());
  TORCH_CHECK(
      dt_bias.scalar_type() == projected_states_qkvz.scalar_type(),
      "dt_bias dtype must match projected_states_qkvz dtype");

  const int64_t local_num_k_heads = num_k_heads / tp_size;
  const int64_t local_num_v_heads = num_v_heads / tp_size;
  TORCH_CHECK(num_v_heads % num_k_heads == 0);
  TORCH_CHECK(
      projected_states_qkvz.size(1) ==
      local_num_k_heads *
          (2 * head_k_dim + 2 * head_v_dim * num_v_heads / num_k_heads));
  TORCH_CHECK(
      projected_states_ba.size(1) == 2 * local_num_v_heads);
  TORCH_CHECK(
      conv_weights.size(0) ==
      local_num_k_heads *
          (2 * head_k_dim + head_v_dim * num_v_heads / num_k_heads));
  TORCH_CHECK(
      conv_state.size(1) >= conv_weights.size(1) - 1,
      "conv_state state length must be >= conv kernel history length");
  TORCH_CHECK(conv_state.size(2) == conv_weights.size(0));
  TORCH_CHECK(ssm_state.size(1) == local_num_v_heads);
  TORCH_CHECK(ssm_state.size(2) == head_v_dim);
  TORCH_CHECK(ssm_state.size(3) == head_k_dim);
  TORCH_CHECK(head_k_dim % 32 == 0);

  auto& queue = vllm::xpu::vllmGetQueue();
  auto dtype = projected_states_qkvz.scalar_type();
  auto device = projected_states_qkvz.device();
  gdn::ActMode act_mode;

  if (activation == "silu") {
    act_mode = gdn::ActMode::silu;
  } else if (activation == "swish") {
    act_mode = gdn::ActMode::swish;
  } else {
    TORCH_CHECK(false, "Unsupported GDN activation: ", activation);
  }

  const int64_t total_spec_tokens = spec_token_indices.numel();
  const int64_t conv_history_len = conv_weights.size(1) - 1;
  const bool native_spec_prefix_base_state =
      gdn_env_truthy("VLLM_XPU_GDN_NATIVE_SPEC_PREFIX_BASE_STATE");
  const bool native_spec_recurrent_serial_exact =
      gdn_env_truthy("VLLM_XPU_GDN_NATIVE_SPEC_RECURRENT_SERIAL_EXACT");
  const bool native_spec_completion_barrier =
      gdn_env_truthy("VLLM_XPU_GDN_NATIVE_SPEC_COMPLETION_BARRIER");
  const bool persistent_scratch =
      gdn_env_truthy("VLLM_XPU_GDN_SPEC_PERSISTENT_SCRATCH");
  if (native_spec_recurrent_serial_exact) {
    TORCH_CHECK(
        persistent_scratch,
        "VLLM_XPU_GDN_NATIVE_SPEC_RECURRENT_SERIAL_EXACT requires "
        "VLLM_XPU_GDN_SPEC_PERSISTENT_SCRATCH=1");
    TORCH_CHECK(
        num_spec_decodes == 1 && total_spec_tokens == 4 &&
            spec_state_indices_tensor.size(1) ==
                (native_spec_prefix_base_state ? 5 : 4),
        "exact recurrent proof requires one request with four verifier rows "
        "and one state column per row, plus the optional prefix-base column");
    TORCH_CHECK(
        queue.has_property<sycl::property::queue::in_order>(),
        "exact recurrent proof requires an in-order XPU queue");
    static std::once_flag exact_recurrent_marker_once;
    std::call_once(exact_recurrent_marker_once, [] {
      TORCH_WARN(
          "VLLM_XPU_GDN_NATIVE_SPEC_RECURRENT_SERIAL_EXACT reached");
    });
  }
  torch::Tensor accepted_state_indices;
  torch::Tensor running_state_indices;
  torch::Tensor base_conv_state;
  torch::Tensor compact_qkvz;
  torch::Tensor compact_ba;
  torch::Tensor compact_z;
  torch::Tensor has_initial_state;
  torch::Tensor q;
  torch::Tensor k;
  torch::Tensor v;
  torch::Tensor b;
  torch::Tensor a;
  torch::Tensor exact_core;
  torch::Tensor exact_query_start_loc;
  if (persistent_scratch) {
    auto& scratch = get_gdn_spec_decode_scratch(
        conv_weights.data_ptr(),
        device,
        dtype,
        num_spec_decodes,
        total_spec_tokens,
        conv_history_len,
        conv_weights.size(0),
        projected_states_qkvz.size(1),
        projected_states_ba.size(1),
        local_num_k_heads,
        local_num_v_heads,
        head_k_dim,
        head_v_dim);
    accepted_state_indices = scratch.accepted_state_indices;
    running_state_indices = scratch.running_state_indices;
    base_conv_state = scratch.base_conv_state;
    compact_qkvz = scratch.compact_qkvz;
    compact_ba = scratch.compact_ba;
    compact_z = scratch.compact_z;
    has_initial_state = scratch.has_initial_state;
    q = scratch.q;
    k = scratch.k;
    v = scratch.v;
    b = scratch.b;
    a = scratch.a;
    exact_core = scratch.exact_core;
    exact_query_start_loc = scratch.exact_query_start_loc;
  } else {
    auto options = torch::dtype(dtype).device(device).requires_grad(false);
    accepted_state_indices = torch::empty(
        {num_spec_decodes},
        torch::dtype(at::kInt).device(device).requires_grad(false));
    running_state_indices = torch::empty(
        {num_spec_decodes},
        torch::dtype(at::kInt).device(device).requires_grad(false));
    base_conv_state = torch::empty(
        {num_spec_decodes, conv_history_len, conv_weights.size(0)}, options);
    compact_qkvz =
        torch::empty({total_spec_tokens, projected_states_qkvz.size(1)}, options);
    compact_ba =
        torch::empty({total_spec_tokens, projected_states_ba.size(1)}, options);
    compact_z = torch::empty(
        {total_spec_tokens, local_num_v_heads, head_v_dim}, options);
    has_initial_state = torch::ones(
        {num_spec_decodes},
        torch::dtype(at::kBool).device(device).requires_grad(false));
    q = torch::empty(
        {total_spec_tokens, local_num_k_heads, head_k_dim}, options);
    k = torch::empty_like(q);
    v = torch::empty(
        {total_spec_tokens, local_num_v_heads, head_v_dim}, options);
    b = torch::empty({total_spec_tokens, local_num_v_heads}, options);
    a = torch::empty_like(b);
  }

#define SPEC_LAUNCHER(scalar_t)                                           \
  do {                                                                    \
    gdn::spec_decode::select_accepted_state_indices(                      \
        queue,                                                            \
        accepted_state_indices,                                           \
        spec_state_indices_tensor,                                        \
        num_accepted_tokens,                                              \
        num_spec_decodes,                                                 \
        native_spec_prefix_base_state);                                   \
    if (native_spec_recurrent_serial_exact) {                             \
      /* Exact mode is hard-gated to one request.  A one-element column   \
       * view is already the cache-index vector expected by the ordinary  \
       * recurrent kernel, so avoid a device select kernel here. */       \
      running_state_indices =                                             \
          spec_state_indices_tensor                                      \
              .narrow(0, 0, num_spec_decodes)                            \
              .select(1, 0);                                             \
    } else {                                                              \
      gdn::spec_decode::select_state_column(                              \
          queue,                                                          \
          running_state_indices,                                         \
          spec_state_indices_tensor,                                     \
          0,                                                              \
          num_spec_decodes);                                              \
    }                                                                     \
    gdn::spec_decode::copy_conv_base_from_indices<scalar_t>(              \
        queue,                                                            \
        base_conv_state,                                                  \
        conv_state,                                                       \
        accepted_state_indices,                                           \
        std::nullopt);                                                    \
    gdn::spec_decode::copy_conv_rows_to_indices<scalar_t>(                \
        queue,                                                            \
        conv_state,                                                       \
        base_conv_state,                                                  \
        running_state_indices);                                           \
    gdn::spec_decode::copy_ssm_rows_dispatch(                             \
        queue, ssm_state, running_state_indices, accepted_state_indices);  \
    gdn::spec_decode::gather_inputs<scalar_t>(                            \
        queue,                                                            \
        compact_qkvz,                                                     \
        compact_ba,                                                       \
        projected_states_qkvz,                                            \
        projected_states_ba,                                              \
        spec_token_indices,                                               \
        num_actual_tokens);                                               \
    gdn::causal_conv1d(                                                   \
        queue,                                                            \
        q,                                                                \
        k,                                                                \
        v,                                                                \
        compact_z,                                                        \
        b,                                                                \
        a,                                                                \
        compact_qkvz,                                                     \
        compact_ba,                                                       \
        conv_weights,                                                     \
        conv_bias,                                                        \
        conv_state,                                                       \
        spec_query_start_loc,                                             \
        std::nullopt,                                                     \
        running_state_indices,                                            \
        has_initial_state,                                                \
        std::nullopt,                                                     \
        act_mode,                                                         \
        -1,                                                               \
        num_spec_decodes,                                                 \
        0,                                                                \
        0,                                                                \
        reorder_input);                                                   \
    gdn::spec_decode::scatter_z<scalar_t>(                                \
        queue, z, compact_z, spec_token_indices, num_actual_tokens);       \
    if (native_spec_recurrent_serial_exact) {                             \
      if (native_spec_prefix_base_state) {                                \
        gdn::spec_decode::store_conv_states_exact<scalar_t>(              \
            queue,                                                        \
            conv_state,                                                   \
            base_conv_state,                                              \
            projected_states_qkvz,                                        \
            spec_token_indices,                                           \
            spec_query_start_loc,                                         \
            spec_state_indices_tensor,                                    \
            num_spec_decodes,                                             \
            spec_state_indices_tensor.size(1),                            \
            num_actual_tokens,                                            \
            local_num_k_heads,                                            \
            head_k_dim,                                                   \
            local_num_v_heads,                                            \
            head_v_dim,                                                   \
            reorder_input,                                                \
            true);                                                        \
      } else {                                                            \
        /* The token-indexed publisher is the proven non-prefix path when  \
         * the physical convolution cache includes speculative padding. */ \
        gdn::spec_decode::store_conv_states<scalar_t>(                    \
            queue,                                                        \
            conv_state,                                                   \
            base_conv_state,                                              \
            projected_states_qkvz,                                        \
            spec_token_indices,                                           \
            spec_query_start_loc,                                         \
            spec_state_indices_tensor,                                    \
            num_spec_decodes,                                             \
            num_actual_tokens,                                            \
            local_num_k_heads,                                            \
            head_k_dim,                                                   \
            local_num_v_heads,                                            \
            head_v_dim,                                                   \
            reorder_input);                                               \
      }                                                                   \
      trace_conv_publish_once<scalar_t>(                                  \
          queue, conv_state, spec_state_indices_tensor);                  \
    } else {                                                              \
      gdn::spec_decode::store_conv_states_exact<scalar_t>(                \
          queue,                                                          \
          conv_state,                                                     \
          base_conv_state,                                                \
          projected_states_qkvz,                                          \
          spec_token_indices,                                             \
          spec_query_start_loc,                                           \
          spec_state_indices_tensor,                                      \
          num_spec_decodes,                                               \
          spec_state_indices_tensor.size(1),                              \
          num_actual_tokens,                                              \
          local_num_k_heads,                                              \
          head_k_dim,                                                     \
          local_num_v_heads,                                              \
          head_v_dim,                                                     \
          reorder_input,                                                  \
          native_spec_prefix_base_state);                                 \
    }                                                                     \
    if (native_spec_prefix_base_state) {                                  \
      gdn::spec_decode::copy_conv_rows_to_indices<scalar_t>(              \
          queue,                                                          \
          conv_state,                                                     \
          base_conv_state,                                                \
          running_state_indices);                                         \
    }                                                                     \
    if (native_spec_recurrent_serial_exact) {                             \
      const int64_t exact_state_offset =                                  \
          native_spec_prefix_base_state ? 1 : 0;                          \
      for (int64_t spec_pos = 0; spec_pos < 4; ++spec_pos) {             \
        auto current_state_indices =                                     \
            spec_state_indices_tensor                                    \
                .narrow(0, 0, num_spec_decodes)                          \
                .select(1, spec_pos + exact_state_offset);                \
        auto source_state_indices = current_state_indices;               \
        if (native_spec_prefix_base_state || spec_pos > 0) {              \
          source_state_indices =                                         \
              spec_state_indices_tensor                                  \
                  .narrow(0, 0, num_spec_decodes)                        \
                  .select(1, spec_pos + exact_state_offset - 1);          \
        }                                                                 \
        auto core_step = exact_core.narrow(0, spec_pos, 1);              \
        auto q_step = q.narrow(0, spec_pos, 1);                          \
        auto k_step = k.narrow(0, spec_pos, 1);                          \
        auto v_step = v.narrow(0, spec_pos, 1);                          \
        auto b_step = b.narrow(0, spec_pos, 1);                          \
        auto a_step = a.narrow(0, spec_pos, 1);                          \
        gdn::gated_delta_rule(                                            \
            queue,                                                        \
            core_step,                                                    \
            q_step,                                                       \
            k_step,                                                       \
            v_step,                                                       \
            b_step,                                                       \
            a_step,                                                       \
            A_log,                                                        \
            dt_bias,                                                      \
            ssm_state,                                                    \
            exact_query_start_loc,                                       \
            current_state_indices,                                       \
            std::nullopt,                                                 \
            0,                                                            \
            1,                                                            \
            true,                                                         \
            source_state_indices);                                        \
      }                                                                   \
      gdn::spec_decode::scatter_z<scalar_t>(                              \
          queue,                                                          \
          core_attn_out,                                                  \
          exact_core,                                                     \
          spec_token_indices,                                             \
          num_actual_tokens);                                             \
    } else {                                                              \
      gdn::spec_decode::gated_delta_rule_spec<scalar_t>(                  \
          queue,                                                          \
          core_attn_out,                                                  \
          q,                                                              \
          k,                                                              \
          v,                                                              \
          b,                                                              \
          a,                                                              \
          A_log,                                                          \
          dt_bias,                                                        \
          ssm_state,                                                      \
          spec_token_indices,                                             \
          spec_query_start_loc,                                           \
          spec_state_indices_tensor,                                      \
          std::nullopt,                                                   \
          num_spec_decodes,                                               \
          num_actual_tokens,                                              \
          native_spec_prefix_base_state);                                 \
    }                                                                     \
  } while (0)

  if (dtype == at::kBFloat16) {
    using scalar_t = sycl::ext::oneapi::bfloat16;
    SPEC_LAUNCHER(scalar_t);
  } else if (dtype == at::kHalf) {
    using scalar_t = sycl::half;
    SPEC_LAUNCHER(scalar_t);
  } else {
    using scalar_t = float;
    SPEC_LAUNCHER(scalar_t);
  }
#undef SPEC_LAUNCHER

  if (native_spec_recurrent_serial_exact &&
      native_spec_completion_barrier) {
    // The exact verifier submits its recurrent/state transaction as a chain
    // of raw SYCL kernels. Publish one device-side tail marker before the
    // custom op returns so a following command-graph replay cannot begin from
    // partially updated GDN state. This is asynchronous: it does not wait on
    // the host and the in-order queue preserves the full preceding chain.
    queue.ext_oneapi_submit_barrier();
    static std::once_flag completion_barrier_marker_once;
    std::call_once(completion_barrier_marker_once, [] {
      TORCH_WARN(
          "VLLM_XPU_GDN_NATIVE_SPEC_COMPLETION_BARRIER reached");
    });
  }
}

void gdn_replayssm_stage_conv(
    torch::Tensor& q,      // [1, total_spec_tokens, num_k_heads, head_k_dim]
    torch::Tensor& k,      // [1, total_spec_tokens, num_k_heads, head_k_dim]
    torch::Tensor& v,      // [1, total_spec_tokens, num_v_heads, head_v_dim]
    torch::Tensor& a_out,  // [total_spec_tokens, num_v_heads]
    torch::Tensor& b_out,  // [total_spec_tokens, num_v_heads]
    const torch::Tensor& mixed_qkv,  // [num_actual_tokens, conv_dim]
    const torch::Tensor& a,          // [num_actual_tokens, num_v_heads]
    const torch::Tensor& b,          // [num_actual_tokens, num_v_heads]
    torch::Tensor& conv_state,       // [num_slots, conv_dim, state_len]
    const torch::Tensor& conv_weights,  // [conv_dim, width]
    const std::optional<torch::Tensor>& conv_bias,  // [conv_dim] or None
    torch::Tensor& conv_pending,  // [num_slots, max_spec_len, conv_dim]
    const torch::Tensor& spec_token_indices,  // [total_spec_tokens], int32
    const torch::Tensor& query_start_loc,     // [num_spec_decodes + 1], int32
    const torch::Tensor& state_indices,       // [num_spec_decodes], int64
    const int64_t num_spec_decodes,
    const int64_t num_actual_tokens,
    const int64_t max_spec_len,
    const std::string& activation,
    const int64_t null_block_id) {
  if (num_spec_decodes == 0 || spec_token_indices.numel() == 0 ||
      max_spec_len <= 0) {
    return;
  }

  TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
  TORCH_CHECK(k.is_contiguous(), "k must be contiguous");
  TORCH_CHECK(v.is_contiguous(), "v must be contiguous");
  TORCH_CHECK(a_out.is_contiguous(), "a_out must be contiguous");
  TORCH_CHECK(b_out.is_contiguous(), "b_out must be contiguous");
  TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
  TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
  TORCH_CHECK(conv_weights.is_contiguous(), "conv_weights must be contiguous");
  TORCH_CHECK(conv_pending.is_contiguous(), "conv_pending must be contiguous");
  TORCH_CHECK(
      spec_token_indices.is_contiguous(),
      "spec_token_indices must be contiguous");
  TORCH_CHECK(query_start_loc.is_contiguous(),
              "query_start_loc must be contiguous");
  TORCH_CHECK(state_indices.is_contiguous(), "state_indices must be contiguous");

  TORCH_CHECK(q.dim() == 4 && q.size(0) == 1);
  TORCH_CHECK(k.dim() == 4 && k.size(0) == 1);
  TORCH_CHECK(v.dim() == 4 && v.size(0) == 1);
  TORCH_CHECK(a_out.dim() == 2);
  TORCH_CHECK(b_out.dim() == 2);
  TORCH_CHECK(mixed_qkv.dim() == 2);
  TORCH_CHECK(a.dim() == 2);
  TORCH_CHECK(b.dim() == 2);
  TORCH_CHECK(conv_state.dim() == 3);
  TORCH_CHECK(conv_weights.dim() == 2);
  TORCH_CHECK(conv_pending.dim() == 3);

  const int64_t rows = std::min<int64_t>(
      num_spec_decodes,
      std::min<int64_t>(query_start_loc.size(0) - 1, state_indices.size(0)));
  if (rows <= 0) {
    return;
  }
  const int64_t total_spec_tokens = spec_token_indices.numel();
  const int64_t num_k_heads = q.size(2);
  const int64_t head_k_dim = q.size(3);
  const int64_t num_v_heads = v.size(2);
  const int64_t head_v_dim = v.size(3);
  const int64_t conv_dim = conv_weights.size(0);

  TORCH_CHECK(k.size(1) == total_spec_tokens);
  TORCH_CHECK(v.size(1) == total_spec_tokens);
  TORCH_CHECK(q.size(1) == total_spec_tokens);
  TORCH_CHECK(k.size(2) == num_k_heads && k.size(3) == head_k_dim);
  TORCH_CHECK(a_out.size(0) == total_spec_tokens);
  TORCH_CHECK(b_out.size(0) == total_spec_tokens);
  TORCH_CHECK(a_out.size(1) == num_v_heads);
  TORCH_CHECK(b_out.size(1) == num_v_heads);
  TORCH_CHECK(a.size(0) >= num_actual_tokens);
  TORCH_CHECK(b.size(0) >= num_actual_tokens);
  TORCH_CHECK(a.size(1) == num_v_heads);
  TORCH_CHECK(b.size(1) == num_v_heads);
  TORCH_CHECK(mixed_qkv.size(0) >= num_actual_tokens);
  TORCH_CHECK(mixed_qkv.size(1) == conv_dim);
  TORCH_CHECK(conv_state.size(1) == conv_dim);
  TORCH_CHECK(conv_state.size(2) >= conv_weights.size(1) - 1);
  TORCH_CHECK(conv_pending.size(0) == conv_state.size(0));
  TORCH_CHECK(conv_pending.size(1) >= max_spec_len);
  TORCH_CHECK(conv_pending.size(2) == conv_dim);
  TORCH_CHECK(
      conv_dim == 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim);

  auto dtype = mixed_qkv.dtype();
  TORCH_CHECK(q.dtype() == dtype);
  TORCH_CHECK(k.dtype() == dtype);
  TORCH_CHECK(v.dtype() == dtype);
  TORCH_CHECK(a_out.dtype() == dtype);
  TORCH_CHECK(b_out.dtype() == dtype);
  TORCH_CHECK(a.dtype() == dtype);
  TORCH_CHECK(b.dtype() == dtype);
  TORCH_CHECK(conv_state.dtype() == dtype);
  TORCH_CHECK(conv_weights.dtype() == dtype);
  TORCH_CHECK(conv_pending.dtype() == dtype);
  if (conv_bias.has_value()) {
    TORCH_CHECK(conv_bias->is_contiguous(), "conv_bias must be contiguous");
    TORCH_CHECK(conv_bias->dtype() == dtype);
    TORCH_CHECK(conv_bias->numel() == conv_dim);
  }
  TORCH_CHECK(spec_token_indices.scalar_type() == at::kInt);
  TORCH_CHECK(query_start_loc.scalar_type() == at::kInt);
  TORCH_CHECK(state_indices.scalar_type() == at::kLong);

  gdn::ActMode act_mode;
  if (activation == "silu") {
    act_mode = gdn::ActMode::silu;
  } else if (activation == "swish") {
    act_mode = gdn::ActMode::swish;
  } else {
    TORCH_CHECK(false, "Unsupported GDN activation: ", activation);
  }

  auto& queue = vllm::xpu::vllmGetQueue();
#define REPLAY_STAGE_LAUNCHER(scalar_t)                                  \
  gdn::spec_decode::gdn_replayssm_stage_conv<scalar_t>(                  \
      queue, q, k, v, a_out, b_out, mixed_qkv, a, b, conv_state,          \
      conv_weights, conv_bias, conv_pending, spec_token_indices,          \
      query_start_loc, state_indices, act_mode, static_cast<int>(rows),   \
      static_cast<int>(num_actual_tokens), static_cast<int>(max_spec_len), \
      static_cast<int>(null_block_id))

  if (dtype == at::kBFloat16) {
    using scalar_t = sycl::ext::oneapi::bfloat16;
    REPLAY_STAGE_LAUNCHER(scalar_t);
  } else if (dtype == at::kHalf) {
    using scalar_t = sycl::half;
    REPLAY_STAGE_LAUNCHER(scalar_t);
  } else {
    using scalar_t = float;
    REPLAY_STAGE_LAUNCHER(scalar_t);
  }
#undef REPLAY_STAGE_LAUNCHER
}

void gdn_replayssm_spec_decode(
    torch::Tensor& out,  // [1, total_spec_tokens, num_v_heads, head_v_dim]
    const torch::Tensor& q,  // [1, total_spec_tokens, num_k_heads, head_k_dim]
    const torch::Tensor& k,  // [1, total_spec_tokens, num_k_heads, head_k_dim]
    const torch::Tensor& v,  // [1, total_spec_tokens, num_v_heads, head_v_dim]
    const torch::Tensor& a,  // [total_spec_tokens, num_v_heads]
    const torch::Tensor& b,  // [total_spec_tokens, num_v_heads]
    const torch::Tensor& A_log,    // [num_v_heads], fp32
    const torch::Tensor& dt_bias,  // [num_v_heads]
    torch::Tensor& checkpoint_state,  // [num_slots, num_v_heads, V, K]
    torch::Tensor& d_cache,           // [num_slots, num_v_heads, L, V]
    torch::Tensor& k_cache,           // [num_slots, num_k_heads, L, K]
    torch::Tensor& g_cache,           // [num_slots, num_v_heads, L], fp32
    const torch::Tensor& query_start_loc,    // [num_spec_decodes + 1], int32
    const torch::Tensor& ssm_state_indices,  // [num_spec_decodes], int64
    const torch::Tensor& write_pos,          // [num_slots], int32
    const torch::Tensor& cache_base,         // [num_slots], int32
    const torch::Tensor& is_flush,           // [num_slots], int8
    torch::Tensor& pending,                  // [num_slots], int8
    torch::Tensor& pending_len,              // [num_slots], int32
    const bool write_pending_metadata,
    const int64_t max_cache_len,
    const int64_t max_spec_len,
    const double scale,
    const bool use_qk_l2norm_in_kernel,
    const int64_t null_block_id) {
  const int64_t num_spec_decodes = ssm_state_indices.size(0);
  if (num_spec_decodes == 0 || q.size(1) == 0) {
    return;
  }

  TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
  TORCH_CHECK(k.is_contiguous(), "k must be contiguous");
  TORCH_CHECK(v.is_contiguous(), "v must be contiguous");
  TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
  TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
  TORCH_CHECK(A_log.is_contiguous(), "A_log must be contiguous");
  TORCH_CHECK(dt_bias.is_contiguous(), "dt_bias must be contiguous");
  TORCH_CHECK(d_cache.is_contiguous(), "d_cache must be contiguous");
  TORCH_CHECK(k_cache.is_contiguous(), "k_cache must be contiguous");
  TORCH_CHECK(g_cache.is_contiguous(), "g_cache must be contiguous");
  TORCH_CHECK(
      query_start_loc.is_contiguous(), "query_start_loc must be contiguous");
  TORCH_CHECK(
      ssm_state_indices.is_contiguous(),
      "ssm_state_indices must be contiguous");
  TORCH_CHECK(write_pos.is_contiguous(), "write_pos must be contiguous");
  TORCH_CHECK(cache_base.is_contiguous(), "cache_base must be contiguous");
  TORCH_CHECK(is_flush.is_contiguous(), "is_flush must be contiguous");
  TORCH_CHECK(pending.is_contiguous(), "pending must be contiguous");
  TORCH_CHECK(pending_len.is_contiguous(), "pending_len must be contiguous");

  TORCH_CHECK(q.dim() == 4 && q.size(0) == 1);
  TORCH_CHECK(k.dim() == 4 && k.size(0) == 1);
  TORCH_CHECK(v.dim() == 4 && v.size(0) == 1);
  TORCH_CHECK(out.dim() == 4 && out.size(0) == 1);
  TORCH_CHECK(a.dim() == 2);
  TORCH_CHECK(b.dim() == 2);
  TORCH_CHECK(checkpoint_state.dim() == 4);
  TORCH_CHECK(d_cache.dim() == 4);
  TORCH_CHECK(k_cache.dim() == 4);
  TORCH_CHECK(g_cache.dim() == 3);

  const int64_t total_spec_tokens = q.size(1);
  const int64_t num_k_heads = q.size(2);
  const int64_t head_k_dim = q.size(3);
  const int64_t num_v_heads = v.size(2);
  const int64_t head_v_dim = v.size(3);
  TORCH_CHECK(k.size(1) == total_spec_tokens);
  TORCH_CHECK(k.size(2) == num_k_heads);
  TORCH_CHECK(k.size(3) == head_k_dim);
  TORCH_CHECK(v.size(1) == total_spec_tokens);
  TORCH_CHECK(out.size(1) == total_spec_tokens);
  TORCH_CHECK(out.size(2) == num_v_heads);
  TORCH_CHECK(out.size(3) == head_v_dim);
  TORCH_CHECK(a.size(0) == total_spec_tokens);
  TORCH_CHECK(b.size(0) == total_spec_tokens);
  TORCH_CHECK(a.size(1) == num_v_heads);
  TORCH_CHECK(b.size(1) == num_v_heads);
  TORCH_CHECK(A_log.size(0) == num_v_heads);
  TORCH_CHECK(dt_bias.size(0) == num_v_heads);
  TORCH_CHECK(query_start_loc.size(0) >= num_spec_decodes + 1);
  TORCH_CHECK(checkpoint_state.size(1) == num_v_heads);
  TORCH_CHECK(checkpoint_state.size(2) == head_v_dim);
  TORCH_CHECK(checkpoint_state.size(3) == head_k_dim);
  TORCH_CHECK(d_cache.size(0) == checkpoint_state.size(0));
  TORCH_CHECK(d_cache.size(1) == num_v_heads);
  TORCH_CHECK(d_cache.size(2) == max_cache_len);
  TORCH_CHECK(d_cache.size(3) == head_v_dim);
  TORCH_CHECK(k_cache.size(0) == checkpoint_state.size(0));
  TORCH_CHECK(k_cache.size(1) == num_k_heads);
  TORCH_CHECK(k_cache.size(2) == max_cache_len);
  TORCH_CHECK(k_cache.size(3) == head_k_dim);
  TORCH_CHECK(g_cache.size(0) == checkpoint_state.size(0));
  TORCH_CHECK(g_cache.size(1) == num_v_heads);
  TORCH_CHECK(g_cache.size(2) == max_cache_len);
  TORCH_CHECK(write_pos.size(0) >= checkpoint_state.size(0));
  TORCH_CHECK(cache_base.size(0) >= checkpoint_state.size(0));
  TORCH_CHECK(is_flush.size(0) >= checkpoint_state.size(0));
  TORCH_CHECK(pending.size(0) >= checkpoint_state.size(0));
  TORCH_CHECK(pending_len.size(0) >= checkpoint_state.size(0));

  auto dtype = q.dtype();
  TORCH_CHECK(k.dtype() == dtype);
  TORCH_CHECK(v.dtype() == dtype);
  TORCH_CHECK(a.dtype() == dtype);
  TORCH_CHECK(b.dtype() == dtype);
  TORCH_CHECK(out.dtype() == dtype);
  TORCH_CHECK(dt_bias.dtype() == dtype);
  const auto cache_dtype_supported = [](const at::ScalarType cache_dtype) {
    return cache_dtype == at::kFloat || cache_dtype == at::kBFloat16 ||
           cache_dtype == at::kHalf;
  };
  TORCH_CHECK(
      cache_dtype_supported(d_cache.scalar_type()),
      "d_cache dtype must be float32/float16/bfloat16, but got ",
      d_cache.scalar_type());
  TORCH_CHECK(
      cache_dtype_supported(k_cache.scalar_type()),
      "k_cache dtype must be float32/float16/bfloat16, but got ",
      k_cache.scalar_type());
  TORCH_CHECK(A_log.scalar_type() == at::kFloat);
  TORCH_CHECK(g_cache.scalar_type() == at::kFloat);
  TORCH_CHECK(query_start_loc.scalar_type() == at::kInt);
  TORCH_CHECK(ssm_state_indices.scalar_type() == at::kLong);
  TORCH_CHECK(write_pos.scalar_type() == at::kInt);
  TORCH_CHECK(cache_base.scalar_type() == at::kInt);
  TORCH_CHECK(is_flush.scalar_type() == at::kChar);
  TORCH_CHECK(pending.scalar_type() == at::kChar);
  TORCH_CHECK(pending_len.scalar_type() == at::kInt);
  TORCH_CHECK(head_k_dim % 32 == 0);
  TORCH_CHECK(num_v_heads % num_k_heads == 0);
  TORCH_CHECK(max_cache_len >= 2 * max_spec_len);
  TORCH_CHECK((max_cache_len & (max_cache_len - 1)) == 0);

  auto& queue = vllm::xpu::vllmGetQueue();
#define REPLAY_LAUNCHER(scalar_t)                                         \
  gdn::spec_decode::gdn_replayssm_spec_decode<scalar_t>(                  \
      queue, out, q, k, v, a, b, A_log, dt_bias, checkpoint_state, d_cache, \
      k_cache, g_cache, query_start_loc, ssm_state_indices, write_pos,     \
      cache_base, is_flush, pending, pending_len, write_pending_metadata, \
      max_cache_len, max_spec_len, static_cast<float>(scale),             \
      use_qk_l2norm_in_kernel,                                            \
      static_cast<int>(null_block_id))

  if (dtype == at::kBFloat16) {
    using scalar_t = sycl::ext::oneapi::bfloat16;
    REPLAY_LAUNCHER(scalar_t);
  } else if (dtype == at::kHalf) {
    using scalar_t = sycl::half;
    REPLAY_LAUNCHER(scalar_t);
  } else {
    using scalar_t = float;
    REPLAY_LAUNCHER(scalar_t);
  }
#undef REPLAY_LAUNCHER
}
void gdn_replayssm_copy_slots(
    torch::Tensor& d_cache,       // [num_slots, num_v_heads, L, head_v_dim]
    torch::Tensor& k_cache,       // [num_slots, num_k_heads, L, head_k_dim]
    torch::Tensor& g_cache,       // [num_slots, num_v_heads, L], fp32
    torch::Tensor& write_pos,     // [num_slots], int32
    torch::Tensor& cache_base,    // [num_slots], int32
    torch::Tensor& is_flush,      // [num_slots], int8
    torch::Tensor& pending,       // [num_slots], int8
    torch::Tensor& pending_len,   // [num_slots], int32
    torch::Tensor& conv_pending,  // [num_slots, max_spec_len, conv_dim]
    const torch::Tensor& src_indices,  // [rows], int64
    const torch::Tensor& dst_indices,  // [rows], int64
    const int64_t null_block_id) {
  const int64_t rows = std::min(src_indices.numel(), dst_indices.numel());
  if (rows <= 0) {
    return;
  }

  TORCH_CHECK(d_cache.dim() >= 1);
  TORCH_CHECK(k_cache.dim() >= 1);
  TORCH_CHECK(g_cache.dim() >= 1);
  TORCH_CHECK(conv_pending.dim() >= 1);
  TORCH_CHECK(d_cache.is_contiguous(), "d_cache must be contiguous");
  TORCH_CHECK(k_cache.is_contiguous(), "k_cache must be contiguous");
  TORCH_CHECK(g_cache.is_contiguous(), "g_cache must be contiguous");
  TORCH_CHECK(write_pos.is_contiguous(), "write_pos must be contiguous");
  TORCH_CHECK(cache_base.is_contiguous(), "cache_base must be contiguous");
  TORCH_CHECK(is_flush.is_contiguous(), "is_flush must be contiguous");
  TORCH_CHECK(pending.is_contiguous(), "pending must be contiguous");
  TORCH_CHECK(pending_len.is_contiguous(), "pending_len must be contiguous");
  TORCH_CHECK(conv_pending.is_contiguous(), "conv_pending must be contiguous");
  TORCH_CHECK(src_indices.is_contiguous(), "src_indices must be contiguous");
  TORCH_CHECK(dst_indices.is_contiguous(), "dst_indices must be contiguous");

  const int64_t num_slots = d_cache.size(0);
  TORCH_CHECK(num_slots > 0, "d_cache must have at least one slot");
  TORCH_CHECK(k_cache.size(0) == num_slots);
  TORCH_CHECK(g_cache.size(0) == num_slots);
  TORCH_CHECK(conv_pending.size(0) == num_slots);
  TORCH_CHECK(write_pos.size(0) >= num_slots);
  TORCH_CHECK(cache_base.size(0) >= num_slots);
  TORCH_CHECK(is_flush.size(0) >= num_slots);
  TORCH_CHECK(pending.size(0) >= num_slots);
  TORCH_CHECK(pending_len.size(0) >= num_slots);

  auto dtype = d_cache.dtype();
  TORCH_CHECK(k_cache.dtype() == dtype);
  TORCH_CHECK(conv_pending.dtype() == dtype);
  TORCH_CHECK(g_cache.scalar_type() == at::kFloat);
  TORCH_CHECK(write_pos.scalar_type() == at::kInt);
  TORCH_CHECK(cache_base.scalar_type() == at::kInt);
  TORCH_CHECK(is_flush.scalar_type() == at::kChar);
  TORCH_CHECK(pending.scalar_type() == at::kChar);
  TORCH_CHECK(pending_len.scalar_type() == at::kInt);
  TORCH_CHECK(src_indices.scalar_type() == at::kLong);
  TORCH_CHECK(dst_indices.scalar_type() == at::kLong);

  auto& queue = vllm::xpu::vllmGetQueue();
#define REPLAY_COPY_SLOTS_LAUNCHER(scalar_t)                             \
  gdn::spec_decode::gdn_replayssm_copy_slots<scalar_t>(                  \
      queue, d_cache, k_cache, g_cache, write_pos, cache_base, is_flush,  \
      pending, pending_len, conv_pending, src_indices, dst_indices,       \
      static_cast<int>(null_block_id))

  if (dtype == at::kBFloat16) {
    using scalar_t = sycl::ext::oneapi::bfloat16;
    REPLAY_COPY_SLOTS_LAUNCHER(scalar_t);
  } else if (dtype == at::kHalf) {
    using scalar_t = sycl::half;
    REPLAY_COPY_SLOTS_LAUNCHER(scalar_t);
  } else if (dtype == at::kFloat) {
    using scalar_t = float;
    REPLAY_COPY_SLOTS_LAUNCHER(scalar_t);
  } else {
    TORCH_CHECK(
        false,
        "ReplaySSM slot copy dtype must be float32/float16/bfloat16, but got ",
        dtype);
  }
#undef REPLAY_COPY_SLOTS_LAUNCHER
}

void gdn_replayssm_reset_slots(
    torch::Tensor& write_pos,    // [num_slots], int32
    torch::Tensor& cache_base,   // [num_slots], int32
    torch::Tensor& is_flush,     // [num_slots], int8
    torch::Tensor& pending,      // [num_slots], int8
    torch::Tensor& pending_len,  // [num_slots], int32
    const torch::Tensor& state_indices,  // [rows], int64
    const int64_t init_flush,
    const int64_t null_block_id) {
  if (state_indices.numel() <= 0) {
    return;
  }

  TORCH_CHECK(write_pos.is_contiguous(), "write_pos must be contiguous");
  TORCH_CHECK(cache_base.is_contiguous(), "cache_base must be contiguous");
  TORCH_CHECK(is_flush.is_contiguous(), "is_flush must be contiguous");
  TORCH_CHECK(pending.is_contiguous(), "pending must be contiguous");
  TORCH_CHECK(pending_len.is_contiguous(), "pending_len must be contiguous");
  TORCH_CHECK(
      state_indices.is_contiguous(), "state_indices must be contiguous");
  TORCH_CHECK(write_pos.dim() == 1);
  TORCH_CHECK(cache_base.dim() == 1);
  TORCH_CHECK(is_flush.dim() == 1);
  TORCH_CHECK(pending.dim() == 1);
  TORCH_CHECK(pending_len.dim() == 1);
  const int64_t num_slots = write_pos.size(0);
  TORCH_CHECK(cache_base.size(0) >= num_slots);
  TORCH_CHECK(is_flush.size(0) >= num_slots);
  TORCH_CHECK(pending.size(0) >= num_slots);
  TORCH_CHECK(pending_len.size(0) >= num_slots);
  TORCH_CHECK(write_pos.scalar_type() == at::kInt);
  TORCH_CHECK(cache_base.scalar_type() == at::kInt);
  TORCH_CHECK(is_flush.scalar_type() == at::kChar);
  TORCH_CHECK(pending.scalar_type() == at::kChar);
  TORCH_CHECK(pending_len.scalar_type() == at::kInt);
  TORCH_CHECK(state_indices.scalar_type() == at::kLong);

  auto& queue = vllm::xpu::vllmGetQueue();
  gdn::spec_decode::gdn_replayssm_reset_slots(
      queue,
      write_pos,
      cache_base,
      is_flush,
      pending,
      pending_len,
      state_indices,
      static_cast<int>(init_flush),
      static_cast<int>(null_block_id));
}

void gdn_replayssm_commit_pending(
    torch::Tensor& conv_state,  // [num_slots, conv_dim, state_len]
    torch::Tensor& write_pos,   // [num_slots], int32
    torch::Tensor& cache_base,  // [num_slots], int32
    torch::Tensor& is_flush,    // [num_slots], int8
    torch::Tensor& pending,     // [num_slots], int8
    const torch::Tensor& pending_len,    // [num_slots], int32
    const torch::Tensor& conv_pending,   // [num_slots, max_spec_len, conv_dim]
    const torch::Tensor& num_accepted_tokens,  // [rows], int32
    const torch::Tensor& state_indices,         // [rows], int64
    const int64_t max_cache_len,
    const int64_t max_spec_len,
    const int64_t conv_base_len,
    const int64_t null_block_id) {
  const int64_t rows =
      std::min(num_accepted_tokens.numel(), state_indices.numel());
  if (rows <= 0) {
    return;
  }

  TORCH_CHECK(conv_state.dim() == 3);
  TORCH_CHECK(conv_pending.dim() == 3);
  TORCH_CHECK(conv_pending.is_contiguous(), "conv_pending must be contiguous");
  TORCH_CHECK(write_pos.is_contiguous(), "write_pos must be contiguous");
  TORCH_CHECK(cache_base.is_contiguous(), "cache_base must be contiguous");
  TORCH_CHECK(is_flush.is_contiguous(), "is_flush must be contiguous");
  TORCH_CHECK(pending.is_contiguous(), "pending must be contiguous");
  TORCH_CHECK(pending_len.is_contiguous(), "pending_len must be contiguous");
  TORCH_CHECK(
      num_accepted_tokens.is_contiguous(),
      "num_accepted_tokens must be contiguous");
  TORCH_CHECK(state_indices.is_contiguous(), "state_indices must be contiguous");
  TORCH_CHECK(conv_base_len >= 0);
  TORCH_CHECK(conv_base_len <= conv_state.size(2));
  TORCH_CHECK(conv_pending.size(0) == conv_state.size(0));
  TORCH_CHECK(conv_pending.size(1) >= max_spec_len);
  TORCH_CHECK(conv_pending.size(2) == conv_state.size(1));
  TORCH_CHECK(write_pos.size(0) >= conv_state.size(0));
  TORCH_CHECK(cache_base.size(0) >= conv_state.size(0));
  TORCH_CHECK(is_flush.size(0) >= conv_state.size(0));
  TORCH_CHECK(pending.size(0) >= conv_state.size(0));
  TORCH_CHECK(pending_len.size(0) >= conv_state.size(0));
  TORCH_CHECK(write_pos.scalar_type() == at::kInt);
  TORCH_CHECK(cache_base.scalar_type() == at::kInt);
  TORCH_CHECK(is_flush.scalar_type() == at::kChar);
  TORCH_CHECK(pending.scalar_type() == at::kChar);
  TORCH_CHECK(pending_len.scalar_type() == at::kInt);
  TORCH_CHECK(num_accepted_tokens.scalar_type() == at::kInt);
  TORCH_CHECK(state_indices.scalar_type() == at::kLong);
  TORCH_CHECK(conv_pending.dtype() == conv_state.dtype());
  TORCH_CHECK((max_cache_len & (max_cache_len - 1)) == 0);

  auto& queue = vllm::xpu::vllmGetQueue();
  auto dtype = conv_state.dtype();
#define REPLAY_COMMIT_LAUNCHER(scalar_t)                                  \
  gdn::spec_decode::gdn_replayssm_commit_pending<scalar_t>(                \
      queue, conv_state, write_pos, cache_base, is_flush, pending,          \
      pending_len, conv_pending, num_accepted_tokens, state_indices,        \
      static_cast<int>(max_cache_len), static_cast<int>(max_spec_len),      \
      static_cast<int>(conv_base_len), static_cast<int>(null_block_id))

  if (dtype == at::kBFloat16) {
    using scalar_t = sycl::ext::oneapi::bfloat16;
    REPLAY_COMMIT_LAUNCHER(scalar_t);
  } else if (dtype == at::kHalf) {
    using scalar_t = sycl::half;
    REPLAY_COMMIT_LAUNCHER(scalar_t);
  } else {
    using scalar_t = float;
    REPLAY_COMMIT_LAUNCHER(scalar_t);
  }
#undef REPLAY_COMMIT_LAUNCHER
}
