#pragma once

#include <algorithm>
#include <limits>

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "gdn_attn_utils.h"

namespace gdn {
namespace spec_decode {

enum ReplayCacheDType : int {
  ReplayCacheFloat = 0,
  ReplayCacheBFloat16 = 1,
  ReplayCacheFloat16 = 2,
};

inline int replay_cache_dtype_tag(const at::ScalarType dtype) {
  if (dtype == at::kFloat) {
    return ReplayCacheFloat;
  }
  if (dtype == at::kBFloat16) {
    return ReplayCacheBFloat16;
  }
  if (dtype == at::kHalf) {
    return ReplayCacheFloat16;
  }
  TORCH_CHECK(
      false,
      "ReplaySSM cache dtype must be float32/float16/bfloat16, but got ",
      dtype);
  return ReplayCacheFloat;
}

template <typename T>
struct gather_inputs_kernel {
  static constexpr int group_size = 256;

  gather_inputs_kernel(
      T* qkvz_out,
      T* ba_out,
      const T* qkvz_in,
      const T* ba_in,
      const int* spec_token_indices,
      const int total_spec_tokens,
      const int num_actual_tokens,
      const int qkvz_elems,
      const int ba_elems)
      : qkvz_out(qkvz_out),
        ba_out(ba_out),
        qkvz_in(qkvz_in),
        ba_in(ba_in),
        spec_token_indices(spec_token_indices),
        total_spec_tokens(total_spec_tokens),
        num_actual_tokens(num_actual_tokens),
        qkvz_elems(qkvz_elems),
        ba_elems(ba_elems) {}

  static inline sycl::nd_range<2>
  get_nd_range(const int total_spec_tokens, const int elems) {
    sycl::range<2> local(1, group_size);
    sycl::range<2> global(total_spec_tokens,
                          (elems + group_size - 1) / group_size);
    return sycl::nd_range<2>(global * local, local);
  }

  void operator()(sycl::nd_item<2> item) const {
    const int token_id = item.get_group(0);
    const int elem = item.get_group(1) * group_size +
                     item.get_local_linear_id();
    if (token_id >= total_spec_tokens) {
      return;
    }
    const int source_token_id = spec_token_indices[token_id];
    if (source_token_id < 0 || source_token_id >= num_actual_tokens) {
      return;
    }
    if (elem < qkvz_elems) {
      qkvz_out[token_id * qkvz_elems + elem] =
          qkvz_in[source_token_id * qkvz_elems + elem];
    }
    if (elem < ba_elems) {
      ba_out[token_id * ba_elems + elem] =
          ba_in[source_token_id * ba_elems + elem];
    }
  }

 private:
  T* qkvz_out;
  T* ba_out;
  const T* qkvz_in;
  const T* ba_in;
  const int* spec_token_indices;
  const int total_spec_tokens;
  const int num_actual_tokens;
  const int qkvz_elems;
  const int ba_elems;
};

template <typename T>
struct gather_projected_step_kernel {
  static constexpr int group_size = 256;

  gather_projected_step_kernel(
      T* qkvz_out,
      T* ba_out,
      int* output_token_indices,
      const T* qkvz_in,
      const T* ba_in,
      const int* spec_token_indices,
      const int* query_start_loc,
      const int spec_pos,
      const int rows,
      const int total_spec_tokens,
      const int num_actual_tokens,
      const int qkvz_elems,
      const int ba_elems)
      : qkvz_out(qkvz_out),
        ba_out(ba_out),
        output_token_indices(output_token_indices),
        qkvz_in(qkvz_in),
        ba_in(ba_in),
        spec_token_indices(spec_token_indices),
        query_start_loc(query_start_loc),
        spec_pos(spec_pos),
        rows(rows),
        total_spec_tokens(total_spec_tokens),
        num_actual_tokens(num_actual_tokens),
        qkvz_elems(qkvz_elems),
        ba_elems(ba_elems) {}

  static inline sycl::nd_range<1> get_nd_range(
      const int rows,
      const int elems) {
    const int total = rows * elems;
    sycl::range<1> local(group_size);
    sycl::range<1> global((total + group_size - 1) / group_size);
    return sycl::nd_range<1>(global * local, local);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int elems = qkvz_elems > ba_elems ? qkvz_elems : ba_elems;
    const int linear = item.get_global_linear_id();
    const int total = rows * elems;
    if (linear >= total) {
      return;
    }
    const int row = linear / elems;
    const int elem = linear - row * elems;
    const int compact_token = query_start_loc[row] + spec_pos;
    int output_token = -1;
    if (compact_token >= 0 && compact_token < total_spec_tokens &&
        compact_token < query_start_loc[row + 1]) {
      output_token = spec_token_indices[compact_token];
      if (output_token < 0 || output_token >= num_actual_tokens) {
        output_token = -1;
      }
    }
    if (elem == 0) {
      output_token_indices[row] = output_token;
    }
    if (output_token < 0) {
      if (elem < qkvz_elems) {
        qkvz_out[row * qkvz_elems + elem] = T(0);
      }
      if (elem < ba_elems) {
        ba_out[row * ba_elems + elem] = T(0);
      }
      return;
    }
    if (elem < qkvz_elems) {
      qkvz_out[row * qkvz_elems + elem] =
          qkvz_in[output_token * qkvz_elems + elem];
    }
    if (elem < ba_elems) {
      ba_out[row * ba_elems + elem] = ba_in[output_token * ba_elems + elem];
    }
  }

 private:
  T* qkvz_out;
  T* ba_out;
  int* output_token_indices;
  const T* qkvz_in;
  const T* ba_in;
  const int* spec_token_indices;
  const int* query_start_loc;
  const int spec_pos;
  const int rows;
  const int total_spec_tokens;
  const int num_actual_tokens;
  const int qkvz_elems;
  const int ba_elems;
};

template <typename T>
struct scatter_z_kernel {
  static constexpr int group_size = 256;

  scatter_z_kernel(
      T* z_out,
      const T* z_compact,
      const int* spec_token_indices,
      const int total_spec_tokens,
      const int num_actual_tokens,
      const int z_elems)
      : z_out(z_out),
        z_compact(z_compact),
        spec_token_indices(spec_token_indices),
        total_spec_tokens(total_spec_tokens),
        num_actual_tokens(num_actual_tokens),
        z_elems(z_elems) {}

  static inline sycl::nd_range<2>
  get_nd_range(const int total_spec_tokens, const int z_elems) {
    sycl::range<2> local(1, group_size);
    sycl::range<2> global(total_spec_tokens,
                          (z_elems + group_size - 1) / group_size);
    return sycl::nd_range<2>(global * local, local);
  }

  void operator()(sycl::nd_item<2> item) const {
    const int token_id = item.get_group(0);
    const int elem = item.get_group(1) * group_size +
                     item.get_local_linear_id();
    if (token_id >= total_spec_tokens || elem >= z_elems) {
      return;
    }
    const int output_token_id = spec_token_indices[token_id];
    if (output_token_id < 0 || output_token_id >= num_actual_tokens) {
      return;
    }
    z_out[output_token_id * z_elems + elem] =
        z_compact[token_id * z_elems + elem];
  }

 private:
  T* z_out;
  const T* z_compact;
  const int* spec_token_indices;
  const int total_spec_tokens;
  const int num_actual_tokens;
  const int z_elems;
};

template <typename T>
struct copy_conv_rows_to_indices_kernel {
  static constexpr int group_size = 256;

  copy_conv_rows_to_indices_kernel(
      T* dst_states,
      const int dst_stride_0,
      const T* src_states,
      const int src_stride_0,
      const int* dst_indices,
      const int rows,
      const int width,
      const int conv_elems)
      : dst_states(dst_states),
        dst_stride_0(dst_stride_0),
        src_states(src_states),
        src_stride_0(src_stride_0),
        dst_indices(dst_indices),
        rows(rows),
        width(width),
        conv_elems(conv_elems) {}

  static inline sycl::nd_range<1> get_nd_range(
      const int rows,
      const int width,
      const int conv_elems) {
    const int total = rows * width * conv_elems;
    sycl::range<1> local(group_size);
    sycl::range<1> global((total + group_size - 1) / group_size);
    return sycl::nd_range<1>(global * local, local);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int linear = item.get_global_linear_id();
    const int total = rows * width * conv_elems;
    if (linear >= total) {
      return;
    }
    const int row = linear / (width * conv_elems);
    const int rem = linear - row * width * conv_elems;
    const int width_id = rem / conv_elems;
    const int elem = rem - width_id * conv_elems;
    const int dst = dst_indices[row];
    if (dst <= 0) {
      return;
    }
    dst_states[static_cast<int64_t>(dst) * dst_stride_0 +
               width_id * conv_elems + elem] =
        src_states[row * src_stride_0 + width_id * conv_elems + elem];
  }

 private:
  T* dst_states;
  const int dst_stride_0;
  const T* src_states;
  const int src_stride_0;
  const int* dst_indices;
  const int rows;
  const int width;
  const int conv_elems;
};

template <typename T>
struct copy_conv_base_kernel {
  static constexpr int group_size = 256;

  copy_conv_base_kernel(
      T* base_states,
      const T* conv_states,
      const int conv_states_stride_0,
      const int* state_indices,
      const int state_stride_0,
      const int state_stride_1,
      const int width,
      const int conv_elems)
      : base_states(base_states),
        conv_states(conv_states),
        conv_states_stride_0(conv_states_stride_0),
        state_indices(state_indices),
        state_stride_0(state_stride_0),
        state_stride_1(state_stride_1),
        width(width),
        conv_elems(conv_elems) {}

  static inline sycl::nd_range<3> get_nd_range(
      const int batch_size,
      const int width,
      const int conv_elems) {
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(
        batch_size, width - 1, (conv_elems + group_size - 1) / group_size);
    return sycl::nd_range<3>(global * local, local);
  }

  void operator()(sycl::nd_item<3> item) const {
    const int batch_id = item.get_group(0);
    const int width_id = item.get_group(1);
    const int elem_group = item.get_group(2);
    const int local_id = item.get_local_linear_id();
    const int elem = elem_group * group_size + local_id;
    if (elem >= conv_elems) {
      return;
    }

    const int state_id =
        state_indices[batch_id * state_stride_0 + 0 * state_stride_1];
    T value = T(0);
    if (state_id > 0) {
      value =
          conv_states[state_id * conv_states_stride_0 + width_id * conv_elems +
                      elem];
    }
    base_states
        [batch_id * (width - 1) * conv_elems + width_id * conv_elems + elem] =
            value;
  }

 private:
  T* base_states;
  const T* conv_states;
  const int conv_states_stride_0;
  const int* state_indices;
  const int state_stride_0;
  const int state_stride_1;
  const int width;
  const int conv_elems;
};

struct select_accepted_state_indices_kernel {
  static constexpr int group_size = 256;

  select_accepted_state_indices_kernel(
      int* accepted_state_indices,
      const int* state_indices,
      const int* num_accepted_tokens,
      const int state_stride_0,
      const int state_stride_1,
      const int accepted_stride_0,
      const int rows,
      const int state_cols,
      const bool has_num_accepted_tokens,
      const bool prefix_base_state)
      : accepted_state_indices(accepted_state_indices),
        state_indices(state_indices),
        num_accepted_tokens(num_accepted_tokens),
        state_stride_0(state_stride_0),
        state_stride_1(state_stride_1),
        accepted_stride_0(accepted_stride_0),
        rows(rows),
        state_cols(state_cols),
        has_num_accepted_tokens(has_num_accepted_tokens),
        prefix_base_state(prefix_base_state) {}

  static inline sycl::nd_range<1> get_nd_range(const int rows) {
    sycl::range<1> local(group_size);
    sycl::range<1> global((rows + group_size - 1) / group_size);
    return sycl::nd_range<1>(global * local, local);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int row = item.get_global_linear_id();
    if (row >= rows) {
      return;
    }
    int offset = 0;
    if (has_num_accepted_tokens) {
      // Native packed state tables normally publish "state after packed row j"
      // in column j, so accepted N tokens means the next spec pass starts from
      // column N-1.  Prefix-base mode reserves column 0 for the unmodified
      // running/base state and shifts exact prefix state after row j to column
      // j+1, so the source column becomes N.
      offset = num_accepted_tokens[row * accepted_stride_0] -
               (prefix_base_state ? 0 : 1);
      offset = sycl::max(0, sycl::min(offset, state_cols - 1));
    }
    accepted_state_indices[row] =
        state_indices[row * state_stride_0 + offset * state_stride_1];
  }

 private:
  int* accepted_state_indices;
  const int* state_indices;
  const int* num_accepted_tokens;
  const int state_stride_0;
  const int state_stride_1;
  const int accepted_stride_0;
  const int rows;
  const int state_cols;
  const bool has_num_accepted_tokens;
  const bool prefix_base_state;
};

struct select_state_column_kernel {
  static constexpr int group_size = 256;

  select_state_column_kernel(
      int* column_indices,
      const int* state_indices,
      const int state_stride_0,
      const int state_stride_1,
      const int rows,
      const int state_cols,
      const int column)
      : column_indices(column_indices),
        state_indices(state_indices),
        state_stride_0(state_stride_0),
        state_stride_1(state_stride_1),
        rows(rows),
        state_cols(state_cols),
        column(column) {}

  static inline sycl::nd_range<1> get_nd_range(const int rows) {
    sycl::range<1> local(group_size);
    sycl::range<1> global((rows + group_size - 1) / group_size);
    return sycl::nd_range<1>(global * local, local);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int row = item.get_global_linear_id();
    if (row >= rows) {
      return;
    }
    if (column < 0 || column >= state_cols) {
      column_indices[row] = -1;
      return;
    }
    column_indices[row] =
        state_indices[row * state_stride_0 + column * state_stride_1];
  }

 private:
  int* column_indices;
  const int* state_indices;
  const int state_stride_0;
  const int state_stride_1;
  const int rows;
  const int state_cols;
  const int column;
};

template <typename T>
struct copy_conv_base_from_indices_kernel {
  static constexpr int group_size = 256;

  copy_conv_base_from_indices_kernel(
      T* base_states,
      const T* conv_states,
      const int conv_states_stride_0,
      const int* state_indices,
      const int* num_accepted_tokens,
      const int accepted_stride_0,
      const bool has_num_accepted_tokens,
      const int batch_size,
      const int width,
      const int state_len,
      const int conv_elems)
      : base_states(base_states),
        conv_states(conv_states),
        conv_states_stride_0(conv_states_stride_0),
        state_indices(state_indices),
        num_accepted_tokens(num_accepted_tokens),
        accepted_stride_0(accepted_stride_0),
        has_num_accepted_tokens(has_num_accepted_tokens),
        batch_size(batch_size),
        width(width),
        state_len(state_len),
        conv_elems(conv_elems) {}

  static inline sycl::nd_range<1> get_nd_range(
      const int batch_size,
      const int width,
      const int conv_elems) {
    const int history_width = width - 1;
    const int total = batch_size * history_width * conv_elems;
    sycl::range<1> local(group_size);
    sycl::range<1> global((total + group_size - 1) / group_size);
    return sycl::nd_range<1>(global * local, local);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int history_width = width - 1;
    const int linear = item.get_global_linear_id();
    const int total = batch_size * history_width * conv_elems;
    if (linear >= total) {
      return;
    }
    const int batch_id = linear / (history_width * conv_elems);
    const int rem = linear - batch_id * history_width * conv_elems;
    const int width_id = rem / conv_elems;
    const int elem = rem - width_id * conv_elems;

    const int state_id = state_indices[batch_id];
    int source_offset = 0;
    if (has_num_accepted_tokens) {
      source_offset = num_accepted_tokens[batch_id * accepted_stride_0] - 1;
      source_offset = sycl::max(0, source_offset);
      source_offset = sycl::min(source_offset, state_len - (width - 1));
    }
    T value = T(0);
    if (state_id > 0 && source_offset + width_id < state_len) {
      value = conv_states[state_id * conv_states_stride_0 +
                          (source_offset + width_id) * conv_elems + elem];
    }
    base_states
        [batch_id * (width - 1) * conv_elems + width_id * conv_elems + elem] =
            value;
  }

 private:
  T* base_states;
  const T* conv_states;
  const int conv_states_stride_0;
  const int* state_indices;
  const int* num_accepted_tokens;
  const int accepted_stride_0;
  const bool has_num_accepted_tokens;
  const int width;
  const int batch_size;
  const int state_len;
  const int conv_elems;
};

template <typename T, int Width, bool ReorderInput>
struct store_conv_states_kernel {
  static constexpr int group_size = 256;

  store_conv_states_kernel(
      T* conv_states,
      const int conv_states_stride_0,
      const T* base_conv_states,
      const T* mixed_qkvz,
      const int* spec_token_indices,
      const int* query_start_loc,
      const int* state_indices,
      const int state_stride_0,
      const int state_stride_1,
      const int num_spec_decodes,
      const int total_spec_tokens,
      const int num_actual_tokens,
      const int state_cols,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim,
      const int qkvz_elems,
      const int conv_elems)
      : conv_states(conv_states),
        conv_states_stride_0(conv_states_stride_0),
        base_conv_states(base_conv_states),
        mixed_qkvz(mixed_qkvz),
        spec_token_indices(spec_token_indices),
        query_start_loc(query_start_loc),
        state_indices(state_indices),
        state_stride_0(state_stride_0),
        state_stride_1(state_stride_1),
        num_spec_decodes(num_spec_decodes),
        total_spec_tokens(total_spec_tokens),
        num_actual_tokens(num_actual_tokens),
        state_cols(state_cols),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim),
        qkvz_elems(qkvz_elems),
        conv_elems(conv_elems) {}

  static inline sycl::nd_range<2>
  get_nd_range(const int total_spec_tokens, const int conv_elems) {
    sycl::range<2> local(1, group_size);
    sycl::range<2> global(total_spec_tokens,
                          (conv_elems + group_size - 1) / group_size);
    return sycl::nd_range<2>(global * local, local);
  }

  inline int find_batch(
      const int token_id,
      int& seq_start_offset,
      int& seq_end_offset) const {
    for (int i = 0; i < num_spec_decodes; ++i) {
      const int end = query_start_loc[i + 1];
      if (token_id < end) {
        seq_start_offset = query_start_loc[i];
        seq_end_offset = end;
        return i;
      }
    }
    seq_start_offset = 0;
    seq_end_offset = 0;
    return -1;
  }

  inline int mixed_qkvz_index(const int conv_elem) const {
    const int q_dim = head_k_dim;
    const int k_dim = head_k_dim;
    const int v_dim = head_v_dim * num_v_heads / num_k_heads;
    const int qkvz_dim =
        q_dim + k_dim + v_dim + head_v_dim * num_v_heads / num_k_heads;
    if (conv_elem < num_k_heads * q_dim) {
      const int head = conv_elem / q_dim;
      const int dim = conv_elem % q_dim;
      if constexpr (ReorderInput) {
        return head * q_dim + dim;
      } else {
        return head * qkvz_dim + dim;
      }
    }
    if (conv_elem < num_k_heads * (q_dim + k_dim)) {
      const int local = conv_elem - num_k_heads * q_dim;
      const int head = local / k_dim;
      const int dim = local % k_dim;
      if constexpr (ReorderInput) {
        return num_k_heads * q_dim + head * k_dim + dim;
      } else {
        return head * qkvz_dim + q_dim + dim;
      }
    }
    const int local = conv_elem - num_k_heads * (q_dim + k_dim);
    const int head = local / v_dim;
    const int dim = local % v_dim;
    if constexpr (ReorderInput) {
      return 2 * num_k_heads * q_dim + head * v_dim + dim;
    } else {
      return head * qkvz_dim + q_dim + k_dim + dim;
    }
  }

  inline T load_sequence_value(
      const int batch_id,
      const int seq_start_offset,
      const int seq_pos,
      const int conv_elem) const {
    if (seq_pos < 0) {
      const int base_pos = (Width - 1) + seq_pos;
      return base_conv_states
          [batch_id * (Width - 1) * conv_elems + base_pos * conv_elems +
           conv_elem];
    }

    const int compact_token_id = seq_start_offset + seq_pos;
    if (compact_token_id < 0 || compact_token_id >= total_spec_tokens) {
      return T(0);
    }
    const int source_token_id = spec_token_indices[compact_token_id];
    if (source_token_id < 0 || source_token_id >= num_actual_tokens) {
      return T(0);
    }
    return mixed_qkvz
        [source_token_id * qkvz_elems + mixed_qkvz_index(conv_elem)];
  }

  void operator()(sycl::nd_item<2> item) const {
    const int token_id = item.get_group(0);
    const int conv_elem = item.get_group(1) * group_size +
                          item.get_local_linear_id();
    if (token_id >= total_spec_tokens || conv_elem >= conv_elems) {
      return;
    }

    int seq_start_offset = 0;
    int seq_end_offset = 0;
    const int batch_id =
        find_batch(token_id, seq_start_offset, seq_end_offset);
    if (batch_id < 0 || token_id < seq_start_offset ||
        token_id >= seq_end_offset) {
      return;
    }
    const int spec_pos = token_id - seq_start_offset;
    if (spec_pos < 0 || spec_pos >= state_cols) {
      return;
    }

    const int base_state_id =
        state_indices[batch_id * state_stride_0 + 0 * state_stride_1];
    const int dst_state_id =
        state_indices[batch_id * state_stride_0 + spec_pos * state_stride_1];
    if (base_state_id <= 0 || dst_state_id <= 0) {
      return;
    }

    T* conv_states_ptr = conv_states + dst_state_id * conv_states_stride_0;
    for (int state_pos = 0; state_pos < Width - 1; ++state_pos) {
      const int seq_pos = spec_pos - ((Width - 2) - state_pos);
      conv_states_ptr[state_pos * conv_elems + conv_elem] =
          load_sequence_value(
              batch_id, seq_start_offset, seq_pos, conv_elem);
    }
  }

 private:
  T* conv_states;
  const int conv_states_stride_0;
  const T* base_conv_states;
  const T* mixed_qkvz;
  const int* spec_token_indices;
  const int* query_start_loc;
  const int* state_indices;
  const int state_stride_0;
  const int state_stride_1;
  const int num_spec_decodes;
  const int total_spec_tokens;
  const int num_actual_tokens;
  const int state_cols;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
  const int qkvz_elems;
  const int conv_elems;
};

template <typename T, int Width, bool ReorderInput>
struct store_conv_states_exact_kernel {
  static constexpr int group_size = 256;
  static constexpr int history_len = Width > 1 ? Width - 1 : 1;

  store_conv_states_exact_kernel(
      T* conv_states,
      const int conv_states_stride_0,
      const T* base_conv_states,
      const T* mixed_qkvz,
      const int* spec_token_indices,
      const int* query_start_loc,
      const int* state_indices,
      const int state_stride_0,
      const int state_stride_1,
      const int num_spec_decodes,
      const int spec_loop_len,
      const int total_spec_tokens,
      const int num_actual_tokens,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim,
      const int qkvz_elems,
      const int conv_elems,
      const bool prefix_base_state)
      : conv_states(conv_states),
        conv_states_stride_0(conv_states_stride_0),
        base_conv_states(base_conv_states),
        mixed_qkvz(mixed_qkvz),
        spec_token_indices(spec_token_indices),
        query_start_loc(query_start_loc),
        state_indices(state_indices),
        state_stride_0(state_stride_0),
        state_stride_1(state_stride_1),
        num_spec_decodes(num_spec_decodes),
        spec_loop_len(spec_loop_len),
        total_spec_tokens(total_spec_tokens),
        num_actual_tokens(num_actual_tokens),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim),
        qkvz_elems(qkvz_elems),
        conv_elems(conv_elems),
        prefix_base_state(prefix_base_state) {}

  static inline sycl::nd_range<3> get_nd_range(
      const int rows,
      const int spec_loop_len,
      const int conv_elems) {
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(
        rows,
        spec_loop_len * history_len,
        (conv_elems + group_size - 1) / group_size);
    return sycl::nd_range<3>(global * local, local);
  }

  inline int mixed_qkvz_index(const int conv_elem) const {
    const int q_dim = head_k_dim;
    const int k_dim = head_k_dim;
    const int v_dim = head_v_dim * num_v_heads / num_k_heads;
    const int qkvz_dim =
        q_dim + k_dim + v_dim + head_v_dim * num_v_heads / num_k_heads;
    if (conv_elem < num_k_heads * q_dim) {
      const int head = conv_elem / q_dim;
      const int dim = conv_elem % q_dim;
      if constexpr (ReorderInput) {
        return head * q_dim + dim;
      } else {
        return head * qkvz_dim + dim;
      }
    }
    if (conv_elem < num_k_heads * (q_dim + k_dim)) {
      const int local = conv_elem - num_k_heads * q_dim;
      const int head = local / k_dim;
      const int dim = local % k_dim;
      if constexpr (ReorderInput) {
        return num_k_heads * q_dim + head * k_dim + dim;
      } else {
        return head * qkvz_dim + q_dim + dim;
      }
    }
    const int local = conv_elem - num_k_heads * (q_dim + k_dim);
    const int head = local / v_dim;
    const int dim = local % v_dim;
    if constexpr (ReorderInput) {
      return 2 * num_k_heads * q_dim + head * v_dim + dim;
    } else {
      return head * qkvz_dim + q_dim + k_dim + dim;
    }
  }

  inline T load_value(
      const int row,
      const int seq_start,
      const int seq_pos,
      const int conv_elem) const {
    if (seq_pos < 0) {
      const int base_pos = history_len + seq_pos;
      return base_conv_states
          [row * history_len * conv_elems + base_pos * conv_elems +
           conv_elem];
    }
    const int compact_token = seq_start + seq_pos;
    if (compact_token < 0 || compact_token >= total_spec_tokens) {
      return T(0);
    }
    const int source_token = spec_token_indices[compact_token];
    if (source_token < 0 || source_token >= num_actual_tokens) {
      return T(0);
    }
    return mixed_qkvz
        [source_token * qkvz_elems + mixed_qkvz_index(conv_elem)];
  }

  void operator()(sycl::nd_item<3> item) const {
    const int row = item.get_group(0);
    const int pos_and_state = item.get_group(1);
    const int conv_elem =
        item.get_group(2) * group_size + item.get_local_linear_id();
    if (row >= num_spec_decodes || conv_elem >= conv_elems) {
      return;
    }
    const int spec_pos = pos_and_state / history_len;
    const int state_pos = pos_and_state - spec_pos * history_len;
    if (spec_pos >= spec_loop_len) {
      return;
    }
    const int seq_start = query_start_loc[row];
    const int seq_end = query_start_loc[row + 1];
    if (seq_start + spec_pos >= seq_end) {
      return;
    }
    int dst_col = spec_pos;
    if (prefix_base_state) {
      // Column 0 is reserved as the unmodified base/running state. Publish
      // exact prefixes to columns 1..N and leave any overflow row (normally the
      // target-owned bonus row) as output-only.
      dst_col = spec_pos + 1;
      if (dst_col >= spec_loop_len) {
        return;
      }
    }
    const int dst_state =
        state_indices[row * state_stride_0 + dst_col * state_stride_1];
    if (dst_state <= 0) {
      return;
    }
    const int seq_pos = spec_pos - ((history_len - 1) - state_pos);
    conv_states[static_cast<int64_t>(dst_state) * conv_states_stride_0 +
                state_pos * conv_elems + conv_elem] =
        load_value(row, seq_start, seq_pos, conv_elem);
  }

 private:
  T* conv_states;
  const int conv_states_stride_0;
  const T* base_conv_states;
  const T* mixed_qkvz;
  const int* spec_token_indices;
  const int* query_start_loc;
  const int* state_indices;
  const int state_stride_0;
  const int state_stride_1;
  const int num_spec_decodes;
  const int spec_loop_len;
  const int total_spec_tokens;
  const int num_actual_tokens;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
  const int qkvz_elems;
  const int conv_elems;
  const bool prefix_base_state;
};

template <typename StateT>
struct copy_ssm_rows_kernel {
  static constexpr int group_size = 256;

  copy_ssm_rows_kernel(
      StateT* ssm_state,
      const int ssm_state_stride_0,
      const int* dest_indices,
      const int* src_indices,
      const int rows,
      const int state_elems)
      : ssm_state(ssm_state),
        ssm_state_stride_0(ssm_state_stride_0),
        dest_indices(dest_indices),
        src_indices(src_indices),
        rows(rows),
        state_elems(state_elems) {}

  static inline sycl::nd_range<1>
  get_nd_range(const int rows, const int state_elems) {
    const int total = rows * state_elems;
    sycl::range<1> local(group_size);
    sycl::range<1> global((total + group_size - 1) / group_size);
    return sycl::nd_range<1>(global * local, local);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int linear = item.get_global_linear_id();
    const int total = rows * state_elems;
    if (linear >= total) {
      return;
    }
    const int row = linear / state_elems;
    const int elem = linear - row * state_elems;
    const int dest = dest_indices[row];
    const int src = src_indices[row];
    if (dest <= 0 || src <= 0 || dest == src) {
      return;
    }
    ssm_state[static_cast<int64_t>(dest) * ssm_state_stride_0 + elem] =
        ssm_state[static_cast<int64_t>(src) * ssm_state_stride_0 + elem];
  }

 private:
  StateT* ssm_state;
  const int ssm_state_stride_0;
  const int* dest_indices;
  const int* src_indices;
  const int rows;
  const int state_elems;
};

template <typename T>
struct gather_recurrent_step_kernel {
  static constexpr int group_size = 256;

  gather_recurrent_step_kernel(
      T* q_step,
      T* k_step,
      T* v_step,
      T* b_step,
      T* a_step,
      int* output_token_indices,
      const T* q_all,
      const T* k_all,
      const T* v_all,
      const T* b_all,
      const T* a_all,
      const int* spec_token_indices,
      const int* query_start_loc,
      const int spec_pos,
      const int num_spec_decodes,
      const int total_spec_tokens,
      const int num_actual_tokens,
      const int q_elems,
      const int v_elems,
      const int ba_elems)
      : q_step(q_step),
        k_step(k_step),
        v_step(v_step),
        b_step(b_step),
        a_step(a_step),
        output_token_indices(output_token_indices),
        q_all(q_all),
        k_all(k_all),
        v_all(v_all),
        b_all(b_all),
        a_all(a_all),
        spec_token_indices(spec_token_indices),
        query_start_loc(query_start_loc),
        spec_pos(spec_pos),
        num_spec_decodes(num_spec_decodes),
        total_spec_tokens(total_spec_tokens),
        num_actual_tokens(num_actual_tokens),
        q_elems(q_elems),
        v_elems(v_elems),
        ba_elems(ba_elems) {}

  static inline sycl::nd_range<2>
  get_nd_range(const int rows, const int elems) {
    sycl::range<2> local(1, group_size);
    sycl::range<2> global(rows, (elems + group_size - 1) / group_size);
    return sycl::nd_range<2>(global * local, local);
  }

  void operator()(sycl::nd_item<2> item) const {
    const int row = item.get_group(0);
    const int elem =
        item.get_group(1) * group_size + item.get_local_linear_id();
    if (row >= num_spec_decodes) {
      return;
    }
    const int compact_token = query_start_loc[row] + spec_pos;
    int output_token = -1;
    if (compact_token >= 0 && compact_token < total_spec_tokens &&
        compact_token < query_start_loc[row + 1]) {
      output_token = spec_token_indices[compact_token];
      if (output_token < 0 || output_token >= num_actual_tokens) {
        output_token = -1;
      }
    }
    if (elem == 0) {
      output_token_indices[row] = output_token;
    }
    if (output_token < 0) {
      if (elem < q_elems) {
        q_step[row * q_elems + elem] = T(0);
        k_step[row * q_elems + elem] = T(0);
      }
      if (elem < v_elems) {
        v_step[row * v_elems + elem] = T(0);
      }
      if (elem < ba_elems) {
        b_step[row * ba_elems + elem] = T(0);
        a_step[row * ba_elems + elem] = T(0);
      }
      return;
    }
    if (elem < q_elems) {
      q_step[row * q_elems + elem] = q_all[compact_token * q_elems + elem];
      k_step[row * q_elems + elem] = k_all[compact_token * q_elems + elem];
    }
    if (elem < v_elems) {
      v_step[row * v_elems + elem] = v_all[compact_token * v_elems + elem];
    }
    if (elem < ba_elems) {
      b_step[row * ba_elems + elem] = b_all[compact_token * ba_elems + elem];
      a_step[row * ba_elems + elem] = a_all[compact_token * ba_elems + elem];
    }
  }

 private:
  T* q_step;
  T* k_step;
  T* v_step;
  T* b_step;
  T* a_step;
  int* output_token_indices;
  const T* q_all;
  const T* k_all;
  const T* v_all;
  const T* b_all;
  const T* a_all;
  const int* spec_token_indices;
  const int* query_start_loc;
  const int spec_pos;
  const int num_spec_decodes;
  const int total_spec_tokens;
  const int num_actual_tokens;
  const int q_elems;
  const int v_elems;
  const int ba_elems;
};

template <typename T>
struct scatter_core_step_kernel {
  static constexpr int group_size = 256;

  scatter_core_step_kernel(
      T* core_out,
      const T* core_step,
      const int* output_token_indices,
      const int rows,
      const int num_actual_tokens,
      const int core_elems)
      : core_out(core_out),
        core_step(core_step),
        output_token_indices(output_token_indices),
        rows(rows),
        num_actual_tokens(num_actual_tokens),
        core_elems(core_elems) {}

  static inline sycl::nd_range<2>
  get_nd_range(const int rows, const int core_elems) {
    sycl::range<2> local(1, group_size);
    sycl::range<2> global(rows, (core_elems + group_size - 1) / group_size);
    return sycl::nd_range<2>(global * local, local);
  }

  void operator()(sycl::nd_item<2> item) const {
    const int row = item.get_group(0);
    const int elem =
        item.get_group(1) * group_size + item.get_local_linear_id();
    if (row >= rows || elem >= core_elems) {
      return;
    }
    const int output_token = output_token_indices[row];
    if (output_token < 0 || output_token >= num_actual_tokens) {
      return;
    }
    core_out[output_token * core_elems + elem] =
        core_step[row * core_elems + elem];
  }

 private:
  T* core_out;
  const T* core_step;
  const int* output_token_indices;
  const int rows;
  const int num_actual_tokens;
  const int core_elems;
};

template <typename T, int Width, bool ReorderInput>
struct causal_conv1d_spec_kernel {
  static constexpr int sub_group_size = 32;
  static constexpr int group_size = 256;
  static constexpr int elems_per_item = 4;
  static constexpr int elems_per_group = group_size * elems_per_item;

  causal_conv1d_spec_kernel(
      T* q_out,
      T* k_out,
      T* v_out,
      T* z_out,
      T* b_out,
      T* a_out,
      const T* mixed_qkvz,
      const T* mixed_ba,
      const T* conv_weights,
      const T* conv_bias,
      T* conv_states,
      const int conv_states_stride_0,
      const int* spec_token_indices,
      const int* query_start_loc,
      const int* state_indices,
      const int* num_accepted_tokens,
      const int state_stride_0,
      const int state_stride_1,
      const int accepted_stride_0,
      const bool has_num_accepted_tokens,
      const ActMode& act_mode,
      const int num_spec_decodes,
      const int total_spec_tokens,
      const int num_actual_tokens,
      const int state_cols,
      const int state_len,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim,
      const int qkvz_elems,
      const int conv_elems)
      : q_out(q_out),
        k_out(k_out),
        v_out(v_out),
        z_out(z_out),
        b_out(b_out),
        a_out(a_out),
        mixed_qkvz(mixed_qkvz),
        mixed_ba(mixed_ba),
        conv_weights(conv_weights),
        conv_bias(conv_bias),
        conv_states(conv_states),
        conv_states_stride_0(conv_states_stride_0),
        spec_token_indices(spec_token_indices),
        query_start_loc(query_start_loc),
        state_indices(state_indices),
        num_accepted_tokens(num_accepted_tokens),
        state_stride_0(state_stride_0),
        state_stride_1(state_stride_1),
        accepted_stride_0(accepted_stride_0),
        has_num_accepted_tokens(has_num_accepted_tokens),
        act_mode(act_mode),
        num_spec_decodes(num_spec_decodes),
        total_spec_tokens(total_spec_tokens),
        num_actual_tokens(num_actual_tokens),
        state_cols(state_cols),
        state_len(state_len),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim),
        qkvz_elems(qkvz_elems),
        conv_elems(conv_elems) {}

  static inline sycl::nd_range<2>
  get_nd_range(const int total_spec_tokens, const int qkvz_elems) {
    const int groups_per_token =
        (qkvz_elems + elems_per_group - 1) / elems_per_group;
    sycl::range<2> local(1, group_size);
    sycl::range<2> global(total_spec_tokens, groups_per_token);
    return sycl::nd_range<2>(global * local, local);
  }

  static inline void act_swish(float& x, float beta = 1.0f) {
    x = x / (1.0f + sycl::exp(-x * beta));
  }
  static inline void act_silu(float& x) { act_swish(x, 1.0f); }

  inline int find_batch(
      const int token_id,
      int& seq_start_offset,
      int& seq_end_offset) const {
    for (int i = 0; i < num_spec_decodes; ++i) {
      const int end = query_start_loc[i + 1];
      if (token_id < end) {
        seq_start_offset = query_start_loc[i];
        seq_end_offset = end;
        return i;
      }
    }
    seq_start_offset = 0;
    seq_end_offset = 0;
    return -1;
  }

  inline int source_state_id(const int batch_id) const {
    int offset = 0;
    if (has_num_accepted_tokens) {
      offset = num_accepted_tokens[batch_id * accepted_stride_0] - 1;
      offset = sycl::max(0, sycl::min(offset, state_cols - 1));
    }
    return state_indices[batch_id * state_stride_0 + offset * state_stride_1];
  }

  inline T load_sequence_value(
      const int batch_id,
      const int source_state,
      const int seq_start_offset,
      const int seq_pos,
      const int mixed_qkvz_id,
      const int elem_offset,
      const int reordered_elems_id) const {
    if (seq_pos < 0) {
      const int base_pos = (Width - 1) + seq_pos;
      if (source_state <= 0 || base_pos < 0 || base_pos >= state_len) {
        return T(0);
      }
      return conv_states[static_cast<int64_t>(source_state) *
                             conv_states_stride_0 +
                         base_pos * conv_elems + reordered_elems_id +
                         elem_offset];
    }

    const int compact_token_id = seq_start_offset + seq_pos;
    if (compact_token_id < 0 || compact_token_id >= total_spec_tokens) {
      return T(0);
    }
    const int source_token_id = spec_token_indices[compact_token_id];
    if (source_token_id < 0 || source_token_id >= num_actual_tokens) {
      return T(0);
    }
    return mixed_qkvz[source_token_id * qkvz_elems + mixed_qkvz_id +
                      elem_offset];
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]] void
  operator()(sycl::nd_item<2> item) const {
    const int token_id = item.get_group(0);
    const int local_group_id = item.get_group(1);
    const int local_id = item.get_local_linear_id();
    const int qkvz_elems_id =
        local_group_id * elems_per_group + local_id * elems_per_item;

    if (qkvz_elems_id >= qkvz_elems || token_id >= total_spec_tokens) {
      return;
    }

    int seq_start_offset = 0;
    int seq_end_offset = 0;
    const int batch_id =
        find_batch(token_id, seq_start_offset, seq_end_offset);
    if (batch_id < 0 || token_id < seq_start_offset ||
        token_id >= seq_end_offset) {
      return;
    }
    const int spec_pos = token_id - seq_start_offset;
    if (spec_pos < 0 || spec_pos >= state_cols) {
      return;
    }

    const int source_state = source_state_id(batch_id);
    if (source_state <= 0) {
      return;
    }

    const int source_token_id = spec_token_indices[token_id];
    if (source_token_id < 0 || source_token_id >= num_actual_tokens) {
      return;
    }

    const int q_dim = head_k_dim;
    const int k_dim = head_k_dim;
    const int v_dim = head_v_dim * num_v_heads / num_k_heads;
    const int z_dim = head_v_dim * num_v_heads / num_k_heads;
    const int qkvz_dim = q_dim + k_dim + v_dim + z_dim;

    int k_heads_id = qkvz_elems_id / qkvz_dim;
    int qkvz_dim_id = qkvz_elems_id % qkvz_dim;

    if constexpr (ReorderInput) {
      if (qkvz_elems_id < num_v_heads) {
        int out_step = token_id * num_v_heads;
        int in_step = source_token_id * num_v_heads;
        for (int e = 0; e < elems_per_item; ++e) {
          b_out[out_step + qkvz_elems_id + e] =
              mixed_ba[in_step * 2 + qkvz_elems_id + e];
          a_out[out_step + qkvz_elems_id + e] =
              mixed_ba[in_step * 2 + num_v_heads + qkvz_dim_id + e];
        }
      }
    } else {
      if (qkvz_dim_id < (num_v_heads / num_k_heads)) {
        int out_step =
            token_id * num_v_heads + k_heads_id * num_v_heads / num_k_heads;
        int in_step = source_token_id * num_v_heads +
                      k_heads_id * num_v_heads / num_k_heads;
        const int ba_elems_per_item =
            sycl::min(elems_per_item, num_v_heads / num_k_heads);
        for (int e = 0; e < ba_elems_per_item; ++e) {
          b_out[out_step + qkvz_dim_id + e] =
              mixed_ba[in_step * 2 + qkvz_dim_id + e];
          a_out[out_step + qkvz_dim_id + e] =
              mixed_ba
                  [in_step * 2 + num_v_heads / num_k_heads + qkvz_dim_id + e];
        }
      }
    }

    int mixed_qkvz_id = qkvz_elems_id;
    bool is_q = false;
    bool is_k = false;
    bool is_v = false;
    bool is_z = false;

    if (qkvz_dim_id < q_dim) {
      is_q = true;
      if constexpr (ReorderInput) {
        mixed_qkvz_id = k_heads_id * k_dim + qkvz_dim_id;
      }
    } else if (qkvz_dim_id < q_dim + k_dim) {
      is_k = true;
      if constexpr (ReorderInput) {
        mixed_qkvz_id = num_k_heads * head_k_dim + k_heads_id * k_dim +
                        qkvz_dim_id - q_dim;
      }
    } else if (qkvz_dim_id < q_dim + k_dim + v_dim) {
      is_v = true;
      if constexpr (ReorderInput) {
        mixed_qkvz_id = 2 * num_k_heads * head_k_dim + k_heads_id * v_dim +
                        qkvz_dim_id - (q_dim + k_dim);
      }
    } else {
      is_z = true;
      if constexpr (ReorderInput) {
        mixed_qkvz_id = 2 * num_k_heads * head_k_dim +
                        num_v_heads * head_v_dim + k_heads_id * z_dim +
                        qkvz_dim_id - (q_dim + k_dim + v_dim);
      }
    }

    if (is_z) {
      int z_elems_id =
          k_heads_id * z_dim + qkvz_dim_id - (q_dim + k_dim + v_dim);
      for (int e = 0; e < elems_per_item; ++e) {
        z_out[source_token_id * num_v_heads * head_v_dim + z_elems_id + e] =
            mixed_qkvz[source_token_id * qkvz_elems + mixed_qkvz_id + e];
      }
      return;
    }

    int reordered_elems_id = 0;
    if (is_q) {
      reordered_elems_id = k_heads_id * q_dim + qkvz_dim_id;
    } else if (is_k) {
      reordered_elems_id =
          num_k_heads * q_dim + k_heads_id * k_dim + qkvz_dim_id - q_dim;
    } else if (is_v) {
      reordered_elems_id = num_k_heads * (q_dim + k_dim) + k_heads_id * v_dim +
                           qkvz_dim_id - (q_dim + k_dim);
    }

    T local_weights[Width * elems_per_item];
    for (int i = 0; i < Width; ++i) {
      for (int e = 0; e < elems_per_item; ++e) {
        local_weights[Width * e + i] =
            conv_weights[(reordered_elems_id + e) * Width + i];
      }
    }

    float res[elems_per_item];
    for (int e = 0; e < elems_per_item; ++e) {
      res[e] = conv_bias == nullptr
          ? 0.0f
          : static_cast<float>(conv_bias[reordered_elems_id + e]);
    }

    for (int i = 0; i < Width; ++i) {
      const int seq_pos = spec_pos - (Width - 1 - i);
      for (int e = 0; e < elems_per_item; ++e) {
        const T x = load_sequence_value(
            batch_id,
            source_state,
            seq_start_offset,
            seq_pos,
            mixed_qkvz_id,
            e,
            reordered_elems_id);
        res[e] += static_cast<float>(x) *
                  static_cast<float>(local_weights[Width * e + i]);
      }
    }

    if (act_mode == ActMode::silu) {
      for (int e = 0; e < elems_per_item; ++e) {
        act_silu(res[e]);
      }
    } else if (act_mode == ActMode::swish) {
      for (int e = 0; e < elems_per_item; ++e) {
        act_swish(res[e]);
      }
    }

    const int dst_state_id =
        state_indices[batch_id * state_stride_0 + spec_pos * state_stride_1];
    if (dst_state_id > 0) {
      T* conv_states_ptr = conv_states + dst_state_id * conv_states_stride_0;
      for (int state_pos = 0; state_pos < state_len; ++state_pos) {
        for (int e = 0; e < elems_per_item; ++e) {
          T value = T(0);
          if (state_pos < Width - 1) {
            const int seq_pos = spec_pos - ((Width - 2) - state_pos);
            value = load_sequence_value(
                batch_id,
                source_state,
                seq_start_offset,
                seq_pos,
                mixed_qkvz_id,
                e,
                reordered_elems_id);
          } else {
            value = conv_states[static_cast<int64_t>(source_state) *
                                    conv_states_stride_0 +
                                state_pos * conv_elems + reordered_elems_id +
                                e];
          }
          conv_states_ptr[state_pos * conv_elems + reordered_elems_id + e] =
              value;
        }
      }
    }

    if (is_q) {
      for (int e = 0; e < elems_per_item; ++e) {
        q_out[token_id * num_k_heads * q_dim + k_heads_id * q_dim +
              qkvz_dim_id + e] = static_cast<T>(res[e]);
      }
    } else if (is_k) {
      for (int e = 0; e < elems_per_item; ++e) {
        k_out[token_id * num_k_heads * k_dim + k_heads_id * k_dim +
              qkvz_dim_id - q_dim + e] = static_cast<T>(res[e]);
      }
    } else if (is_v) {
      for (int e = 0; e < elems_per_item; ++e) {
        v_out[token_id * num_k_heads * v_dim + k_heads_id * v_dim +
              qkvz_dim_id - (q_dim + k_dim) + e] = static_cast<T>(res[e]);
      }
    }
  }

 private:
  T* q_out;
  T* k_out;
  T* v_out;
  T* z_out;
  T* b_out;
  T* a_out;
  const T* mixed_qkvz;
  const T* mixed_ba;
  const T* conv_weights;
  const T* conv_bias;
  T* conv_states;
  const int conv_states_stride_0;
  const int* spec_token_indices;
  const int* query_start_loc;
  const int* state_indices;
  const int* num_accepted_tokens;
  const int state_stride_0;
  const int state_stride_1;
  const int accepted_stride_0;
  const bool has_num_accepted_tokens;
  const ActMode act_mode;
  const int num_spec_decodes;
  const int total_spec_tokens;
  const int num_actual_tokens;
  const int state_cols;
  const int state_len;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
  const int qkvz_elems;
  const int conv_elems;
};

template <typename T, int Width, bool ReorderInput, bool LoopRows = false>
struct causal_conv1d_indexed_decode_kernel {
  static constexpr int sub_group_size = 32;
  static constexpr int group_size = 256;
  static constexpr int elems_per_item = 4;
  static constexpr int elems_per_group = group_size * elems_per_item;

  causal_conv1d_indexed_decode_kernel(
      T* q_out,
      T* k_out,
      T* v_out,
      T* z_out,
      T* b_out,
      T* a_out,
      const T* mixed_qkvz,
      const T* mixed_ba,
      const T* conv_weights,
      const T* conv_bias,
      T* conv_states,
      const int conv_states_stride_0,
      const int* token_indices,
      const int* state_indices,
      const int* source_state_indices,
      const bool has_source_state_indices,
      const ActMode& act_mode,
      const int rows,
      const int num_actual_tokens,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim,
      const int qkvz_elems,
      const int conv_elems)
      : q_out(q_out),
        k_out(k_out),
        v_out(v_out),
        z_out(z_out),
        b_out(b_out),
        a_out(a_out),
        mixed_qkvz(mixed_qkvz),
        mixed_ba(mixed_ba),
        conv_weights(conv_weights),
        conv_bias(conv_bias),
        conv_states(conv_states),
        conv_states_stride_0(conv_states_stride_0),
        token_indices(token_indices),
        state_indices(state_indices),
        source_state_indices(source_state_indices),
        has_source_state_indices(has_source_state_indices),
        act_mode(act_mode),
        rows(rows),
        num_actual_tokens(num_actual_tokens),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim),
        qkvz_elems(qkvz_elems),
        conv_elems(conv_elems) {}

  static inline sycl::nd_range<2>
  get_nd_range(const int rows, const int qkvz_elems) {
    const int groups_per_token =
        (qkvz_elems + elems_per_group - 1) / elems_per_group;
    sycl::range<2> local(1, group_size);
    sycl::range<2> global(LoopRows ? 1 : rows, groups_per_token);
    return sycl::nd_range<2>(global * local, local);
  }

  static inline void act_swish(float& x, float beta = 1.0f) {
    x = x / (1.0f + sycl::exp(-x * beta));
  }
  static inline void act_silu(float& x) { act_swish(x, 1.0f); }

  inline int source_state_id(const int row, const int dst_state) const {
    if (has_source_state_indices) {
      const int src = source_state_indices[row];
      if (src > 0) {
        return src;
      }
    }
    return dst_state;
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]] void
  operator()(sycl::nd_item<2> item) const {
    const int row_group = item.get_group(0);
    const int local_group_id = item.get_group(1);
    const int local_id = item.get_local_linear_id();
    const int qkvz_elems_id =
        local_group_id * elems_per_group + local_id * elems_per_item;

    if (qkvz_elems_id >= qkvz_elems) {
      return;
    }

    const int row_begin = LoopRows ? 0 : row_group;
    const int row_end = LoopRows ? rows : row_group + 1;
    for (int row = row_begin; row < row_end; ++row) {
      const int output_token = token_indices[row];
      const int dst_state = state_indices[row];
      if (output_token < 0 || output_token >= num_actual_tokens ||
          dst_state < 0) {
        continue;
      }
      const int src_state = source_state_id(row, dst_state);
      if (src_state < 0) {
        continue;
      }

      const int q_dim = head_k_dim;
      const int k_dim = head_k_dim;
      const int v_dim = head_v_dim * num_v_heads / num_k_heads;
      const int z_dim = head_v_dim * num_v_heads / num_k_heads;
      const int qkvz_dim = q_dim + k_dim + v_dim + z_dim;

      int k_heads_id = qkvz_elems_id / qkvz_dim;
      int qkvz_dim_id = qkvz_elems_id % qkvz_dim;

      if constexpr (ReorderInput) {
        if (qkvz_elems_id < num_v_heads) {
          int out_step = row * num_v_heads;
          int in_step = output_token * num_v_heads;
#pragma unroll
          for (int e = 0; e < elems_per_item; ++e) {
            b_out[out_step + qkvz_elems_id + e] =
                mixed_ba[in_step * 2 + qkvz_elems_id + e];
            a_out[out_step + qkvz_elems_id + e] =
                mixed_ba[in_step * 2 + num_v_heads + qkvz_dim_id + e];
          }
        }
      } else {
        if (qkvz_dim_id < (num_v_heads / num_k_heads)) {
          int out_step =
              row * num_v_heads + k_heads_id * num_v_heads / num_k_heads;
          int in_step = output_token * num_v_heads +
                        k_heads_id * num_v_heads / num_k_heads;
          const int ba_elems_per_item =
              sycl::min(elems_per_item, num_v_heads / num_k_heads);
#pragma unroll
          for (int e = 0; e < ba_elems_per_item; ++e) {
            b_out[out_step + qkvz_dim_id + e] =
                mixed_ba[in_step * 2 + qkvz_dim_id + e];
            a_out[out_step + qkvz_dim_id + e] = mixed_ba
                [in_step * 2 + num_v_heads / num_k_heads + qkvz_dim_id + e];
          }
        }
      }

      int mixed_qkvz_id = qkvz_elems_id;
      bool is_q = false;
      bool is_k = false;
      bool is_v = false;
      bool is_z = false;

      if (qkvz_dim_id < q_dim) {
        is_q = true;
        if constexpr (ReorderInput) {
          mixed_qkvz_id = k_heads_id * k_dim + qkvz_dim_id;
        }
      } else if (qkvz_dim_id < q_dim + k_dim) {
        is_k = true;
        if constexpr (ReorderInput) {
          mixed_qkvz_id = num_k_heads * head_k_dim + k_heads_id * k_dim +
                          qkvz_dim_id - q_dim;
        }
      } else if (qkvz_dim_id < q_dim + k_dim + v_dim) {
        is_v = true;
        if constexpr (ReorderInput) {
          mixed_qkvz_id = 2 * num_k_heads * head_k_dim + k_heads_id * v_dim +
                          qkvz_dim_id - (q_dim + k_dim);
        }
      } else {
        is_z = true;
        if constexpr (ReorderInput) {
          mixed_qkvz_id = 2 * num_k_heads * head_k_dim +
                          num_v_heads * head_v_dim + k_heads_id * z_dim +
                          qkvz_dim_id - (q_dim + k_dim + v_dim);
        }
      }

      if (is_z) {
        int z_elems_id =
            k_heads_id * z_dim + qkvz_dim_id - (q_dim + k_dim + v_dim);
#pragma unroll
        for (int e = 0; e < elems_per_item; ++e) {
          z_out[output_token * num_v_heads * head_v_dim + z_elems_id + e] =
              mixed_qkvz[output_token * qkvz_elems + mixed_qkvz_id + e];
        }
        continue;
      }

      int reordered_elems_id = 0;
      if (is_q) {
        reordered_elems_id = k_heads_id * q_dim + qkvz_dim_id;
      } else if (is_k) {
        reordered_elems_id =
            num_k_heads * q_dim + k_heads_id * k_dim + qkvz_dim_id - q_dim;
      } else if (is_v) {
        reordered_elems_id = num_k_heads * (q_dim + k_dim) +
                             k_heads_id * v_dim + qkvz_dim_id - (q_dim + k_dim);
      }

      const T* src_conv_states_ptr =
          conv_states + static_cast<int64_t>(src_state) * conv_states_stride_0;
      T* dst_conv_states_ptr =
          conv_states + static_cast<int64_t>(dst_state) * conv_states_stride_0;

      T local_weights[Width * elems_per_item];
#pragma unroll
      for (int i = 0; i < Width; ++i) {
#pragma unroll
        for (int e = 0; e < elems_per_item; ++e) {
          local_weights[Width * e + i] =
              conv_weights[(reordered_elems_id + e) * Width + i];
        }
      }

      T local_input[Width * elems_per_item];
#pragma unroll
      for (int i = 0; i < Width - 1; ++i) {
#pragma unroll
        for (int e = 0; e < elems_per_item; ++e) {
          local_input[Width * e + i] =
              src_conv_states_ptr[i * conv_elems + reordered_elems_id + e];
        }
      }
#pragma unroll
      for (int e = 0; e < elems_per_item; ++e) {
        local_input[Width * e + Width - 1] =
            mixed_qkvz[output_token * qkvz_elems + mixed_qkvz_id + e];
      }

      float res[elems_per_item];
#pragma unroll
      for (int e = 0; e < elems_per_item; ++e) {
        res[e] = conv_bias == nullptr
                     ? 0.0f
                     : static_cast<float>(conv_bias[reordered_elems_id + e]);
      }
#pragma unroll
      for (int i = 0; i < Width; ++i) {
#pragma unroll
        for (int e = 0; e < elems_per_item; ++e) {
          res[e] += static_cast<float>(local_input[Width * e + i]) *
                    static_cast<float>(local_weights[Width * e + i]);
        }
      }

      if (act_mode == ActMode::silu) {
#pragma unroll
        for (int e = 0; e < elems_per_item; ++e) {
          act_silu(res[e]);
        }
      } else if (act_mode == ActMode::swish) {
#pragma unroll
        for (int e = 0; e < elems_per_item; ++e) {
          act_swish(res[e]);
        }
      }

#pragma unroll
      for (int i = 0; i < Width - 1; ++i) {
#pragma unroll
        for (int e = 0; e < elems_per_item; ++e) {
          dst_conv_states_ptr[i * conv_elems + reordered_elems_id + e] =
              local_input[Width * e + i + 1];
        }
      }

      if (is_q) {
#pragma unroll
        for (int e = 0; e < elems_per_item; ++e) {
          q_out
              [row * num_k_heads * q_dim + k_heads_id * q_dim + qkvz_dim_id +
               e] = static_cast<T>(res[e]);
        }
      } else if (is_k) {
#pragma unroll
        for (int e = 0; e < elems_per_item; ++e) {
          k_out
              [row * num_k_heads * k_dim + k_heads_id * k_dim + qkvz_dim_id -
               q_dim + e] = static_cast<T>(res[e]);
        }
      } else if (is_v) {
#pragma unroll
        for (int e = 0; e < elems_per_item; ++e) {
          v_out
              [row * num_k_heads * v_dim + k_heads_id * v_dim + qkvz_dim_id -
               (q_dim + k_dim) + e] = static_cast<T>(res[e]);
        }
      }
    }
  }

 private:
  T* q_out;
  T* k_out;
  T* v_out;
  T* z_out;
  T* b_out;
  T* a_out;
  const T* mixed_qkvz;
  const T* mixed_ba;
  const T* conv_weights;
  const T* conv_bias;
  T* conv_states;
  const int conv_states_stride_0;
  const int* token_indices;
  const int* state_indices;
  const int* source_state_indices;
  const bool has_source_state_indices;
  const ActMode act_mode;
  const int rows;
  const int num_actual_tokens;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
  const int qkvz_elems;
  const int conv_elems;
};

template <typename T, typename StateT, int k_bucket_size, bool LoopRows = false>
struct gated_delta_rule_indexed_decode_kernel {
  static constexpr int sub_group_size = 32;
  static constexpr int group_size = 256;
  static constexpr int sg_per_group = group_size / sub_group_size;
  static constexpr int v_dim_per_sg = 4;
  static constexpr int v_dim_per_group = v_dim_per_sg * sg_per_group;
  static constexpr float eps = 0.000001f;

  gated_delta_rule_indexed_decode_kernel(
      T* core_attn_out,
      const T* q,
      const T* k,
      const T* v,
      const T* b,
      const T* a,
      const float* A_log,
      const T* dt_bias,
      StateT* ssm_state,
      const int ssm_state_stride_0,
      const int* token_indices,
      const int* state_indices,
      const int* source_state_indices,
      const bool has_source_state_indices,
      const int rows,
      const int num_actual_tokens,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim)
      : core_attn_out(core_attn_out),
        q(q),
        k(k),
        v(v),
        b(b),
        a(a),
        A_log(A_log),
        dt_bias(dt_bias),
        ssm_state(ssm_state),
        ssm_state_stride_0(ssm_state_stride_0),
        token_indices(token_indices),
        state_indices(state_indices),
        source_state_indices(source_state_indices),
        has_source_state_indices(has_source_state_indices),
        rows(rows),
        num_actual_tokens(num_actual_tokens),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim) {}

  static inline sycl::nd_range<3>
  get_nd_range(const int rows, const int num_v_heads, const int head_v_dim) {
    int num_v_bucket = (head_v_dim + v_dim_per_group - 1) / v_dim_per_group;
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(LoopRows ? 1 : rows, num_v_heads, num_v_bucket);
    return sycl::nd_range<3>(global * local, local);
  }

  static inline float act_sigmoid(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
  }

  static inline float
  act_softplus(float x, float beta = 1.0f, float threshold = 20.0f) {
    if (beta * x < threshold) {
      return sycl::log(1.0f + sycl::exp(beta * x)) / beta;
    }
    return x;
  }

  inline int source_state_id(const int row, const int dst_state) const {
    if (has_source_state_indices) {
      const int src = source_state_indices[row];
      if (src > 0) {
        return src;
      }
    }
    return dst_state;
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]] void
  operator()(sycl::nd_item<3> item) const {
    const int row_group = item.get_group(0);
    const int num_v_heads_id = item.get_group(1);
    const int v_bucket_id = item.get_group(2);

    auto sg = item.get_sub_group();
    const int sg_id = sg.get_group_id();
    const int sg_local_id = sg.get_local_id();

    const int kv_ratio = num_v_heads / num_k_heads;
    const int head_v_dim_id =
        v_bucket_id * v_dim_per_group + sg_id * v_dim_per_sg;
    if (head_v_dim_id >= head_v_dim) {
      return;
    }

    const int row_begin = LoopRows ? 0 : row_group;
    const int row_end = LoopRows ? rows : row_group + 1;
    for (int row = row_begin; row < row_end; ++row) {
      const int output_token = token_indices[row];
      const int dst_state = state_indices[row];
      if (output_token < 0 || output_token >= num_actual_tokens ||
          dst_state < 0) {
        continue;
      }
      const int src_state = source_state_id(row, dst_state);
      if (src_state < 0) {
        continue;
      }

      const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_k_dim));
      const float A_log_local = -sycl::exp(A_log[num_v_heads_id]);
      const float dt_bias_local = static_cast<float>(dt_bias[num_v_heads_id]);

      float state_local[v_dim_per_sg * k_bucket_size];
      float q_local[k_bucket_size];
      float k_local[k_bucket_size];
      float v_local[v_dim_per_sg];

      const StateT* src_state_ptr =
          ssm_state + static_cast<int64_t>(src_state) * ssm_state_stride_0 +
          num_v_heads_id * head_k_dim * head_v_dim;
      StateT* dst_state_ptr =
          ssm_state + static_cast<int64_t>(dst_state) * ssm_state_stride_0 +
          num_v_heads_id * head_k_dim * head_v_dim;

#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] =
              static_cast<float>(src_state_ptr
                                     [(k_bucket_size * sg_local_id + i) +
                                      (head_v_dim_id + j) * head_k_dim]);
        }
      }

      const float b_local =
          static_cast<float>(b[row * num_v_heads + num_v_heads_id]);
      const float beta = act_sigmoid(b_local);
      const float a_local =
          static_cast<float>(a[row * num_v_heads + num_v_heads_id]) +
          dt_bias_local;
      const float g = sycl::exp(A_log_local * act_softplus(a_local));

      float q_sum = 0.0f;
      float k_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] = static_cast<float>(
            q[row * num_k_heads * head_k_dim +
              (num_v_heads_id / kv_ratio) * head_k_dim +
              (k_bucket_size * sg_local_id + i)]);
        k_local[i] = static_cast<float>(
            k[row * num_k_heads * head_k_dim +
              (num_v_heads_id / kv_ratio) * head_k_dim +
              (k_bucket_size * sg_local_id + i)]);
        q_sum += q_local[i] * q_local[i];
        k_sum += k_local[i] * k_local[i];
      }
      q_sum = sycl::reduce_over_group(sg, q_sum, sycl::plus<>());
      k_sum = sycl::reduce_over_group(sg, k_sum, sycl::plus<>());
      q_sum += eps;
      k_sum += eps;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] /= sycl::sqrt(q_sum);
        q_local[i] *= scale;
        k_local[i] /= sycl::sqrt(k_sum);
      }

      float kv_mem[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = 0.0f;
      }

#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] *= g;
          kv_mem[j] += state_local[j * k_bucket_size + i] * k_local[i];
        }
      }
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = sycl::reduce_over_group(sg, kv_mem[i], sycl::plus<>());
      }

#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        v_local[i] = static_cast<float>(
            v[row * num_v_heads * head_v_dim + num_v_heads_id * head_v_dim +
              head_v_dim_id + i]);
      }

      float delta[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        delta[i] = (v_local[i] - kv_mem[i]) * beta;
      }

      float res[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] += k_local[i] * delta[j];
          res[j] += state_local[j * k_bucket_size + i] * q_local[i];
        }
      }
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = sycl::reduce_over_group(sg, res[i], sycl::plus<>());
      }

      if (sg_local_id == 0) {
#pragma unroll
        for (int i = 0; i < v_dim_per_sg; ++i) {
          core_attn_out
              [output_token * num_v_heads * head_v_dim +
               num_v_heads_id * head_v_dim + head_v_dim_id + i] =
                  static_cast<T>(res[i]);
        }
      }

#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          dst_state_ptr
              [(k_bucket_size * sg_local_id + i) +
               (head_v_dim_id + j) * head_k_dim] =
                  static_cast<StateT>(state_local[j * k_bucket_size + i]);
        }
      }
    }
  }

 private:
  T* core_attn_out;
  const T* q;
  const T* k;
  const T* v;
  const T* b;
  const T* a;
  const float* A_log;
  const T* dt_bias;
  StateT* ssm_state;
  const int ssm_state_stride_0;
  const int* token_indices;
  const int* state_indices;
  const int* source_state_indices;
  const bool has_source_state_indices;
  const int rows;
  const int num_actual_tokens;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
};

template <typename T, typename StateT, int k_bucket_size>
struct gated_delta_rule_spec_kernel {
  static constexpr int sub_group_size = 32;
  static constexpr int group_size = 256;
  static constexpr int sg_per_group = group_size / sub_group_size;
  static constexpr int v_dim_per_sg = 4;
  static constexpr int v_dim_per_group = v_dim_per_sg * sg_per_group;
  static constexpr float eps = 0.000001f;

  gated_delta_rule_spec_kernel(
      T* core_attn_out,
      const T* q,
      const T* k,
      const T* v,
      const T* b,
      const T* a,
      const float* A_log,
      const T* dt_bias,
      StateT* ssm_state,
      const int ssm_state_stride_0,
      const int* spec_token_indices,
      const int* query_start_loc,
      const int* state_indices,
      const int* num_accepted_tokens,
      const int state_stride_0,
      const int state_stride_1,
      const int accepted_stride_0,
      const bool has_num_accepted_tokens,
      const int num_spec_decodes,
      const int total_spec_tokens,
      const int num_actual_tokens,
      const int state_cols,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim,
      const bool prefix_base_state)
      : core_attn_out(core_attn_out),
        q(q),
        k(k),
        v(v),
        b(b),
        a(a),
        A_log(A_log),
        dt_bias(dt_bias),
        ssm_state(ssm_state),
        ssm_state_stride_0(ssm_state_stride_0),
        spec_token_indices(spec_token_indices),
        query_start_loc(query_start_loc),
        state_indices(state_indices),
        num_accepted_tokens(num_accepted_tokens),
        state_stride_0(state_stride_0),
        state_stride_1(state_stride_1),
        accepted_stride_0(accepted_stride_0),
        has_num_accepted_tokens(has_num_accepted_tokens),
        num_spec_decodes(num_spec_decodes),
        total_spec_tokens(total_spec_tokens),
        num_actual_tokens(num_actual_tokens),
        state_cols(state_cols),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim),
        prefix_base_state(prefix_base_state) {}

  static inline sycl::nd_range<3> get_nd_range(
      const int batch_size,
      const int num_v_heads,
      const int head_v_dim) {
    int num_v_bucket = (head_v_dim + v_dim_per_group - 1) / v_dim_per_group;
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(batch_size, num_v_heads, num_v_bucket);
    return sycl::nd_range<3>(global * local, local);
  }

  static inline float act_sigmoid(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
  }

  static inline float
  act_softplus(float x, float beta = 1.0f, float threshold = 20.0f) {
    if (beta * x < threshold) {
      return sycl::log(1.0f + sycl::exp(beta * x)) / beta;
    }
    return x;
  }

  inline int source_state_id(const int batch_id) const {
    int offset = 0;
    if (has_num_accepted_tokens) {
      offset = num_accepted_tokens[batch_id * accepted_stride_0] - 1;
      offset = sycl::max(0, sycl::min(offset, state_cols - 1));
    }
    return state_indices[batch_id * state_stride_0 + offset * state_stride_1];
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]] void
  operator()(sycl::nd_item<3> item) const {
    const int batch_id = item.get_group(0);
    const int num_v_heads_id = item.get_group(1);
    const int v_bucket_id = item.get_group(2);

    auto sg = item.get_sub_group();
    const int sg_id = sg.get_group_id();
    const int sg_local_id = sg.get_local_id();

    const int kv_ratio = num_v_heads / num_k_heads;
    const int head_v_dim_id =
        v_bucket_id * v_dim_per_group + sg_id * v_dim_per_sg;
    if (head_v_dim_id >= head_v_dim || batch_id >= num_spec_decodes) {
      return;
    }

    const int base_state_id = source_state_id(batch_id);
    if (base_state_id <= 0) {
      return;
    }

    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_k_dim));
    float A_log_local = -sycl::exp(A_log[num_v_heads_id]);
    const float dt_bias_local = static_cast<float>(dt_bias[num_v_heads_id]);

    float state_local[v_dim_per_sg * k_bucket_size];
    float q_local[k_bucket_size];
    float k_local[k_bucket_size];
    float v_local[v_dim_per_sg];

    StateT* ssm_state_ptr =
        ssm_state + static_cast<int64_t>(base_state_id) * ssm_state_stride_0 +
        num_v_heads_id * head_k_dim * head_v_dim;

    for (int j = 0; j < v_dim_per_sg; ++j) {
      for (int i = 0; i < k_bucket_size; ++i) {
        state_local[j * k_bucket_size + i] = static_cast<float>(
            ssm_state_ptr[(k_bucket_size * sg_local_id + i) +
                          (head_v_dim_id + j) * head_k_dim]);
      }
    }

    const int seq_start_offset = query_start_loc[batch_id];
    const int seq_end_offset = query_start_loc[batch_id + 1];
    if (seq_end_offset <= seq_start_offset) {
      return;
    }

    for (int t = seq_start_offset; t < seq_end_offset; ++t) {
      const int spec_pos = t - seq_start_offset;
      if (t >= total_spec_tokens || spec_pos >= state_cols) {
        break;
      }
      const int output_token_id = spec_token_indices[t];
      if (output_token_id < 0 || output_token_id >= num_actual_tokens) {
        continue;
      }

      const float b_local =
          static_cast<float>(b[t * num_v_heads + num_v_heads_id]);
      const float beta = act_sigmoid(b_local);
      const float a_local =
          static_cast<float>(a[t * num_v_heads + num_v_heads_id]) +
          dt_bias_local;
      const float g = sycl::exp(A_log_local * act_softplus(a_local));

      float q_sum = 0.0f;
      float k_sum = 0.0f;
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] =
            static_cast<float>(
                q[t * num_k_heads * head_k_dim +
                  (num_v_heads_id / kv_ratio) * head_k_dim +
                  (k_bucket_size * sg_local_id + i)]);
        k_local[i] =
            static_cast<float>(
                k[t * num_k_heads * head_k_dim +
                  (num_v_heads_id / kv_ratio) * head_k_dim +
                  (k_bucket_size * sg_local_id + i)]);
        q_sum += q_local[i] * q_local[i];
        k_sum += k_local[i] * k_local[i];
      }
      q_sum = sycl::reduce_over_group(sg, q_sum, sycl::plus<>());
      k_sum = sycl::reduce_over_group(sg, k_sum, sycl::plus<>());
      q_sum += eps;
      k_sum += eps;
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] /= sycl::sqrt(q_sum);
        q_local[i] *= scale;
        k_local[i] /= sycl::sqrt(k_sum);
      }

      float kv_mem[v_dim_per_sg];
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = 0.0f;
      }

      for (int j = 0; j < v_dim_per_sg; ++j) {
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] *= g;
          kv_mem[j] += state_local[j * k_bucket_size + i] * k_local[i];
        }
      }
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = sycl::reduce_over_group(sg, kv_mem[i], sycl::plus<>());
      }

      for (int i = 0; i < v_dim_per_sg; ++i) {
        v_local[i] = static_cast<float>(
            v[t * num_v_heads * head_v_dim + num_v_heads_id * head_v_dim +
              head_v_dim_id + i]);
      }

      float delta[v_dim_per_sg];
      for (int i = 0; i < v_dim_per_sg; ++i) {
        delta[i] = (v_local[i] - kv_mem[i]) * beta;
      }

      float res[v_dim_per_sg];
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = 0.0f;
      }
      for (int j = 0; j < v_dim_per_sg; ++j) {
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] += k_local[i] * delta[j];
          res[j] += state_local[j * k_bucket_size + i] * q_local[i];
        }
      }
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = sycl::reduce_over_group(sg, res[i], sycl::plus<>());
      }

      if (sg_local_id == 0) {
        for (int i = 0; i < v_dim_per_sg; ++i) {
          core_attn_out
              [output_token_id * num_v_heads * head_v_dim +
               num_v_heads_id * head_v_dim + head_v_dim_id + i] =
                  static_cast<T>(res[i]);
        }
      }

      int dst_col = spec_pos;
      if (prefix_base_state) {
        dst_col = spec_pos + 1;
        if (dst_col >= state_cols) {
          continue;
        }
      }
      const int dst_state_id =
          state_indices[batch_id * state_stride_0 + dst_col * state_stride_1];
      if (dst_state_id > 0) {
        StateT* dst_state_ptr =
            ssm_state +
            static_cast<int64_t>(dst_state_id) * ssm_state_stride_0 +
            num_v_heads_id * head_k_dim * head_v_dim;
        for (int j = 0; j < v_dim_per_sg; ++j) {
          for (int i = 0; i < k_bucket_size; ++i) {
            dst_state_ptr[(k_bucket_size * sg_local_id + i) +
                          (head_v_dim_id + j) * head_k_dim] =
                static_cast<StateT>(state_local[j * k_bucket_size + i]);
          }
        }
      }
    }
  }

 private:
  T* core_attn_out;
  const T* q;
  const T* k;
  const T* v;
  const T* b;
  const T* a;
  const float* A_log;
  const T* dt_bias;
  StateT* ssm_state;
  const int ssm_state_stride_0;
  const int* spec_token_indices;
  const int* query_start_loc;
  const int* state_indices;
  const int* num_accepted_tokens;
  const int state_stride_0;
  const int state_stride_1;
  const int accepted_stride_0;
  const bool has_num_accepted_tokens;
  const int num_spec_decodes;
  const int total_spec_tokens;
  const int num_actual_tokens;
  const int state_cols;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
  const bool prefix_base_state;
};

template <
    typename T,
    int Width>
struct gdn_replayssm_stage_conv_kernel {
  static constexpr int group_size = 256;
  static constexpr int elems_per_item = 4;
  static constexpr int elems_per_group = group_size * elems_per_item;

  gdn_replayssm_stage_conv_kernel(
      T* q_out,
      T* k_out,
      T* v_out,
      T* a_out,
      T* b_out,
      const T* mixed_qkv,
      const int64_t mixed_stride_0,
      const int64_t mixed_stride_1,
      const T* a_src,
      const int64_t a_stride_0,
      const int64_t a_stride_1,
      const T* b_src,
      const int64_t b_stride_0,
      const int64_t b_stride_1,
      T* conv_state,
      const int64_t conv_stride_0,
      const int64_t conv_stride_1,
      const int64_t conv_stride_2,
      const T* conv_weights,
      const int64_t weight_stride_0,
      const int64_t weight_stride_1,
      const T* conv_bias,
      T* conv_pending,
      const int64_t pending_stride_0,
      const int64_t pending_stride_1,
      const int64_t pending_stride_2,
      const int* spec_token_indices,
      const int* query_start_loc,
      const int64_t* state_indices,
      const ActMode& act_mode,
      const int rows,
      const int total_spec_tokens,
      const int num_actual_tokens,
      const int max_spec_len,
      const int num_slots,
      const int state_len,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim,
      const int conv_dim,
      const int null_block_id)
      : q_out(q_out),
        k_out(k_out),
        v_out(v_out),
        a_out(a_out),
        b_out(b_out),
        mixed_qkv(mixed_qkv),
        mixed_stride_0(mixed_stride_0),
        mixed_stride_1(mixed_stride_1),
        a_src(a_src),
        a_stride_0(a_stride_0),
        a_stride_1(a_stride_1),
        b_src(b_src),
        b_stride_0(b_stride_0),
        b_stride_1(b_stride_1),
        conv_state(conv_state),
        conv_stride_0(conv_stride_0),
        conv_stride_1(conv_stride_1),
        conv_stride_2(conv_stride_2),
        conv_weights(conv_weights),
        weight_stride_0(weight_stride_0),
        weight_stride_1(weight_stride_1),
        conv_bias(conv_bias),
        conv_pending(conv_pending),
        pending_stride_0(pending_stride_0),
        pending_stride_1(pending_stride_1),
        pending_stride_2(pending_stride_2),
        spec_token_indices(spec_token_indices),
        query_start_loc(query_start_loc),
        state_indices(state_indices),
        act_mode(act_mode),
        rows(rows),
        total_spec_tokens(total_spec_tokens),
        num_actual_tokens(num_actual_tokens),
        max_spec_len(max_spec_len),
        num_slots(num_slots),
        state_len(state_len),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim),
        conv_dim(conv_dim),
        null_block_id(null_block_id) {}

  static inline sycl::nd_range<3> get_nd_range(
      const int rows,
      const int max_spec_len,
      const int conv_dim) {
    const int dim_groups = (conv_dim + elems_per_group - 1) / elems_per_group;
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(rows, max_spec_len, dim_groups);
    return sycl::nd_range<3>(global * local, local);
  }

  static inline void act_swish(float& x, float beta = 1.0f) {
    x = x / (1.0f + sycl::exp(-x * beta));
  }
  static inline void act_silu(float& x) { act_swish(x, 1.0f); }

  inline bool valid_source_token(const int token) const {
    return token >= 0 && token < num_actual_tokens;
  }

  inline T load_raw(const int source_token, const int dim) const {
    if (!valid_source_token(source_token) || dim < 0 || dim >= conv_dim) {
      return T(0);
    }
    return mixed_qkv[static_cast<int64_t>(source_token) * mixed_stride_0 +
                     static_cast<int64_t>(dim) * mixed_stride_1];
  }

  inline T load_sequence_value(
      const int slot,
      const bool valid_slot,
      const int seq_start,
      const int seq_len,
      const int spec_pos,
      const int dim,
      const int rel_pos) const {
    if (rel_pos < 0) {
      // ReplaySSM keeps the active causal-conv history in the first
      // Width-1 columns of conv_state.  Do not read from the physical tail:
      // Qwen GDN conv_state can have an extra column, while commit/fallback
      // both treat columns [0, Width-2] as the window to shift.
      const int state_pos = (Width - 1) + rel_pos;
      if (!valid_slot || state_pos < 0 || state_pos >= state_len) {
        return T(0);
      }
      return conv_state[static_cast<int64_t>(slot) * conv_stride_0 +
                        static_cast<int64_t>(dim) * conv_stride_1 +
                        static_cast<int64_t>(state_pos) * conv_stride_2];
    }
    if (rel_pos >= seq_len) {
      return T(0);
    }
    const int compact_token = seq_start + rel_pos;
    if (compact_token < 0 || compact_token >= total_spec_tokens) {
      return T(0);
    }
    return load_raw(spec_token_indices[compact_token], dim);
  }

  inline void store_pending(
      const bool valid_slot,
      const int slot,
      const int spec_pos,
      const int dim,
      const T value) const {
    if (!valid_slot || spec_pos < 0 || spec_pos >= max_spec_len ||
        dim < 0 || dim >= conv_dim) {
      return;
    }
    conv_pending[static_cast<int64_t>(slot) * pending_stride_0 +
                 static_cast<int64_t>(spec_pos) * pending_stride_1 +
                 static_cast<int64_t>(dim) * pending_stride_2] = value;
  }

  [[sycl::reqd_sub_group_size(32)]] void
  operator()(sycl::nd_item<3> item) const {
    const int row = item.get_group(0);
    const int spec_pos = item.get_group(1);
    const int dim_base =
        item.get_group(2) * elems_per_group +
        item.get_local_linear_id() * elems_per_item;

    if (row >= rows || spec_pos >= max_spec_len || dim_base >= conv_dim) {
      return;
    }

    const int seq_start = query_start_loc[row];
    const int seq_end = query_start_loc[row + 1];
    const int seq_len = seq_end > seq_start ? seq_end - seq_start : 0;
    const bool valid_token_pos = spec_pos < seq_len;
    const int compact_token = seq_start + spec_pos;
    const int source_token =
        valid_token_pos && compact_token < total_spec_tokens
            ? spec_token_indices[compact_token]
            : -1;
    const bool valid_source = valid_source_token(source_token);

    const int64_t slot64 = state_indices[row];
    const int slot = static_cast<int>(slot64);
    const bool valid_slot =
        slot64 > static_cast<int64_t>(null_block_id) && slot >= 0 &&
        slot < num_slots;

#pragma unroll
    for (int e = 0; e < elems_per_item; ++e) {
      const int dim = dim_base + e;
      if (dim >= conv_dim) {
        continue;
      }

      const T raw = valid_source ? load_raw(source_token, dim) : T(0);
      store_pending(valid_slot, slot, spec_pos, dim, raw);

      if (valid_token_pos && dim < num_v_heads &&
          compact_token < total_spec_tokens) {
        const T a_value =
            valid_source
                ? a_src[static_cast<int64_t>(source_token) * a_stride_0 +
                        static_cast<int64_t>(dim) * a_stride_1]
                : T(0);
        const T b_value =
            valid_source
                ? b_src[static_cast<int64_t>(source_token) * b_stride_0 +
                        static_cast<int64_t>(dim) * b_stride_1]
                : T(0);
        a_out[static_cast<int64_t>(compact_token) * num_v_heads + dim] =
            a_value;
        b_out[static_cast<int64_t>(compact_token) * num_v_heads + dim] =
            b_value;
      }

      if (!valid_token_pos || compact_token >= total_spec_tokens) {
        continue;
      }

      float res =
          conv_bias == nullptr ? 0.0f : static_cast<float>(conv_bias[dim]);
#pragma unroll
      for (int i = 0; i < Width; ++i) {
        const int rel_pos = spec_pos - (Width - 1 - i);
        const T x = load_sequence_value(
            slot, valid_slot, seq_start, seq_len, spec_pos, dim, rel_pos);
        const T w = conv_weights[static_cast<int64_t>(dim) * weight_stride_0 +
                                 static_cast<int64_t>(i) * weight_stride_1];
        // Match causal_conv1d_update: BF16/FP16 rounds each product before
        // accumulation into FP32. Promoting both operands first changes Q/K/V
        // by one or two ULPs and has failed endpoint canaries historically.
        res += static_cast<float>(T(x * w));
      }

      if (act_mode == ActMode::silu) {
        act_silu(res);
      } else if (act_mode == ActMode::swish) {
        act_swish(res);
      }

      const int q_total = num_k_heads * head_k_dim;
      const int k_total = q_total;
      const int v_total = num_v_heads * head_v_dim;
      if (dim < q_total) {
        q_out[static_cast<int64_t>(compact_token) * q_total + dim] =
            static_cast<T>(res);
      } else if (dim < q_total + k_total) {
        k_out[static_cast<int64_t>(compact_token) * k_total +
              (dim - q_total)] = static_cast<T>(res);
      } else if (dim < q_total + k_total + v_total) {
        v_out[static_cast<int64_t>(compact_token) * v_total +
              (dim - q_total - k_total)] = static_cast<T>(res);
      }
    }
  }

 private:
  T* q_out;
  T* k_out;
  T* v_out;
  T* a_out;
  T* b_out;
  const T* mixed_qkv;
  const int64_t mixed_stride_0;
  const int64_t mixed_stride_1;
  const T* a_src;
  const int64_t a_stride_0;
  const int64_t a_stride_1;
  const T* b_src;
  const int64_t b_stride_0;
  const int64_t b_stride_1;
  T* conv_state;
  const int64_t conv_stride_0;
  const int64_t conv_stride_1;
  const int64_t conv_stride_2;
  const T* conv_weights;
  const int64_t weight_stride_0;
  const int64_t weight_stride_1;
  const T* conv_bias;
  T* conv_pending;
  const int64_t pending_stride_0;
  const int64_t pending_stride_1;
  const int64_t pending_stride_2;
  const int* spec_token_indices;
  const int* query_start_loc;
  const int64_t* state_indices;
  const ActMode act_mode;
  const int rows;
  const int total_spec_tokens;
  const int num_actual_tokens;
  const int max_spec_len;
  const int num_slots;
  const int state_len;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
  const int conv_dim;
  const int null_block_id;
};

template <typename T, int Width>
void gdn_replayssm_stage_conv_launcher(
    sycl::queue& queue,
    torch::Tensor& q,
    torch::Tensor& k,
    torch::Tensor& v,
    torch::Tensor& a_out,
    torch::Tensor& b_out,
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& a,
    const torch::Tensor& b,
    torch::Tensor& conv_state,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    torch::Tensor& conv_pending,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const ActMode& act_mode,
    const int rows,
    const int num_actual_tokens,
    const int max_spec_len,
    const int null_block_id) {
  using KERNEL = gdn_replayssm_stage_conv_kernel<T, Width>;
  auto range =
      KERNEL::get_nd_range(rows, max_spec_len, conv_weights.size(0));
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(q.data_ptr()),
        reinterpret_cast<T*>(k.data_ptr()),
        reinterpret_cast<T*>(v.data_ptr()),
        reinterpret_cast<T*>(a_out.data_ptr()),
        reinterpret_cast<T*>(b_out.data_ptr()),
        reinterpret_cast<const T*>(mixed_qkv.data_ptr()),
        mixed_qkv.stride(0),
        mixed_qkv.stride(1),
        reinterpret_cast<const T*>(a.data_ptr()),
        a.stride(0),
        a.stride(1),
        reinterpret_cast<const T*>(b.data_ptr()),
        b.stride(0),
        b.stride(1),
        reinterpret_cast<T*>(conv_state.data_ptr()),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        reinterpret_cast<const T*>(conv_weights.data_ptr()),
        conv_weights.stride(0),
        conv_weights.stride(1),
        conv_bias.has_value() ? reinterpret_cast<const T*>(conv_bias->data_ptr())
                              : nullptr,
        reinterpret_cast<T*>(conv_pending.data_ptr()),
        conv_pending.stride(0),
        conv_pending.stride(1),
        conv_pending.stride(2),
        reinterpret_cast<const int*>(spec_token_indices.data_ptr()),
        reinterpret_cast<const int*>(query_start_loc.data_ptr()),
        reinterpret_cast<const int64_t*>(state_indices.data_ptr()),
        act_mode,
        rows,
        spec_token_indices.numel(),
        num_actual_tokens,
        max_spec_len,
        conv_state.size(0),
        conv_state.size(2),
        q.size(2),
        q.size(3),
        v.size(2),
        v.size(3),
        conv_weights.size(0),
        null_block_id);
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void gdn_replayssm_stage_conv(
    sycl::queue& queue,
    torch::Tensor& q,
    torch::Tensor& k,
    torch::Tensor& v,
    torch::Tensor& a_out,
    torch::Tensor& b_out,
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& a,
    const torch::Tensor& b,
    torch::Tensor& conv_state,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    torch::Tensor& conv_pending,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const ActMode& act_mode,
    const int rows,
    const int num_actual_tokens,
    const int max_spec_len,
    const int null_block_id) {
#define REPLAY_STAGE_WIDTH_CASE(width_value)                              \
  gdn_replayssm_stage_conv_launcher<T, width_value>(                      \
      queue, q, k, v, a_out, b_out, mixed_qkv, a, b, conv_state,          \
      conv_weights, conv_bias, conv_pending, spec_token_indices,          \
      query_start_loc, state_indices, act_mode, rows, num_actual_tokens,  \
      max_spec_len, null_block_id)

  switch (conv_weights.size(1)) {
    case 1:
      REPLAY_STAGE_WIDTH_CASE(1);
      break;
    case 2:
      REPLAY_STAGE_WIDTH_CASE(2);
      break;
    case 3:
      REPLAY_STAGE_WIDTH_CASE(3);
      break;
    case 4:
      REPLAY_STAGE_WIDTH_CASE(4);
      break;
    case 5:
      REPLAY_STAGE_WIDTH_CASE(5);
      break;
    default:
      TORCH_CHECK(false, "Unsupported ReplaySSM conv width: ",
                  conv_weights.size(1));
  }
#undef REPLAY_STAGE_WIDTH_CASE
}

template <
    typename T,
    typename StateT,
    int k_bucket_size,
    int Width,
    bool ReorderInput>
struct gdn_spec_fused_kernel {
  static constexpr int sub_group_size = 32;
  static constexpr int group_size = 256;
  static constexpr int sg_per_group = group_size / sub_group_size;
  static constexpr int v_dim_per_sg = 4;
  static constexpr int v_dim_per_group = v_dim_per_sg * sg_per_group;
  static constexpr float eps = 0.000001f;

  gdn_spec_fused_kernel(
      T* core_attn_out,
      T* z_out,
      const T* mixed_qkvz,
      const T* mixed_ba,
      const T* conv_weights,
      const T* conv_bias,
      const ActMode& act_mode,
      const float* A_log,
      const T* dt_bias,
      T* conv_states,
      const int conv_states_stride_0,
      StateT* ssm_state,
      const int ssm_state_stride_0,
      const int* spec_token_indices,
      const int* query_start_loc,
      const int* state_indices,
      const int* num_accepted_tokens,
      const int state_stride_0,
      const int state_stride_1,
      const int accepted_stride_0,
      const bool has_num_accepted_tokens,
      const int num_spec_decodes,
      const int total_spec_tokens,
      const int num_actual_tokens,
      const int state_cols,
      const int state_len,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim,
      const int qkvz_elems,
      const int conv_elems)
      : core_attn_out(core_attn_out),
        z_out(z_out),
        mixed_qkvz(mixed_qkvz),
        mixed_ba(mixed_ba),
        conv_weights(conv_weights),
        conv_bias(conv_bias),
        act_mode(act_mode),
        A_log(A_log),
        dt_bias(dt_bias),
        conv_states(conv_states),
        conv_states_stride_0(conv_states_stride_0),
        ssm_state(ssm_state),
        ssm_state_stride_0(ssm_state_stride_0),
        spec_token_indices(spec_token_indices),
        query_start_loc(query_start_loc),
        state_indices(state_indices),
        num_accepted_tokens(num_accepted_tokens),
        state_stride_0(state_stride_0),
        state_stride_1(state_stride_1),
        accepted_stride_0(accepted_stride_0),
        has_num_accepted_tokens(has_num_accepted_tokens),
        num_spec_decodes(num_spec_decodes),
        total_spec_tokens(total_spec_tokens),
        num_actual_tokens(num_actual_tokens),
        state_cols(state_cols),
        state_len(state_len),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim),
        qkvz_elems(qkvz_elems),
        conv_elems(conv_elems) {}

  static inline sycl::nd_range<3> get_nd_range(
      const int rows,
      const int num_v_heads,
      const int head_v_dim) {
    int num_v_bucket = (head_v_dim + v_dim_per_group - 1) / v_dim_per_group;
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(rows, num_v_heads, num_v_bucket);
    return sycl::nd_range<3>(global * local, local);
  }

  static inline float act_sigmoid(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
  }

  static inline float
  act_softplus(float x, float beta = 1.0f, float threshold = 20.0f) {
    if (beta * x < threshold) {
      return sycl::log(1.0f + sycl::exp(beta * x)) / beta;
    }
    return x;
  }

  static inline void act_swish(float& x, float beta = 1.0f) {
    x = x / (1.0f + sycl::exp(-x * beta));
  }
  static inline void act_silu(float& x) { act_swish(x, 1.0f); }

  inline int source_state_id(const int row) const {
    int offset = 0;
    if (has_num_accepted_tokens) {
      offset = num_accepted_tokens[row * accepted_stride_0] - 1;
      offset = sycl::max(0, sycl::min(offset, state_cols - 1));
    }
    return state_indices[row * state_stride_0 + offset * state_stride_1];
  }

  inline int mixed_qkvz_index(const int conv_elem) const {
    const int q_dim = head_k_dim;
    const int k_dim = head_k_dim;
    const int v_dim = head_v_dim * num_v_heads / num_k_heads;
    const int qkvz_dim =
        q_dim + k_dim + v_dim + head_v_dim * num_v_heads / num_k_heads;
    if (conv_elem < num_k_heads * q_dim) {
      const int head = conv_elem / q_dim;
      const int dim = conv_elem % q_dim;
      if constexpr (ReorderInput) {
        return head * q_dim + dim;
      } else {
        return head * qkvz_dim + dim;
      }
    }
    if (conv_elem < num_k_heads * (q_dim + k_dim)) {
      const int local = conv_elem - num_k_heads * q_dim;
      const int head = local / k_dim;
      const int dim = local % k_dim;
      if constexpr (ReorderInput) {
        return num_k_heads * q_dim + head * k_dim + dim;
      } else {
        return head * qkvz_dim + q_dim + dim;
      }
    }
    const int local = conv_elem - num_k_heads * (q_dim + k_dim);
    const int head = local / v_dim;
    const int dim = local % v_dim;
    if constexpr (ReorderInput) {
      return 2 * num_k_heads * q_dim + head * v_dim + dim;
    } else {
      return head * qkvz_dim + q_dim + k_dim + dim;
    }
  }

  inline int mixed_z_index(const int k_head, const int z_local) const {
    const int q_dim = head_k_dim;
    const int k_dim = head_k_dim;
    const int v_dim = head_v_dim * num_v_heads / num_k_heads;
    const int qkvz_dim = q_dim + k_dim + v_dim + v_dim;
    if constexpr (ReorderInput) {
      return 2 * num_k_heads * q_dim + num_v_heads * head_v_dim +
             k_head * v_dim + z_local;
    } else {
      return k_head * qkvz_dim + q_dim + k_dim + v_dim + z_local;
    }
  }

  inline T load_raw_value(
      const int row,
      const int source_state,
      const int seq_start,
      const int seq_pos,
      const int conv_elem) const {
    if (seq_pos < 0) {
      const int base_pos = (Width - 1) + seq_pos;
      if (source_state <= 0 || base_pos < 0 || base_pos >= state_len) {
        return T(0);
      }
      return conv_states[static_cast<int64_t>(source_state) *
                             conv_states_stride_0 +
                         base_pos * conv_elems + conv_elem];
    }
    const int compact_token = seq_start + seq_pos;
    if (compact_token < 0 || compact_token >= total_spec_tokens ||
        compact_token >= query_start_loc[row + 1]) {
      return T(0);
    }
    const int output_token = spec_token_indices[compact_token];
    if (output_token < 0 || output_token >= num_actual_tokens) {
      return T(0);
    }
    return mixed_qkvz[output_token * qkvz_elems +
                      mixed_qkvz_index(conv_elem)];
  }

  inline T conv_project(
      const int row,
      const int source_state,
      const int seq_start,
      const int spec_pos,
      const int conv_elem) const {
    float res = conv_bias == nullptr
        ? 0.0f
        : static_cast<float>(conv_bias[conv_elem]);
#pragma unroll
    for (int i = 0; i < Width; ++i) {
      const int seq_pos = spec_pos - (Width - 1 - i);
      const T x =
          load_raw_value(row, source_state, seq_start, seq_pos, conv_elem);
      res += static_cast<float>(x) *
             static_cast<float>(conv_weights[conv_elem * Width + i]);
    }
    if (act_mode == ActMode::silu) {
      act_silu(res);
    } else if (act_mode == ActMode::swish) {
      act_swish(res);
    }
    return static_cast<T>(res);
  }

  inline void store_conv_state_elem(
      const int row,
      const int source_state,
      const int dst_state,
      const int seq_start,
      const int spec_pos,
      const int conv_elem) const {
    if (dst_state <= 0) {
      return;
    }
#pragma unroll
    for (int state_pos = 0; state_pos < state_len; ++state_pos) {
      T value = T(0);
      if (state_pos < Width - 1) {
        const int seq_pos = spec_pos - ((Width - 2) - state_pos);
        value =
            load_raw_value(row, source_state, seq_start, seq_pos, conv_elem);
      } else if (source_state > 0) {
        value = conv_states[static_cast<int64_t>(source_state) *
                                conv_states_stride_0 +
                            state_pos * conv_elems + conv_elem];
      }
      conv_states[static_cast<int64_t>(dst_state) * conv_states_stride_0 +
                  state_pos * conv_elems + conv_elem] = value;
    }
  }

  inline float load_ba(
      const int output_token,
      const int k_head,
      const int v_head,
      const bool is_a) const {
    const int kv_ratio = num_v_heads / num_k_heads;
    const int local_v = v_head - k_head * kv_ratio;
    if constexpr (ReorderInput) {
      const int offset = is_a ? num_v_heads + v_head : v_head;
      return static_cast<float>(
          mixed_ba[output_token * 2 * num_v_heads + offset]);
    } else {
      const int base =
          output_token * 2 * num_v_heads + k_head * 2 * kv_ratio;
      const int offset = is_a ? kv_ratio + local_v : local_v;
      return static_cast<float>(mixed_ba[base + offset]);
    }
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]] void
  operator()(sycl::nd_item<3> item) const {
    const int row = item.get_group(0);
    const int v_head = item.get_group(1);
    const int v_bucket_id = item.get_group(2);

    auto sg = item.get_sub_group();
    const int sg_id = sg.get_group_id();
    const int sg_local_id = sg.get_local_id();

    const int kv_ratio = num_v_heads / num_k_heads;
    const int k_head = v_head / kv_ratio;
    const int local_v_head = v_head - k_head * kv_ratio;
    const int head_v_dim_id =
        v_bucket_id * v_dim_per_group + sg_id * v_dim_per_sg;
    if (row >= num_spec_decodes || head_v_dim_id >= head_v_dim) {
      return;
    }

    const int source_state = source_state_id(row);
    if (source_state <= 0) {
      return;
    }

    const int seq_start = query_start_loc[row];
    const int seq_end = query_start_loc[row + 1];
    if (seq_end <= seq_start) {
      return;
    }

    StateT* source_state_ptr =
        ssm_state + static_cast<int64_t>(source_state) * ssm_state_stride_0 +
        v_head * head_k_dim * head_v_dim;

    float state_local[v_dim_per_sg * k_bucket_size];
    float q_local[k_bucket_size];
    float k_local[k_bucket_size];
    float v_local[v_dim_per_sg];

#pragma unroll
    for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        state_local[j * k_bucket_size + i] = static_cast<float>(
            source_state_ptr[(k_bucket_size * sg_local_id + i) +
                             (head_v_dim_id + j) * head_k_dim]);
      }
    }

    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_k_dim));
    const float A_log_local = -sycl::exp(A_log[v_head]);
    const float dt_bias_local = static_cast<float>(dt_bias[v_head]);

    for (int t = seq_start; t < seq_end; ++t) {
      const int spec_pos = t - seq_start;
      if (t >= total_spec_tokens || spec_pos >= state_cols) {
        break;
      }
      const int output_token = spec_token_indices[t];
      if (output_token < 0 || output_token >= num_actual_tokens) {
        continue;
      }

      const float b_local = load_ba(output_token, k_head, v_head, false);
      const float beta = act_sigmoid(b_local);
      const float a_local =
          load_ba(output_token, k_head, v_head, true) + dt_bias_local;
      const float g = sycl::exp(A_log_local * act_softplus(a_local));

      float q_sum = 0.0f;
      float k_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        const int k_dim_id = k_bucket_size * sg_local_id + i;
        const int q_elem = k_head * head_k_dim + k_dim_id;
        const int k_elem = num_k_heads * head_k_dim + q_elem;
        q_local[i] = static_cast<float>(
            conv_project(row, source_state, seq_start, spec_pos, q_elem));
        k_local[i] = static_cast<float>(
            conv_project(row, source_state, seq_start, spec_pos, k_elem));
        q_sum += q_local[i] * q_local[i];
        k_sum += k_local[i] * k_local[i];
      }
      q_sum = sycl::reduce_over_group(sg, q_sum, sycl::plus<>());
      k_sum = sycl::reduce_over_group(sg, k_sum, sycl::plus<>());
      q_sum += eps;
      k_sum += eps;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] /= sycl::sqrt(q_sum);
        q_local[i] *= scale;
        k_local[i] /= sycl::sqrt(k_sum);
      }

      float kv_mem[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = 0.0f;
      }

#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] *= g;
          kv_mem[j] += state_local[j * k_bucket_size + i] * k_local[i];
        }
      }
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = sycl::reduce_over_group(sg, kv_mem[i], sycl::plus<>());
      }

#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
        const int v_dim_id = head_v_dim_id + j;
        const int v_elem =
            num_k_heads * (head_k_dim + head_k_dim) +
            k_head * head_v_dim * kv_ratio + local_v_head * head_v_dim +
            v_dim_id;
        v_local[j] = static_cast<float>(
            conv_project(row, source_state, seq_start, spec_pos, v_elem));

        const int z_local = local_v_head * head_v_dim + v_dim_id;
        z_out[output_token * num_v_heads * head_v_dim +
              v_head * head_v_dim + v_dim_id] =
            mixed_qkvz[output_token * qkvz_elems +
                       mixed_z_index(k_head, z_local)];
      }

      float delta[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        delta[i] = (v_local[i] - kv_mem[i]) * beta;
      }

      float res[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] += k_local[i] * delta[j];
          res[j] += state_local[j * k_bucket_size + i] * q_local[i];
        }
      }
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = sycl::reduce_over_group(sg, res[i], sycl::plus<>());
      }

      if (sg_local_id == 0) {
#pragma unroll
        for (int i = 0; i < v_dim_per_sg; ++i) {
          core_attn_out[output_token * num_v_heads * head_v_dim +
                        v_head * head_v_dim + head_v_dim_id + i] =
              static_cast<T>(res[i]);
        }
      }

      const int dst_state =
          state_indices[row * state_stride_0 + spec_pos * state_stride_1];
      if (dst_state > 0) {
        StateT* dst_state_ptr =
            ssm_state + static_cast<int64_t>(dst_state) * ssm_state_stride_0 +
            v_head * head_k_dim * head_v_dim;
#pragma unroll
        for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
          for (int i = 0; i < k_bucket_size; ++i) {
            dst_state_ptr[(k_bucket_size * sg_local_id + i) +
                          (head_v_dim_id + j) * head_k_dim] =
                static_cast<StateT>(state_local[j * k_bucket_size + i]);
          }
        }

#pragma unroll
        for (int j = 0; j < v_dim_per_sg; ++j) {
          const int v_dim_id = head_v_dim_id + j;
          const int v_elem =
              num_k_heads * (head_k_dim + head_k_dim) +
              k_head * head_v_dim * kv_ratio + local_v_head * head_v_dim +
              v_dim_id;
          store_conv_state_elem(
              row, source_state, dst_state, seq_start, spec_pos, v_elem);
        }
        if (local_v_head == 0 && v_bucket_id == 0 && sg_id == 0) {
#pragma unroll
          for (int i = 0; i < k_bucket_size; ++i) {
            const int k_dim_id = k_bucket_size * sg_local_id + i;
            const int q_elem = k_head * head_k_dim + k_dim_id;
            const int k_elem = num_k_heads * head_k_dim + q_elem;
            store_conv_state_elem(
                row, source_state, dst_state, seq_start, spec_pos, q_elem);
            store_conv_state_elem(
                row, source_state, dst_state, seq_start, spec_pos, k_elem);
          }
        }
      }
    }
  }

 private:
  T* core_attn_out;
  T* z_out;
  const T* mixed_qkvz;
  const T* mixed_ba;
  const T* conv_weights;
  const T* conv_bias;
  const ActMode act_mode;
  const float* A_log;
  const T* dt_bias;
  T* conv_states;
  const int conv_states_stride_0;
  StateT* ssm_state;
  const int ssm_state_stride_0;
  const int* spec_token_indices;
  const int* query_start_loc;
  const int* state_indices;
  const int* num_accepted_tokens;
  const int state_stride_0;
  const int state_stride_1;
  const int accepted_stride_0;
  const bool has_num_accepted_tokens;
  const int num_spec_decodes;
  const int total_spec_tokens;
  const int num_actual_tokens;
  const int state_cols;
  const int state_len;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
  const int qkvz_elems;
  const int conv_elems;
};

template <typename T>
void copy_conv_base(
    sycl::queue& queue,
    torch::Tensor& base_states,
    const torch::Tensor& conv_states,
    const torch::Tensor& state_indices) {
  const int batch_size = state_indices.size(0);
  const int width = base_states.size(1) + 1;
  const int conv_elems = conv_states.size(2);
  using KERNEL = copy_conv_base_kernel<T>;
  auto range = KERNEL::get_nd_range(batch_size, width, conv_elems);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(base_states.data_ptr()),
        reinterpret_cast<const T*>(conv_states.data_ptr()),
        conv_states.stride(0),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        state_indices.stride(0),
        state_indices.stride(1),
        width,
        conv_elems);
    cgh.parallel_for(range, task);
  });
}

inline void select_accepted_state_indices(
    sycl::queue& queue,
    torch::Tensor& accepted_state_indices,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int num_spec_decodes,
    const bool prefix_base_state = false) {
  using KERNEL = select_accepted_state_indices_kernel;
  const bool has_num_accepted_tokens = num_accepted_tokens.has_value();
  auto range = KERNEL::get_nd_range(num_spec_decodes);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<int*>(accepted_state_indices.data_ptr()),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        has_num_accepted_tokens
            ? reinterpret_cast<const int*>(num_accepted_tokens->data_ptr())
            : nullptr,
        state_indices.stride(0),
        state_indices.stride(1),
        has_num_accepted_tokens ? num_accepted_tokens->stride(0) : 0,
        num_spec_decodes,
        state_indices.size(1),
        has_num_accepted_tokens,
        prefix_base_state);
    cgh.parallel_for(range, task);
  });
}

inline void select_state_column(
    sycl::queue& queue,
    torch::Tensor& column_indices,
    const torch::Tensor& state_indices,
    const int column,
    const int rows) {
  using KERNEL = select_state_column_kernel;
  auto range = KERNEL::get_nd_range(rows);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<int*>(column_indices.data_ptr()),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        state_indices.stride(0),
        state_indices.stride(1),
        rows,
        state_indices.size(1),
        column);
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void copy_conv_base_from_indices(
    sycl::queue& queue,
    torch::Tensor& base_states,
    const torch::Tensor& conv_states,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens) {
  const int batch_size = state_indices.size(0);
  const int width = base_states.size(1) + 1;
  const bool has_num_accepted_tokens = num_accepted_tokens.has_value();
  const int conv_elems = conv_states.size(2);
  using KERNEL = copy_conv_base_from_indices_kernel<T>;
  auto range = KERNEL::get_nd_range(batch_size, width, conv_elems);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(base_states.data_ptr()),
        reinterpret_cast<const T*>(conv_states.data_ptr()),
        conv_states.stride(0),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        has_num_accepted_tokens
            ? reinterpret_cast<const int*>(num_accepted_tokens->data_ptr())
            : nullptr,
        has_num_accepted_tokens ? num_accepted_tokens->stride(0) : 0,
        has_num_accepted_tokens,
        batch_size,
        width,
        conv_states.size(1),
        conv_elems);
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void gather_inputs(
    sycl::queue& queue,
    torch::Tensor& qkvz_out,
    torch::Tensor& ba_out,
    const torch::Tensor& qkvz_in,
    const torch::Tensor& ba_in,
    const torch::Tensor& spec_token_indices,
    const int num_actual_tokens) {
  using KERNEL = gather_inputs_kernel<T>;
  const int elems = std::max(qkvz_in.size(1), ba_in.size(1));
  auto range = KERNEL::get_nd_range(spec_token_indices.size(0), elems);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(qkvz_out.data_ptr()),
        reinterpret_cast<T*>(ba_out.data_ptr()),
        reinterpret_cast<const T*>(qkvz_in.data_ptr()),
        reinterpret_cast<const T*>(ba_in.data_ptr()),
        reinterpret_cast<const int*>(spec_token_indices.data_ptr()),
        spec_token_indices.size(0),
        num_actual_tokens,
        qkvz_in.size(1),
        ba_in.size(1));
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void gather_projected_step(
    sycl::queue& queue,
    torch::Tensor& qkvz_out,
    torch::Tensor& ba_out,
    torch::Tensor& output_token_indices,
    const torch::Tensor& qkvz_in,
    const torch::Tensor& ba_in,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const int spec_pos,
    const int rows,
    const int num_actual_tokens) {
  using KERNEL = gather_projected_step_kernel<T>;
  const int elems = std::max(qkvz_in.size(1), ba_in.size(1));
  auto range = KERNEL::get_nd_range(rows, elems);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(qkvz_out.data_ptr()),
        reinterpret_cast<T*>(ba_out.data_ptr()),
        reinterpret_cast<int*>(output_token_indices.data_ptr()),
        reinterpret_cast<const T*>(qkvz_in.data_ptr()),
        reinterpret_cast<const T*>(ba_in.data_ptr()),
        reinterpret_cast<const int*>(spec_token_indices.data_ptr()),
        reinterpret_cast<const int*>(query_start_loc.data_ptr()),
        spec_pos,
        rows,
        spec_token_indices.size(0),
        num_actual_tokens,
        qkvz_in.size(1),
        ba_in.size(1));
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void scatter_z(
    sycl::queue& queue,
    torch::Tensor& z_out,
    const torch::Tensor& z_compact,
    const torch::Tensor& spec_token_indices,
    const int num_actual_tokens) {
  using KERNEL = scatter_z_kernel<T>;
  const int z_elems = z_compact.size(1) * z_compact.size(2);
  auto range = KERNEL::get_nd_range(spec_token_indices.size(0), z_elems);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(z_out.data_ptr()),
        reinterpret_cast<const T*>(z_compact.data_ptr()),
        reinterpret_cast<const int*>(spec_token_indices.data_ptr()),
        spec_token_indices.size(0),
        num_actual_tokens,
        z_elems);
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void copy_conv_rows_to_indices(
    sycl::queue& queue,
    torch::Tensor& dst_states,
    const torch::Tensor& src_states,
    const torch::Tensor& dst_indices) {
  using KERNEL = copy_conv_rows_to_indices_kernel<T>;
  const int rows = dst_indices.size(0);
  const int width = src_states.size(1);
  const int conv_elems = src_states.size(2);
  auto range = KERNEL::get_nd_range(rows, width, conv_elems);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(dst_states.data_ptr()),
        dst_states.stride(0),
        reinterpret_cast<const T*>(src_states.data_ptr()),
        src_states.stride(0),
        reinterpret_cast<const int*>(dst_indices.data_ptr()),
        rows,
        width,
        conv_elems);
    cgh.parallel_for(range, task);
  });
}

template <typename T, int Width, bool ReorderInput>
void store_conv_states_launcher(
    sycl::queue& queue,
    torch::Tensor& conv_states,
    const torch::Tensor& base_conv_states,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const int num_spec_decodes,
    const int num_actual_tokens,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim) {
  using KERNEL = store_conv_states_kernel<T, Width, ReorderInput>;
  auto range =
      KERNEL::get_nd_range(spec_token_indices.size(0), conv_states.size(2));
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(conv_states.data_ptr()),
        conv_states.stride(0),
        reinterpret_cast<const T*>(base_conv_states.data_ptr()),
        reinterpret_cast<const T*>(mixed_qkvz.data_ptr()),
        reinterpret_cast<const int*>(spec_token_indices.data_ptr()),
        reinterpret_cast<const int*>(query_start_loc.data_ptr()),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        state_indices.stride(0),
        state_indices.stride(1),
        num_spec_decodes,
        spec_token_indices.size(0),
        num_actual_tokens,
        state_indices.size(1),
        num_k_heads,
        head_k_dim,
        num_v_heads,
        head_v_dim,
        mixed_qkvz.size(1),
        conv_states.size(2));
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void store_conv_states(
    sycl::queue& queue,
    torch::Tensor& conv_states,
    const torch::Tensor& base_conv_states,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const int num_spec_decodes,
    const int num_actual_tokens,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim,
    const bool reorder_input) {
  const int width = base_conv_states.size(1) + 1;
#define STORE_WIDTH_CASE(width_value, reorder_value)                   \
  store_conv_states_launcher<T, width_value, reorder_value>(           \
      queue,                                                           \
      conv_states,                                                     \
      base_conv_states,                                                \
      mixed_qkvz,                                                      \
      spec_token_indices,                                              \
      query_start_loc,                                                 \
      state_indices,                                                   \
      num_spec_decodes,                                                \
      num_actual_tokens,                                               \
      num_k_heads,                                                     \
      head_k_dim,                                                      \
      num_v_heads,                                                     \
      head_v_dim)

#define STORE_WIDTH_DISPATCH(reorder_value) \
  switch (width) {                          \
    case 1:                                 \
      STORE_WIDTH_CASE(1, reorder_value);   \
      break;                                \
    case 2:                                 \
      STORE_WIDTH_CASE(2, reorder_value);   \
      break;                                \
    case 3:                                 \
      STORE_WIDTH_CASE(3, reorder_value);   \
      break;                                \
    case 4:                                 \
      STORE_WIDTH_CASE(4, reorder_value);   \
      break;                                \
    case 5:                                 \
      STORE_WIDTH_CASE(5, reorder_value);   \
      break;                                \
    default:                                \
      TORCH_CHECK(false, "Unsupported GDN conv width: ", width); \
  }

  if (reorder_input) {
    STORE_WIDTH_DISPATCH(true);
  } else {
    STORE_WIDTH_DISPATCH(false);
  }
#undef STORE_WIDTH_DISPATCH
#undef STORE_WIDTH_CASE
}

template <typename T, int Width, bool ReorderInput>
void store_conv_states_exact_launcher(
    sycl::queue& queue,
    torch::Tensor& conv_states,
    const torch::Tensor& base_conv_states,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const int num_spec_decodes,
    const int spec_loop_len,
    const int num_actual_tokens,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim,
    const bool prefix_base_state) {
  using KERNEL = store_conv_states_exact_kernel<T, Width, ReorderInput>;
  auto range =
      KERNEL::get_nd_range(num_spec_decodes, spec_loop_len, conv_states.size(2));
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(conv_states.data_ptr()),
        conv_states.stride(0),
        reinterpret_cast<const T*>(base_conv_states.data_ptr()),
        reinterpret_cast<const T*>(mixed_qkvz.data_ptr()),
        reinterpret_cast<const int*>(spec_token_indices.data_ptr()),
        reinterpret_cast<const int*>(query_start_loc.data_ptr()),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        state_indices.stride(0),
        state_indices.stride(1),
        num_spec_decodes,
        spec_loop_len,
        spec_token_indices.size(0),
        num_actual_tokens,
        num_k_heads,
        head_k_dim,
        num_v_heads,
        head_v_dim,
        mixed_qkvz.size(1),
        conv_states.size(2),
        prefix_base_state);
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void store_conv_states_exact(
    sycl::queue& queue,
    torch::Tensor& conv_states,
    const torch::Tensor& base_conv_states,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const int num_spec_decodes,
    const int spec_loop_len,
    const int num_actual_tokens,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim,
    const bool reorder_input,
    const bool prefix_base_state = false) {
  const int width = base_conv_states.size(1) + 1;
#define STORE_EXACT_WIDTH_CASE(width_value, reorder_value)                 \
  store_conv_states_exact_launcher<T, width_value, reorder_value>(         \
      queue,                                                               \
      conv_states,                                                         \
      base_conv_states,                                                    \
      mixed_qkvz,                                                          \
      spec_token_indices,                                                  \
      query_start_loc,                                                     \
      state_indices,                                                       \
      num_spec_decodes,                                                    \
      spec_loop_len,                                                       \
      num_actual_tokens,                                                   \
      num_k_heads,                                                         \
      head_k_dim,                                                          \
      num_v_heads,                                                         \
      head_v_dim,                                                          \
      prefix_base_state)

#define STORE_EXACT_WIDTH_DISPATCH(reorder_value) \
  switch (width) {                                \
    case 1:                                       \
      STORE_EXACT_WIDTH_CASE(1, reorder_value);   \
      break;                                      \
    case 2:                                       \
      STORE_EXACT_WIDTH_CASE(2, reorder_value);   \
      break;                                      \
    case 3:                                       \
      STORE_EXACT_WIDTH_CASE(3, reorder_value);   \
      break;                                      \
    case 4:                                       \
      STORE_EXACT_WIDTH_CASE(4, reorder_value);   \
      break;                                      \
    case 5:                                       \
      STORE_EXACT_WIDTH_CASE(5, reorder_value);   \
      break;                                      \
    default:                                      \
      TORCH_CHECK(false, "Unsupported GDN conv width: ", width); \
  }

  if (reorder_input) {
    STORE_EXACT_WIDTH_DISPATCH(true);
  } else {
    STORE_EXACT_WIDTH_DISPATCH(false);
  }
#undef STORE_EXACT_WIDTH_DISPATCH
#undef STORE_EXACT_WIDTH_CASE
}

template <typename StateT>
void copy_ssm_rows(
    sycl::queue& queue,
    torch::Tensor& ssm_state,
    const torch::Tensor& dest_indices,
    const torch::Tensor& src_indices) {
  using KERNEL = copy_ssm_rows_kernel<StateT>;
  TORCH_CHECK(
      ssm_state.dim() == 4 && ssm_state.size(0) > 0,
      "ssm_state must be a non-empty rank-4 tensor");
  TORCH_CHECK(
      ssm_state.stride(3) == 1 &&
          ssm_state.stride(2) == ssm_state.size(3) &&
          ssm_state.stride(1) == ssm_state.size(2) * ssm_state.size(3),
      "ssm_state must have a dense logical payload within each row");
  TORCH_CHECK(
      dest_indices.dim() == 1 && src_indices.dim() == 1 &&
          dest_indices.scalar_type() == at::kInt &&
          src_indices.scalar_type() == at::kInt &&
          dest_indices.is_contiguous() && src_indices.is_contiguous() &&
          dest_indices.numel() == src_indices.numel() &&
          dest_indices.numel() > 0,
      "SSM row indices must be equal-length non-empty contiguous int32 vectors");
  TORCH_CHECK(
      dest_indices.numel() <= std::numeric_limits<int>::max(),
      "SSM row count exceeds int indexing range");
  const int rows = static_cast<int>(dest_indices.numel());
  // The production hybrid-cache allocation can give each logical SSM row a
  // stride that also spans convolution-state/padding bytes in the unified
  // page.  Copying stride(0) therefore overwrites the destination slot's
  // convolution history.  Copy only the logical SSM payload while retaining
  // stride(0) solely as the per-slot address increment.
  const int64_t logical_state_elems =
      ssm_state.size(1) * ssm_state.size(2) * ssm_state.size(3);
  TORCH_CHECK(
      logical_state_elems > 0 &&
          logical_state_elems <= std::numeric_limits<int>::max(),
      "logical SSM row exceeds int indexing range");
  const int state_elems = static_cast<int>(logical_state_elems);
  TORCH_CHECK(
      rows <= std::numeric_limits<int>::max() / state_elems,
      "SSM row copy launch exceeds int indexing range");
  TORCH_CHECK(
      ssm_state.stride(0) >= logical_state_elems &&
          ssm_state.stride(0) <= std::numeric_limits<int>::max(),
      "SSM physical row stride is invalid or exceeds int indexing range");
  auto range = KERNEL::get_nd_range(rows, state_elems);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<StateT*>(ssm_state.data_ptr()),
        ssm_state.stride(0),
        reinterpret_cast<const int*>(dest_indices.data_ptr()),
        reinterpret_cast<const int*>(src_indices.data_ptr()),
        rows,
        state_elems);
    cgh.parallel_for(range, task);
  });
}

inline void copy_ssm_rows_dispatch(
    sycl::queue& queue,
    torch::Tensor& ssm_state,
    const torch::Tensor& dest_indices,
    const torch::Tensor& src_indices) {
  if (ssm_state.scalar_type() == at::kFloat) {
    copy_ssm_rows<float>(queue, ssm_state, dest_indices, src_indices);
  } else if (ssm_state.scalar_type() == at::kBFloat16) {
    copy_ssm_rows<sycl::ext::oneapi::bfloat16>(
        queue, ssm_state, dest_indices, src_indices);
  } else if (ssm_state.scalar_type() == at::kHalf) {
    copy_ssm_rows<sycl::half>(queue, ssm_state, dest_indices, src_indices);
  } else {
    TORCH_CHECK(
        false,
        "ssm_state dtype must be float32/float16/bfloat16, but got ",
        ssm_state.scalar_type());
  }
}

template <typename T>
void gather_recurrent_step(
    sycl::queue& queue,
    torch::Tensor& q_step,
    torch::Tensor& k_step,
    torch::Tensor& v_step,
    torch::Tensor& b_step,
    torch::Tensor& a_step,
    torch::Tensor& output_token_indices,
    const torch::Tensor& q_all,
    const torch::Tensor& k_all,
    const torch::Tensor& v_all,
    const torch::Tensor& b_all,
    const torch::Tensor& a_all,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const int spec_pos,
    const int num_spec_decodes,
    const int num_actual_tokens) {
  using KERNEL = gather_recurrent_step_kernel<T>;
  const int q_elems = q_all.size(1) * q_all.size(2);
  const int v_elems = v_all.size(1) * v_all.size(2);
  const int ba_elems = b_all.size(1);
  const int elems = std::max(q_elems, std::max(v_elems, ba_elems));
  auto range = KERNEL::get_nd_range(num_spec_decodes, elems);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(q_step.data_ptr()),
        reinterpret_cast<T*>(k_step.data_ptr()),
        reinterpret_cast<T*>(v_step.data_ptr()),
        reinterpret_cast<T*>(b_step.data_ptr()),
        reinterpret_cast<T*>(a_step.data_ptr()),
        reinterpret_cast<int*>(output_token_indices.data_ptr()),
        reinterpret_cast<const T*>(q_all.data_ptr()),
        reinterpret_cast<const T*>(k_all.data_ptr()),
        reinterpret_cast<const T*>(v_all.data_ptr()),
        reinterpret_cast<const T*>(b_all.data_ptr()),
        reinterpret_cast<const T*>(a_all.data_ptr()),
        reinterpret_cast<const int*>(spec_token_indices.data_ptr()),
        reinterpret_cast<const int*>(query_start_loc.data_ptr()),
        spec_pos,
        num_spec_decodes,
        spec_token_indices.size(0),
        num_actual_tokens,
        q_elems,
        v_elems,
        ba_elems);
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void scatter_core_step(
    sycl::queue& queue,
    torch::Tensor& core_out,
    const torch::Tensor& core_step,
    const torch::Tensor& output_token_indices,
    const int num_actual_tokens) {
  using KERNEL = scatter_core_step_kernel<T>;
  const int rows = output_token_indices.size(0);
  const int core_elems = core_step.size(1) * core_step.size(2);
  auto range = KERNEL::get_nd_range(rows, core_elems);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(core_out.data_ptr()),
        reinterpret_cast<const T*>(core_step.data_ptr()),
        reinterpret_cast<const int*>(output_token_indices.data_ptr()),
        rows,
        num_actual_tokens,
        core_elems);
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void gated_delta_rule_spec_serial(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const torch::Tensor& source_state_indices,
    const int num_spec_decodes,
    const int num_actual_tokens) {
  if (num_spec_decodes == 0 || state_indices.size(1) == 0) {
    return;
  }

  auto device = q.device();
  auto dtype = q.dtype();
  torch::Tensor q_step = torch::empty(
      {num_spec_decodes, q.size(1), q.size(2)},
      torch::dtype(dtype).device(device).requires_grad(false));
  torch::Tensor k_step = torch::empty_like(q_step);
  torch::Tensor v_step = torch::empty(
      {num_spec_decodes, v.size(1), v.size(2)},
      torch::dtype(dtype).device(device).requires_grad(false));
  torch::Tensor b_step = torch::empty(
      {num_spec_decodes, b.size(1)},
      torch::dtype(dtype).device(device).requires_grad(false));
  torch::Tensor a_step = torch::empty_like(b_step);
  torch::Tensor core_step = torch::empty(
      {num_spec_decodes, v.size(1), v.size(2)},
      torch::dtype(dtype).device(device).requires_grad(false));
  torch::Tensor output_token_indices = torch::empty(
      {num_spec_decodes},
      torch::dtype(at::kInt).device(device).requires_grad(false));
  torch::Tensor current_state_indices = torch::empty(
      {num_spec_decodes},
      torch::dtype(at::kInt).device(device).requires_grad(false));
  torch::Tensor previous_state_indices = torch::empty(
      {num_spec_decodes},
      torch::dtype(at::kInt).device(device).requires_grad(false));
  torch::Tensor single_query_start_loc = torch::arange(
      num_spec_decodes + 1,
      torch::dtype(at::kInt).device(device).requires_grad(false));

  const int spec_loop_len = state_indices.size(1);
  for (int spec_pos = 0; spec_pos < spec_loop_len; ++spec_pos) {
    select_state_column(
        queue,
        current_state_indices,
        state_indices,
        spec_pos,
        num_spec_decodes);
    if (spec_pos == 0) {
      copy_ssm_rows_dispatch(
          queue, ssm_state, current_state_indices, source_state_indices);
    } else {
      select_state_column(
          queue,
          previous_state_indices,
          state_indices,
          spec_pos - 1,
          num_spec_decodes);
      copy_ssm_rows_dispatch(
          queue, ssm_state, current_state_indices, previous_state_indices);
    }
    gather_recurrent_step<T>(
        queue,
        q_step,
        k_step,
        v_step,
        b_step,
        a_step,
        output_token_indices,
        q,
        k,
        v,
        b,
        a,
        spec_token_indices,
        query_start_loc,
        spec_pos,
        num_spec_decodes,
        num_actual_tokens);
    gdn::gated_delta_rule(
        queue,
        core_step,
        q_step,
        k_step,
        v_step,
        b_step,
        a_step,
        A_log,
        dt_bias,
        ssm_state,
        single_query_start_loc,
        current_state_indices,
        std::nullopt,
        0,
        num_spec_decodes);
    scatter_core_step<T>(
        queue, core_attn_out, core_step, output_token_indices, num_actual_tokens);
  }
}

template <typename T, int Width, bool ReorderInput>
void causal_conv1d_spec_launcher(
    sycl::queue& queue,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    torch::Tensor& v_out,
    torch::Tensor& z_out,
    torch::Tensor& b_out,
    torch::Tensor& a_out,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& mixed_ba,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    torch::Tensor& conv_states,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const ActMode& act_mode,
    const int num_spec_decodes,
    const int num_actual_tokens) {
  using KERNEL = causal_conv1d_spec_kernel<T, Width, ReorderInput>;
  auto range = KERNEL::get_nd_range(spec_token_indices.size(0), mixed_qkvz.size(1));
  const bool has_num_accepted_tokens = num_accepted_tokens.has_value();
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(q_out.data_ptr()),
        reinterpret_cast<T*>(k_out.data_ptr()),
        reinterpret_cast<T*>(v_out.data_ptr()),
        reinterpret_cast<T*>(z_out.data_ptr()),
        reinterpret_cast<T*>(b_out.data_ptr()),
        reinterpret_cast<T*>(a_out.data_ptr()),
        reinterpret_cast<const T*>(mixed_qkvz.data_ptr()),
        reinterpret_cast<const T*>(mixed_ba.data_ptr()),
        reinterpret_cast<const T*>(conv_weights.data_ptr()),
        conv_bias.has_value()
            ? reinterpret_cast<const T*>(conv_bias->data_ptr())
            : nullptr,
        reinterpret_cast<T*>(conv_states.data_ptr()),
        conv_states.stride(0),
        reinterpret_cast<const int*>(spec_token_indices.data_ptr()),
        reinterpret_cast<const int*>(query_start_loc.data_ptr()),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        has_num_accepted_tokens
            ? reinterpret_cast<const int*>(num_accepted_tokens->data_ptr())
            : nullptr,
        state_indices.stride(0),
        state_indices.stride(1),
        has_num_accepted_tokens ? num_accepted_tokens->stride(0) : 0,
        has_num_accepted_tokens,
        act_mode,
        num_spec_decodes,
        spec_token_indices.size(0),
        num_actual_tokens,
        state_indices.size(1),
        conv_states.size(1),
        q_out.size(1),
        q_out.size(2),
        v_out.size(1),
        v_out.size(2),
        mixed_qkvz.size(1),
        conv_weights.size(0));
    cgh.parallel_for(range, task);
  });
}

template <typename T>
void causal_conv1d_spec(
    sycl::queue& queue,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    torch::Tensor& v_out,
    torch::Tensor& z_out,
    torch::Tensor& b_out,
    torch::Tensor& a_out,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& mixed_ba,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    torch::Tensor& conv_states,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const ActMode& act_mode,
    const int num_spec_decodes,
    const int num_actual_tokens,
    const bool reorder_input) {
  const int width = conv_weights.size(1);
#define WIDTH_CASE(width_value, reorder_value)                              \
  causal_conv1d_spec_launcher<T, width_value, reorder_value>(               \
      queue,                                                                \
      q_out,                                                                \
      k_out,                                                                \
      v_out,                                                                \
      z_out,                                                                \
      b_out,                                                                \
      a_out,                                                                \
      mixed_qkvz,                                                           \
      mixed_ba,                                                             \
      conv_weights,                                                         \
      conv_bias,                                                            \
      conv_states,                                                          \
      spec_token_indices,                                                   \
      query_start_loc,                                                      \
      state_indices,                                                        \
      num_accepted_tokens,                                                  \
      act_mode,                                                             \
      num_spec_decodes,                                                     \
      num_actual_tokens)

#define WIDTH_DISPATCH(reorder_value) \
  switch (width) {                    \
    case 1:                           \
      WIDTH_CASE(1, reorder_value);   \
      break;                          \
    case 2:                           \
      WIDTH_CASE(2, reorder_value);   \
      break;                          \
    case 3:                           \
      WIDTH_CASE(3, reorder_value);   \
      break;                          \
    case 4:                           \
      WIDTH_CASE(4, reorder_value);   \
      break;                          \
    case 5:                           \
      WIDTH_CASE(5, reorder_value);   \
      break;                          \
    default:                          \
      TORCH_CHECK(false, "Unsupported GDN conv width: ", width); \
  }

  if (reorder_input) {
    WIDTH_DISPATCH(true);
  } else {
    WIDTH_DISPATCH(false);
  }
#undef WIDTH_DISPATCH
#undef WIDTH_CASE
}

template <
    typename T,
    typename StateT,
    int k_bucket_size,
    int Width,
    bool ReorderInput>
void gdn_spec_fused_launcher(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    torch::Tensor& z_out,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& mixed_ba,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    const ActMode& act_mode,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& conv_states,
    torch::Tensor& ssm_state,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int num_spec_decodes,
    const int num_actual_tokens,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim) {
  using KERNEL =
      gdn_spec_fused_kernel<T, StateT, k_bucket_size, Width, ReorderInput>;
  auto range = KERNEL::get_nd_range(
      num_spec_decodes, core_attn_out.size(1), core_attn_out.size(2));
  const bool has_num_accepted_tokens = num_accepted_tokens.has_value();
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(core_attn_out.data_ptr()),
        reinterpret_cast<T*>(z_out.data_ptr()),
        reinterpret_cast<const T*>(mixed_qkvz.data_ptr()),
        reinterpret_cast<const T*>(mixed_ba.data_ptr()),
        reinterpret_cast<const T*>(conv_weights.data_ptr()),
        conv_bias.has_value()
            ? reinterpret_cast<const T*>(conv_bias->data_ptr())
            : nullptr,
        act_mode,
        reinterpret_cast<const float*>(A_log.data_ptr()),
        reinterpret_cast<const T*>(dt_bias.data_ptr()),
        reinterpret_cast<T*>(conv_states.data_ptr()),
        conv_states.stride(0),
        reinterpret_cast<StateT*>(ssm_state.data_ptr()),
        ssm_state.stride(0),
        reinterpret_cast<const int*>(spec_token_indices.data_ptr()),
        reinterpret_cast<const int*>(query_start_loc.data_ptr()),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        has_num_accepted_tokens
            ? reinterpret_cast<const int*>(num_accepted_tokens->data_ptr())
            : nullptr,
        state_indices.stride(0),
        state_indices.stride(1),
        has_num_accepted_tokens ? num_accepted_tokens->stride(0) : 0,
        has_num_accepted_tokens,
        num_spec_decodes,
        spec_token_indices.size(0),
        num_actual_tokens,
        state_indices.size(1),
        conv_states.size(1),
        num_k_heads,
        head_k_dim,
        num_v_heads,
        head_v_dim,
        mixed_qkvz.size(1),
        conv_weights.size(0));
    cgh.parallel_for(range, task);
  });
}

template <typename T, typename StateT, int k_bucket_size>
void gdn_spec_fused_width_dispatch(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    torch::Tensor& z_out,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& mixed_ba,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    const ActMode& act_mode,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& conv_states,
    torch::Tensor& ssm_state,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int num_spec_decodes,
    const int num_actual_tokens,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim,
    const bool reorder_input) {
  const int width = conv_weights.size(1);
#define FUSED_WIDTH_CASE(width_value, reorder_value)                         \
  gdn_spec_fused_launcher<T, StateT, k_bucket_size, width_value, reorder_value>( \
      queue,                                                                 \
      core_attn_out,                                                         \
      z_out,                                                                 \
      mixed_qkvz,                                                            \
      mixed_ba,                                                              \
      conv_weights,                                                          \
      conv_bias,                                                             \
      act_mode,                                                              \
      A_log,                                                                 \
      dt_bias,                                                               \
      conv_states,                                                           \
      ssm_state,                                                             \
      spec_token_indices,                                                    \
      query_start_loc,                                                       \
      state_indices,                                                         \
      num_accepted_tokens,                                                   \
      num_spec_decodes,                                                      \
      num_actual_tokens,                                                     \
      num_k_heads,                                                           \
      head_k_dim,                                                            \
      num_v_heads,                                                           \
      head_v_dim)

#define FUSED_WIDTH_DISPATCH(reorder_value) \
  switch (width) {                          \
    case 1:                                 \
      FUSED_WIDTH_CASE(1, reorder_value);   \
      break;                                \
    case 2:                                 \
      FUSED_WIDTH_CASE(2, reorder_value);   \
      break;                                \
    case 3:                                 \
      FUSED_WIDTH_CASE(3, reorder_value);   \
      break;                                \
    case 4:                                 \
      FUSED_WIDTH_CASE(4, reorder_value);   \
      break;                                \
    case 5:                                 \
      FUSED_WIDTH_CASE(5, reorder_value);   \
      break;                                \
    default:                                \
      TORCH_CHECK(false, "Unsupported GDN conv width: ", width); \
  }

  if (reorder_input) {
    FUSED_WIDTH_DISPATCH(true);
  } else {
    FUSED_WIDTH_DISPATCH(false);
  }
#undef FUSED_WIDTH_DISPATCH
#undef FUSED_WIDTH_CASE
}

template <typename T, typename StateT>
void gdn_spec_fused_bucket_dispatch(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    torch::Tensor& z_out,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& mixed_ba,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    const ActMode& act_mode,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& conv_states,
    torch::Tensor& ssm_state,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int num_spec_decodes,
    const int num_actual_tokens,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim,
    const bool reorder_input) {
  const int k_bucket_size = head_k_dim / 32;
  switch (k_bucket_size) {
    case 1:
      gdn_spec_fused_width_dispatch<T, StateT, 1>(
          queue,
          core_attn_out,
          z_out,
          mixed_qkvz,
          mixed_ba,
          conv_weights,
          conv_bias,
          act_mode,
          A_log,
          dt_bias,
          conv_states,
          ssm_state,
          spec_token_indices,
          query_start_loc,
          state_indices,
          num_accepted_tokens,
          num_spec_decodes,
          num_actual_tokens,
          num_k_heads,
          head_k_dim,
          num_v_heads,
          head_v_dim,
          reorder_input);
      break;
    case 2:
      gdn_spec_fused_width_dispatch<T, StateT, 2>(
          queue,
          core_attn_out,
          z_out,
          mixed_qkvz,
          mixed_ba,
          conv_weights,
          conv_bias,
          act_mode,
          A_log,
          dt_bias,
          conv_states,
          ssm_state,
          spec_token_indices,
          query_start_loc,
          state_indices,
          num_accepted_tokens,
          num_spec_decodes,
          num_actual_tokens,
          num_k_heads,
          head_k_dim,
          num_v_heads,
          head_v_dim,
          reorder_input);
      break;
    case 4:
      gdn_spec_fused_width_dispatch<T, StateT, 4>(
          queue,
          core_attn_out,
          z_out,
          mixed_qkvz,
          mixed_ba,
          conv_weights,
          conv_bias,
          act_mode,
          A_log,
          dt_bias,
          conv_states,
          ssm_state,
          spec_token_indices,
          query_start_loc,
          state_indices,
          num_accepted_tokens,
          num_spec_decodes,
          num_actual_tokens,
          num_k_heads,
          head_k_dim,
          num_v_heads,
          head_v_dim,
          reorder_input);
      break;
    case 8:
      gdn_spec_fused_width_dispatch<T, StateT, 8>(
          queue,
          core_attn_out,
          z_out,
          mixed_qkvz,
          mixed_ba,
          conv_weights,
          conv_bias,
          act_mode,
          A_log,
          dt_bias,
          conv_states,
          ssm_state,
          spec_token_indices,
          query_start_loc,
          state_indices,
          num_accepted_tokens,
          num_spec_decodes,
          num_actual_tokens,
          num_k_heads,
          head_k_dim,
          num_v_heads,
          head_v_dim,
          reorder_input);
      break;
    default:
      TORCH_CHECK(false, "Unsupported GDN head_k_dim bucket: ", k_bucket_size);
  }
}

template <typename T>
void gdn_spec_fused(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    torch::Tensor& z_out,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& mixed_ba,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    const ActMode& act_mode,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& conv_states,
    torch::Tensor& ssm_state,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int num_spec_decodes,
    const int num_actual_tokens,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim,
    const bool reorder_input) {
  if (ssm_state.scalar_type() == at::kFloat) {
    gdn_spec_fused_bucket_dispatch<T, float>(
        queue,
        core_attn_out,
        z_out,
        mixed_qkvz,
        mixed_ba,
        conv_weights,
        conv_bias,
        act_mode,
        A_log,
        dt_bias,
        conv_states,
        ssm_state,
        spec_token_indices,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        num_spec_decodes,
        num_actual_tokens,
        num_k_heads,
        head_k_dim,
        num_v_heads,
        head_v_dim,
        reorder_input);
  } else if (ssm_state.scalar_type() == at::kBFloat16) {
    gdn_spec_fused_bucket_dispatch<T, sycl::ext::oneapi::bfloat16>(
        queue,
        core_attn_out,
        z_out,
        mixed_qkvz,
        mixed_ba,
        conv_weights,
        conv_bias,
        act_mode,
        A_log,
        dt_bias,
        conv_states,
        ssm_state,
        spec_token_indices,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        num_spec_decodes,
        num_actual_tokens,
        num_k_heads,
        head_k_dim,
        num_v_heads,
        head_v_dim,
        reorder_input);
  } else if (ssm_state.scalar_type() == at::kHalf) {
    gdn_spec_fused_bucket_dispatch<T, sycl::half>(
        queue,
        core_attn_out,
        z_out,
        mixed_qkvz,
        mixed_ba,
        conv_weights,
        conv_bias,
        act_mode,
        A_log,
        dt_bias,
        conv_states,
        ssm_state,
        spec_token_indices,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        num_spec_decodes,
        num_actual_tokens,
        num_k_heads,
        head_k_dim,
        num_v_heads,
        head_v_dim,
        reorder_input);
  } else {
    TORCH_CHECK(
        false,
        "ssm_state dtype must be float32/float16/bfloat16, but got ",
        ssm_state.scalar_type());
  }
}

template <typename T, int Width, bool ReorderInput, bool LoopRows = false>
void causal_conv1d_indexed_decode_launcher(
    sycl::queue& queue,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    torch::Tensor& v_out,
    torch::Tensor& z_out,
    torch::Tensor& b_out,
    torch::Tensor& a_out,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& mixed_ba,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    torch::Tensor& conv_states,
    const torch::Tensor& token_indices,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& source_state_indices,
    const ActMode& act_mode,
    const int rows,
    const int num_actual_tokens) {
  using KERNEL =
      causal_conv1d_indexed_decode_kernel<T, Width, ReorderInput, LoopRows>;
  auto range = KERNEL::get_nd_range(rows, mixed_qkvz.size(1));
  const bool has_source_state_indices = source_state_indices.has_value();
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(q_out.data_ptr()),
        reinterpret_cast<T*>(k_out.data_ptr()),
        reinterpret_cast<T*>(v_out.data_ptr()),
        reinterpret_cast<T*>(z_out.data_ptr()),
        reinterpret_cast<T*>(b_out.data_ptr()),
        reinterpret_cast<T*>(a_out.data_ptr()),
        reinterpret_cast<const T*>(mixed_qkvz.data_ptr()),
        reinterpret_cast<const T*>(mixed_ba.data_ptr()),
        reinterpret_cast<const T*>(conv_weights.data_ptr()),
        conv_bias.has_value()
            ? reinterpret_cast<const T*>(conv_bias->data_ptr())
            : nullptr,
        reinterpret_cast<T*>(conv_states.data_ptr()),
        conv_states.stride(0),
        reinterpret_cast<const int*>(token_indices.data_ptr()),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        has_source_state_indices
            ? reinterpret_cast<const int*>(source_state_indices->data_ptr())
            : nullptr,
        has_source_state_indices,
        act_mode,
        rows,
        num_actual_tokens,
        q_out.size(1),
        q_out.size(2),
        v_out.size(1),
        v_out.size(2),
        mixed_qkvz.size(1),
        conv_weights.size(0));
    cgh.parallel_for(range, task);
  });
}

template <typename T, bool LoopRows = false>
void causal_conv1d_indexed_decode(
    sycl::queue& queue,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    torch::Tensor& v_out,
    torch::Tensor& z_out,
    torch::Tensor& b_out,
    torch::Tensor& a_out,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& mixed_ba,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    torch::Tensor& conv_states,
    const torch::Tensor& token_indices,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& source_state_indices,
    const ActMode& act_mode,
    const int rows,
    const int num_actual_tokens,
    const bool reorder_input) {
  const int width = conv_weights.size(1);
#define INDEXED_WIDTH_CASE(width_value, reorder_value) \
  causal_conv1d_indexed_decode_launcher<               \
      T,                                               \
      width_value,                                     \
      reorder_value,                                   \
      LoopRows>(                                       \
      queue,                                           \
      q_out,                                           \
      k_out,                                           \
      v_out,                                           \
      z_out,                                           \
      b_out,                                           \
      a_out,                                           \
      mixed_qkvz,                                      \
      mixed_ba,                                        \
      conv_weights,                                    \
      conv_bias,                                       \
      conv_states,                                     \
      token_indices,                                   \
      state_indices,                                   \
      source_state_indices,                            \
      act_mode,                                        \
      rows,                                            \
      num_actual_tokens)

#define INDEXED_WIDTH_DISPATCH(reorder_value)                    \
  switch (width) {                                               \
    case 1:                                                      \
      INDEXED_WIDTH_CASE(1, reorder_value);                      \
      break;                                                     \
    case 2:                                                      \
      INDEXED_WIDTH_CASE(2, reorder_value);                      \
      break;                                                     \
    case 3:                                                      \
      INDEXED_WIDTH_CASE(3, reorder_value);                      \
      break;                                                     \
    case 4:                                                      \
      INDEXED_WIDTH_CASE(4, reorder_value);                      \
      break;                                                     \
    case 5:                                                      \
      INDEXED_WIDTH_CASE(5, reorder_value);                      \
      break;                                                     \
    default:                                                     \
      TORCH_CHECK(false, "Unsupported GDN conv width: ", width); \
  }

  if (reorder_input) {
    INDEXED_WIDTH_DISPATCH(true);
  } else {
    INDEXED_WIDTH_DISPATCH(false);
  }
#undef INDEXED_WIDTH_DISPATCH
#undef INDEXED_WIDTH_CASE
}

template <typename T, typename StateT, int k_bucket_size, bool LoopRows = false>
void gated_delta_rule_indexed_decode_launcher(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& token_indices,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& source_state_indices,
    const int rows,
    const int num_actual_tokens) {
  using KERNEL = gated_delta_rule_indexed_decode_kernel<
      T,
      StateT,
      k_bucket_size,
      LoopRows>;
  auto range = KERNEL::get_nd_range(rows, v.size(1), v.size(2));
  const bool has_source_state_indices = source_state_indices.has_value();
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(core_attn_out.data_ptr()),
        reinterpret_cast<const T*>(q.data_ptr()),
        reinterpret_cast<const T*>(k.data_ptr()),
        reinterpret_cast<const T*>(v.data_ptr()),
        reinterpret_cast<const T*>(b.data_ptr()),
        reinterpret_cast<const T*>(a.data_ptr()),
        reinterpret_cast<const float*>(A_log.data_ptr()),
        reinterpret_cast<const T*>(dt_bias.data_ptr()),
        reinterpret_cast<StateT*>(ssm_state.data_ptr()),
        ssm_state.stride(0),
        reinterpret_cast<const int*>(token_indices.data_ptr()),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        has_source_state_indices
            ? reinterpret_cast<const int*>(source_state_indices->data_ptr())
            : nullptr,
        has_source_state_indices,
        rows,
        num_actual_tokens,
        q.size(1),
        q.size(2),
        v.size(1),
        v.size(2));
    cgh.parallel_for(range, task);
  });
}

template <typename T, typename StateT, bool LoopRows = false>
void gated_delta_rule_indexed_decode_bucket_dispatch(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& token_indices,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& source_state_indices,
    const int rows,
    const int num_actual_tokens) {
  const int k_bucket_size = q.size(2) / 32;
  switch (k_bucket_size) {
    case 1:
      gated_delta_rule_indexed_decode_launcher<T, StateT, 1, LoopRows>(
          queue,
          core_attn_out,
          q,
          k,
          v,
          b,
          a,
          A_log,
          dt_bias,
          ssm_state,
          token_indices,
          state_indices,
          source_state_indices,
          rows,
          num_actual_tokens);
      break;
    case 2:
      gated_delta_rule_indexed_decode_launcher<T, StateT, 2, LoopRows>(
          queue,
          core_attn_out,
          q,
          k,
          v,
          b,
          a,
          A_log,
          dt_bias,
          ssm_state,
          token_indices,
          state_indices,
          source_state_indices,
          rows,
          num_actual_tokens);
      break;
    case 4:
      gated_delta_rule_indexed_decode_launcher<T, StateT, 4, LoopRows>(
          queue,
          core_attn_out,
          q,
          k,
          v,
          b,
          a,
          A_log,
          dt_bias,
          ssm_state,
          token_indices,
          state_indices,
          source_state_indices,
          rows,
          num_actual_tokens);
      break;
    case 8:
      gated_delta_rule_indexed_decode_launcher<T, StateT, 8, LoopRows>(
          queue,
          core_attn_out,
          q,
          k,
          v,
          b,
          a,
          A_log,
          dt_bias,
          ssm_state,
          token_indices,
          state_indices,
          source_state_indices,
          rows,
          num_actual_tokens);
      break;
    default:
      TORCH_CHECK(false, "Unsupported GDN head_k_dim bucket: ", k_bucket_size);
  }
}

template <typename T, bool LoopRows = false>
void gated_delta_rule_indexed_decode(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& token_indices,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& source_state_indices,
    const int rows,
    const int num_actual_tokens) {
  if (ssm_state.scalar_type() == at::kFloat) {
    gated_delta_rule_indexed_decode_bucket_dispatch<T, float, LoopRows>(
        queue,
        core_attn_out,
        q,
        k,
        v,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        token_indices,
        state_indices,
        source_state_indices,
        rows,
        num_actual_tokens);
  } else if (ssm_state.scalar_type() == at::kBFloat16) {
    gated_delta_rule_indexed_decode_bucket_dispatch<
        T,
        sycl::ext::oneapi::bfloat16,
        LoopRows>(
        queue,
        core_attn_out,
        q,
        k,
        v,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        token_indices,
        state_indices,
        source_state_indices,
        rows,
        num_actual_tokens);
  } else if (ssm_state.scalar_type() == at::kHalf) {
    gated_delta_rule_indexed_decode_bucket_dispatch<T, sycl::half, LoopRows>(
        queue,
        core_attn_out,
        q,
        k,
        v,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        token_indices,
        state_indices,
        source_state_indices,
        rows,
        num_actual_tokens);
  } else {
    TORCH_CHECK(
        false,
        "ssm_state dtype must be float32/float16/bfloat16, but got ",
        ssm_state.scalar_type());
  }
}

template <typename T, typename StateT, int k_bucket_size>
void gated_delta_rule_spec_launcher(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int num_spec_decodes,
    const int num_actual_tokens,
    const bool prefix_base_state = false) {
  using KERNEL = gated_delta_rule_spec_kernel<T, StateT, k_bucket_size>;
  auto range =
      KERNEL::get_nd_range(num_spec_decodes, v.size(1), v.size(2));
  const bool has_num_accepted_tokens = num_accepted_tokens.has_value();
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(core_attn_out.data_ptr()),
        reinterpret_cast<const T*>(q.data_ptr()),
        reinterpret_cast<const T*>(k.data_ptr()),
        reinterpret_cast<const T*>(v.data_ptr()),
        reinterpret_cast<const T*>(b.data_ptr()),
        reinterpret_cast<const T*>(a.data_ptr()),
        reinterpret_cast<const float*>(A_log.data_ptr()),
        reinterpret_cast<const T*>(dt_bias.data_ptr()),
        reinterpret_cast<StateT*>(ssm_state.data_ptr()),
        ssm_state.stride(0),
        reinterpret_cast<const int*>(spec_token_indices.data_ptr()),
        reinterpret_cast<const int*>(query_start_loc.data_ptr()),
        reinterpret_cast<const int*>(state_indices.data_ptr()),
        has_num_accepted_tokens
            ? reinterpret_cast<const int*>(num_accepted_tokens->data_ptr())
            : nullptr,
        state_indices.stride(0),
        state_indices.stride(1),
        has_num_accepted_tokens ? num_accepted_tokens->stride(0) : 0,
        has_num_accepted_tokens,
        num_spec_decodes,
        spec_token_indices.size(0),
        num_actual_tokens,
        state_indices.size(1),
        q.size(1),
        q.size(2),
        v.size(1),
        v.size(2),
        prefix_base_state);
    cgh.parallel_for(range, task);
  });
}

template <typename T, typename StateT>
void gated_delta_rule_spec_bucket_dispatch(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int num_spec_decodes,
    const int num_actual_tokens,
    const bool prefix_base_state = false) {
  const int k_bucket_size = q.size(2) / 32;
  switch (k_bucket_size) {
    case 1:
      gated_delta_rule_spec_launcher<T, StateT, 1>(
          queue,
          core_attn_out,
          q,
          k,
          v,
          b,
          a,
          A_log,
          dt_bias,
          ssm_state,
          spec_token_indices,
          query_start_loc,
          state_indices,
          num_accepted_tokens,
          num_spec_decodes,
          num_actual_tokens,
          prefix_base_state);
      break;
    case 2:
      gated_delta_rule_spec_launcher<T, StateT, 2>(
          queue,
          core_attn_out,
          q,
          k,
          v,
          b,
          a,
          A_log,
          dt_bias,
          ssm_state,
          spec_token_indices,
          query_start_loc,
          state_indices,
          num_accepted_tokens,
          num_spec_decodes,
          num_actual_tokens,
          prefix_base_state);
      break;
    case 4:
      gated_delta_rule_spec_launcher<T, StateT, 4>(
          queue,
          core_attn_out,
          q,
          k,
          v,
          b,
          a,
          A_log,
          dt_bias,
          ssm_state,
          spec_token_indices,
          query_start_loc,
          state_indices,
          num_accepted_tokens,
          num_spec_decodes,
          num_actual_tokens,
          prefix_base_state);
      break;
    case 8:
      gated_delta_rule_spec_launcher<T, StateT, 8>(
          queue,
          core_attn_out,
          q,
          k,
          v,
          b,
          a,
          A_log,
          dt_bias,
          ssm_state,
          spec_token_indices,
          query_start_loc,
          state_indices,
          num_accepted_tokens,
          num_spec_decodes,
          num_actual_tokens,
          prefix_base_state);
      break;
    default:
      TORCH_CHECK(false, "Unsupported GDN head_k_dim bucket: ", k_bucket_size);
  }
}

template <typename T>
void gated_delta_rule_spec(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& spec_token_indices,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int num_spec_decodes,
    const int num_actual_tokens,
    const bool prefix_base_state = false) {
  if (ssm_state.scalar_type() == at::kFloat) {
    gated_delta_rule_spec_bucket_dispatch<T, float>(
        queue,
        core_attn_out,
        q,
        k,
        v,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        spec_token_indices,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        num_spec_decodes,
        num_actual_tokens,
        prefix_base_state);
  } else if (ssm_state.scalar_type() == at::kBFloat16) {
    gated_delta_rule_spec_bucket_dispatch<T, sycl::ext::oneapi::bfloat16>(
        queue,
        core_attn_out,
        q,
        k,
        v,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        spec_token_indices,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        num_spec_decodes,
        num_actual_tokens,
        prefix_base_state);
  } else if (ssm_state.scalar_type() == at::kHalf) {
    gated_delta_rule_spec_bucket_dispatch<T, sycl::half>(
        queue,
        core_attn_out,
        q,
        k,
        v,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        spec_token_indices,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        num_spec_decodes,
        num_actual_tokens,
        prefix_base_state);
  } else {
    TORCH_CHECK(
        false,
        "ssm_state dtype must be float32/float16/bfloat16, but got ",
        ssm_state.scalar_type());
  }
}

template <
    typename T,
    typename StateT,
    int k_bucket_size,
    int MaxSpecLen,
    int CacheLen>
struct gdn_replayssm_spec_kernel {
  static constexpr int sub_group_size = 32;
  static constexpr int group_size = 256;
  static constexpr int sg_per_group = group_size / sub_group_size;
  static constexpr int v_dim_per_sg = 4;
  static constexpr int v_dim_per_group = v_dim_per_sg * sg_per_group;
  static constexpr float eps = 0.000001f;

  gdn_replayssm_spec_kernel(
      T* out,
      const T* q,
      const T* k,
      const T* v,
      const T* a,
      const T* b,
      const float* A_log,
      const T* dt_bias,
      StateT* checkpoint_state,
      const int64_t checkpoint_stride_0,
      const int64_t checkpoint_stride_1,
      const int64_t checkpoint_stride_2,
      const int64_t checkpoint_stride_3,
      void* d_cache,
      void* k_cache,
      float* g_cache,
      const int d_cache_dtype,
      const int k_cache_dtype,
      const int* query_start_loc,
      const int64_t* ssm_state_indices,
      const int* write_pos,
      const int* cache_base,
      const int8_t* is_flush,
      int8_t* pending,
      int* pending_len,
      const bool write_pending_metadata,
      const int num_spec_decodes,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim,
      const float scale,
      const bool use_qk_l2norm,
      const int null_block_id)
      : out(out),
        q(q),
        k(k),
        v(v),
        a(a),
        b(b),
        A_log(A_log),
        dt_bias(dt_bias),
        checkpoint_state(checkpoint_state),
        checkpoint_stride_0(checkpoint_stride_0),
        checkpoint_stride_1(checkpoint_stride_1),
        checkpoint_stride_2(checkpoint_stride_2),
        checkpoint_stride_3(checkpoint_stride_3),
        d_cache(d_cache),
        k_cache(k_cache),
        g_cache(g_cache),
        d_cache_dtype(d_cache_dtype),
        k_cache_dtype(k_cache_dtype),
        query_start_loc(query_start_loc),
        ssm_state_indices(ssm_state_indices),
        write_pos(write_pos),
        cache_base(cache_base),
        is_flush(is_flush),
        pending(pending),
        pending_len(pending_len),
        write_pending_metadata(write_pending_metadata),
        num_spec_decodes(num_spec_decodes),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim),
        scale(scale),
        use_qk_l2norm(use_qk_l2norm),
        null_block_id(null_block_id) {}

  static inline sycl::nd_range<3> get_nd_range(
      const int rows,
      const int num_v_heads,
      const int head_v_dim) {
    const int num_v_bucket =
        (head_v_dim + v_dim_per_group - 1) / v_dim_per_group;
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(rows, num_v_heads, num_v_bucket);
    return sycl::nd_range<3>(global * local, local);
  }

  static inline float act_sigmoid(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
  }

  static inline float act_softplus(float x) {
    if (x <= 20.0f) {
      return sycl::log(1.0f + sycl::exp(x));
    }
    return x;
  }

  static inline float load_cache_value(
      const void* ptr,
      const int64_t offset,
      const int dtype) {
    if (dtype == ReplayCacheFloat) {
      return static_cast<const float*>(ptr)[offset];
    }
    if (dtype == ReplayCacheBFloat16) {
      return static_cast<float>(
          static_cast<const sycl::ext::oneapi::bfloat16*>(ptr)[offset]);
    }
    return static_cast<float>(static_cast<const sycl::half*>(ptr)[offset]);
  }

  static inline void store_cache_value(
      void* ptr,
      const int64_t offset,
      const int dtype,
      const float value) {
    if (dtype == ReplayCacheFloat) {
      static_cast<float*>(ptr)[offset] = value;
    } else if (dtype == ReplayCacheBFloat16) {
      static_cast<sycl::ext::oneapi::bfloat16*>(ptr)[offset] =
          static_cast<sycl::ext::oneapi::bfloat16>(value);
    } else {
      static_cast<sycl::half*>(ptr)[offset] = static_cast<sycl::half>(value);
    }
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]] void
  operator()(sycl::nd_item<3> item) const {
    const int row = item.get_group(0);
    const int v_head = item.get_group(1);
    const int v_bucket_id = item.get_group(2);

    auto sg = item.get_sub_group();
    const int sg_id = sg.get_group_id();
    const int sg_local_id = sg.get_local_id();

    const int kv_ratio = num_v_heads / num_k_heads;
    const int k_head = v_head / kv_ratio;
    const int local_v_head = v_head - k_head * kv_ratio;
    const int head_v_dim_id =
        v_bucket_id * v_dim_per_group + sg_id * v_dim_per_sg;
    if (row >= num_spec_decodes || head_v_dim_id >= head_v_dim) {
      return;
    }

    const int64_t slot64 = ssm_state_indices[row];
    if (slot64 <= static_cast<int64_t>(null_block_id)) {
      return;
    }
    const int slot = static_cast<int>(slot64);

    const int seq_start = query_start_loc[row];
    const int seq_end = query_start_loc[row + 1];
    int spec_len = seq_end - seq_start;
    if (spec_len <= 0) {
      return;
    }
    if (spec_len > MaxSpecLen) {
      spec_len = MaxSpecLen;
    }

    if (write_pending_metadata && v_head == 0 && v_bucket_id == 0 &&
        item.get_local_linear_id() == 0) {
      pending[slot] = 1;
      pending_len[slot] = spec_len;
    }

    const int wp = write_pos[slot];
    const int base = cache_base[slot];
    const bool flush = is_flush[slot] != 0;
    const float A_log_local = -sycl::exp(A_log[v_head]);
    const float dt_bias_local = static_cast<float>(dt_bias[v_head]);

    float q_local[MaxSpecLen][k_bucket_size];
    float k_local[MaxSpecLen][k_bucket_size];
    float g_s[MaxSpecLen];
    float beta_s[MaxSpecLen];
    float G_s[MaxSpecLen];
    float expG_s[MaxSpecLen];
    bool valid_s[MaxSpecLen];

#pragma unroll
    for (int s = 0; s < MaxSpecLen; ++s) {
      valid_s[s] = s < spec_len;
      const int token = seq_start + s;
      float q_sum = 0.0f;
      float k_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        const int k_dim_id = k_bucket_size * sg_local_id + i;
        float qv = 0.0f;
        float kv = 0.0f;
        if (valid_s[s] && k_dim_id < head_k_dim) {
          qv = static_cast<float>(
              q[token * num_k_heads * head_k_dim +
                k_head * head_k_dim + k_dim_id]);
          kv = static_cast<float>(
              k[token * num_k_heads * head_k_dim +
                k_head * head_k_dim + k_dim_id]);
        }
        q_local[s][i] = qv;
        k_local[s][i] = kv;
        q_sum += qv * qv;
        k_sum += kv * kv;
      }
      q_sum = sycl::reduce_over_group(sg, q_sum, sycl::plus<>());
      k_sum = sycl::reduce_over_group(sg, k_sum, sycl::plus<>());
      const float q_rnorm =
          use_qk_l2norm && valid_s[s] ? 1.0f / sycl::sqrt(q_sum + eps) : 1.0f;
      const float k_rnorm =
          use_qk_l2norm && valid_s[s] ? 1.0f / sycl::sqrt(k_sum + eps) : 1.0f;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[s][i] =
            static_cast<float>(static_cast<T>(q_local[s][i] * q_rnorm * scale));
        k_local[s][i] =
            static_cast<float>(static_cast<T>(k_local[s][i] * k_rnorm));
      }

      float g_val = 0.0f;
      float beta_val = 0.0f;
      if (valid_s[s]) {
        const float a_val =
            static_cast<float>(a[token * num_v_heads + v_head]) +
            dt_bias_local;
        g_val = A_log_local * act_softplus(a_val);
        beta_val = act_sigmoid(
            static_cast<float>(b[token * num_v_heads + v_head]));
      }
      g_s[s] = g_val;
      beta_s[s] = beta_val;
      G_s[s] = g_val + (s == 0 ? 0.0f : G_s[s - 1]);
      expG_s[s] = sycl::exp(G_s[s]);
    }

    float state_local[v_dim_per_sg * k_bucket_size];
    float replay_delta[v_dim_per_sg * k_bucket_size];
    StateT* state_ptr =
        checkpoint_state + static_cast<int64_t>(slot) * checkpoint_stride_0 +
        static_cast<int64_t>(v_head) * checkpoint_stride_1;

#pragma unroll
    for (int j = 0; j < v_dim_per_sg; ++j) {
      const int v_dim_id = head_v_dim_id + j;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        const int k_dim_id = k_bucket_size * sg_local_id + i;
        float value = 0.0f;
        if (v_dim_id < head_v_dim && k_dim_id < head_k_dim) {
          value = static_cast<float>(static_cast<T>(static_cast<float>(
              state_ptr[static_cast<int64_t>(v_dim_id) * checkpoint_stride_2 +
                        static_cast<int64_t>(k_dim_id) *
                            checkpoint_stride_3])));
        }
        state_local[j * k_bucket_size + i] = value;
        replay_delta[j * k_bucket_size + i] = 0.0f;
      }
    }

    float total_g = 0.0f;
#pragma unroll
    for (int c = 0; c < CacheLen; ++c) {
      if (c < wp) {
        const int phys = (base + c) & (CacheLen - 1);
        total_g +=
            g_cache[static_cast<int64_t>(slot) * num_v_heads * CacheLen +
                    v_head * CacheLen + phys];
      }
    }
    const float total_decay = sycl::exp(total_g);

    float hist_q[v_dim_per_sg][MaxSpecLen];
    float hist_k[v_dim_per_sg][MaxSpecLen];
#pragma unroll
    for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
      for (int s = 0; s < MaxSpecLen; ++s) {
        hist_q[j][s] = 0.0f;
        hist_k[j][s] = 0.0f;
      }
    }

    float prefix_g = 0.0f;
#pragma unroll
    for (int c = 0; c < CacheLen; ++c) {
      const bool hist_valid = c < wp;
      const int phys = (base + c) & (CacheLen - 1);
      float g_val = 0.0f;
      if (hist_valid) {
        g_val =
            g_cache[static_cast<int64_t>(slot) * num_v_heads * CacheLen +
                    v_head * CacheLen + phys];
      }
      prefix_g += g_val;
      const float replay_decay =
          hist_valid ? sycl::exp(total_g - prefix_g) : 0.0f;

      float khist[k_bucket_size];
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        const int k_dim_id = k_bucket_size * sg_local_id + i;
        float kv = 0.0f;
        if (hist_valid && k_dim_id < head_k_dim) {
          const int64_t k_offset =
              static_cast<int64_t>(slot) * num_k_heads * CacheLen *
                  head_k_dim +
              k_head * CacheLen * head_k_dim + phys * head_k_dim + k_dim_id;
          kv = load_cache_value(k_cache, k_offset, k_cache_dtype);
        }
        khist[i] = kv;
      }

      float score_q[MaxSpecLen];
      float score_k[MaxSpecLen];
#pragma unroll
      for (int s = 0; s < MaxSpecLen; ++s) {
        float sq = 0.0f;
        float sk = 0.0f;
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          sq += khist[i] * q_local[s][i];
          sk += khist[i] * k_local[s][i];
        }
        score_q[s] = sycl::reduce_over_group(sg, sq, sycl::plus<>());
        score_k[s] = sycl::reduce_over_group(sg, sk, sycl::plus<>());
      }

#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
        const int v_dim_id = head_v_dim_id + j;
        float d_scaled = 0.0f;
        if (hist_valid && v_dim_id < head_v_dim) {
          const int64_t d_offset =
              static_cast<int64_t>(slot) * num_v_heads * CacheLen *
                  head_v_dim +
              v_head * CacheLen * head_v_dim + phys * head_v_dim + v_dim_id;
          const float d_val =
              load_cache_value(d_cache, d_offset, d_cache_dtype);
          d_scaled = static_cast<float>(static_cast<T>(d_val * replay_decay));
        }
#pragma unroll
        for (int s = 0; s < MaxSpecLen; ++s) {
          hist_q[j][s] += d_scaled * score_q[s];
          hist_k[j][s] += d_scaled * score_k[s];
        }
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          replay_delta[j * k_bucket_size + i] += d_scaled * khist[i];
        }
      }
    }

    float state_for_hw[v_dim_per_sg * k_bucket_size];
#pragma unroll
    for (int j = 0; j < v_dim_per_sg; ++j) {
      const int v_dim_id = head_v_dim_id + j;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        const int k_dim_id = k_bucket_size * sg_local_id + i;
        const float replay_state =
            state_local[j * k_bucket_size + i] * total_decay +
            replay_delta[j * k_bucket_size + i];
        state_for_hw[j * k_bucket_size + i] =
            flush ? replay_state : state_local[j * k_bucket_size + i];
        if (v_dim_id < head_v_dim && k_dim_id < head_k_dim) {
          state_ptr[static_cast<int64_t>(v_dim_id) * checkpoint_stride_2 +
                    static_cast<int64_t>(k_dim_id) * checkpoint_stride_3] =
              static_cast<StateT>(state_for_hw[j * k_bucket_size + i]);
        }
      }
    }

    float hw_q[v_dim_per_sg][MaxSpecLen];
    float hw_k[v_dim_per_sg][MaxSpecLen];
#pragma unroll
    for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
      for (int s = 0; s < MaxSpecLen; ++s) {
        float bq = 0.0f;
        float bk = 0.0f;
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          const float st = state_for_hw[j * k_bucket_size + i];
          bq += st * q_local[s][i];
          bk += st * k_local[s][i];
        }
        bq = sycl::reduce_over_group(sg, bq, sycl::plus<>());
        bk = sycl::reduce_over_group(sg, bk, sycl::plus<>());
        if (flush) {
          hw_q[j][s] = bq;
          hw_k[j][s] = bk;
        } else {
          hw_q[j][s] = total_decay * bq + hist_q[j][s];
          hw_k[j][s] = total_decay * bk + hist_k[j][s];
        }
      }
    }

    float kk_mat[MaxSpecLen][MaxSpecLen];
    float kq_mat[MaxSpecLen][MaxSpecLen];
#pragma unroll
    for (int i_s = 0; i_s < MaxSpecLen; ++i_s) {
#pragma unroll
      for (int j_s = 0; j_s < MaxSpecLen; ++j_s) {
        float kk = 0.0f;
        float kqv = 0.0f;
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          kk += k_local[i_s][i] * k_local[j_s][i];
          kqv += k_local[i_s][i] * q_local[j_s][i];
        }
        kk_mat[i_s][j_s] =
            sycl::reduce_over_group(sg, kk, sycl::plus<>());
        kq_mat[i_s][j_s] =
            sycl::reduce_over_group(sg, kqv, sycl::plus<>());
      }
    }

    float A_mat[MaxSpecLen][MaxSpecLen];
    float inv_t[MaxSpecLen][MaxSpecLen];
    float term[MaxSpecLen][MaxSpecLen];
    float next_term[MaxSpecLen][MaxSpecLen];
#pragma unroll
    for (int i_s = 0; i_s < MaxSpecLen; ++i_s) {
#pragma unroll
      for (int j_s = 0; j_s < MaxSpecLen; ++j_s) {
        const bool lower =
            valid_s[i_s] && valid_s[j_s] && (i_s > j_s);
        A_mat[i_s][j_s] =
            lower ? beta_s[i_s] * sycl::exp(G_s[i_s] - G_s[j_s]) *
                        kk_mat[i_s][j_s]
                  : 0.0f;
        inv_t[i_s][j_s] = i_s == j_s ? 1.0f : 0.0f;
        term[i_s][j_s] = i_s == j_s ? 1.0f : 0.0f;
        next_term[i_s][j_s] = 0.0f;
      }
    }

#pragma unroll
    for (int p = 1; p < MaxSpecLen; ++p) {
#pragma unroll
      for (int i_s = 0; i_s < MaxSpecLen; ++i_s) {
#pragma unroll
        for (int j_s = 0; j_s < MaxSpecLen; ++j_s) {
          float acc = 0.0f;
#pragma unroll
          for (int l_s = 0; l_s < MaxSpecLen; ++l_s) {
            acc += term[i_s][l_s] * (-A_mat[l_s][j_s]);
          }
          next_term[i_s][j_s] = acc;
          inv_t[i_s][j_s] += acc;
        }
      }
#pragma unroll
      for (int i_s = 0; i_s < MaxSpecLen; ++i_s) {
#pragma unroll
        for (int j_s = 0; j_s < MaxSpecLen; ++j_s) {
          term[i_s][j_s] = next_term[i_s][j_s];
        }
      }
    }

    float D_spec[v_dim_per_sg][MaxSpecLen];
#pragma unroll
    for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
      for (int i_s = 0; i_s < MaxSpecLen; ++i_s) {
        D_spec[j][i_s] = 0.0f;
      }
    }

#pragma unroll
    for (int j = 0; j < v_dim_per_sg; ++j) {
      const int v_dim_id = head_v_dim_id + j;
      float R[MaxSpecLen];
#pragma unroll
      for (int s = 0; s < MaxSpecLen; ++s) {
        float v_val = 0.0f;
        if (valid_s[s] && v_dim_id < head_v_dim) {
          const int token = seq_start + s;
          v_val = static_cast<float>(
              v[token * num_v_heads * head_v_dim +
                v_head * head_v_dim + v_dim_id]);
        }
        R[s] = beta_s[s] * (v_val - expG_s[s] * hw_k[j][s]);
      }
#pragma unroll
      for (int i_s = 0; i_s < MaxSpecLen; ++i_s) {
        float acc = 0.0f;
#pragma unroll
        for (int j_s = 0; j_s < MaxSpecLen; ++j_s) {
          acc += inv_t[j_s][i_s] * R[j_s];
        }
        D_spec[j][i_s] = acc;
      }
    }

    if (sg_local_id == 0) {
#pragma unroll
      for (int s = 0; s < MaxSpecLen; ++s) {
        if (!valid_s[s]) {
          continue;
        }
        const int token = seq_start + s;
#pragma unroll
        for (int j = 0; j < v_dim_per_sg; ++j) {
          const int v_dim_id = head_v_dim_id + j;
          if (v_dim_id >= head_v_dim) {
            continue;
          }
          float df = 0.0f;
#pragma unroll
          for (int j_s = 0; j_s < MaxSpecLen; ++j_s) {
            if (valid_s[j_s] && j_s <= s) {
              df += D_spec[j][j_s] * sycl::exp(G_s[s] - G_s[j_s]) *
                    kq_mat[j_s][s];
            }
          }
          const float out_val = expG_s[s] * hw_q[j][s] + df;
          out[token * num_v_heads * head_v_dim +
              v_head * head_v_dim + v_dim_id] = static_cast<T>(out_val);
        }
      }
    }

#pragma unroll
    for (int s = 0; s < MaxSpecLen; ++s) {
      const int spec_pos = wp + s;
      const bool store_spec = valid_s[s] && spec_pos < CacheLen;
      const int phys = (base + spec_pos) & (CacheLen - 1);
      if (store_spec && sg_local_id == 0) {
#pragma unroll
        for (int j = 0; j < v_dim_per_sg; ++j) {
          const int v_dim_id = head_v_dim_id + j;
          if (v_dim_id < head_v_dim) {
            const int64_t d_offset =
                static_cast<int64_t>(slot) * num_v_heads * CacheLen *
                    head_v_dim +
                v_head * CacheLen * head_v_dim + phys * head_v_dim + v_dim_id;
            store_cache_value(
                d_cache, d_offset, d_cache_dtype, D_spec[j][s]);
          }
        }
      }
      if (store_spec && local_v_head == 0 && v_bucket_id == 0) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          const int k_dim_id = k_bucket_size * sg_local_id + i;
          if (k_dim_id < head_k_dim) {
            const int64_t k_offset =
                static_cast<int64_t>(slot) * num_k_heads * CacheLen *
                    head_k_dim +
                k_head * CacheLen * head_k_dim + phys * head_k_dim + k_dim_id;
            store_cache_value(
                k_cache, k_offset, k_cache_dtype, k_local[s][i]);
          }
        }
      }
      if (store_spec && item.get_local_linear_id() == 0) {
        g_cache[static_cast<int64_t>(slot) * num_v_heads * CacheLen +
                v_head * CacheLen + phys] = g_s[s];
      }
    }
  }

 private:
  T* out;
  const T* q;
  const T* k;
  const T* v;
  const T* a;
  const T* b;
  const float* A_log;
  const T* dt_bias;
  StateT* checkpoint_state;
  const int64_t checkpoint_stride_0;
  const int64_t checkpoint_stride_1;
  const int64_t checkpoint_stride_2;
  const int64_t checkpoint_stride_3;
  void* d_cache;
  void* k_cache;
  float* g_cache;
  const int d_cache_dtype;
  const int k_cache_dtype;
  const int* query_start_loc;
  const int64_t* ssm_state_indices;
  const int* write_pos;
  const int* cache_base;
  const int8_t* is_flush;
  int8_t* pending;
  int* pending_len;
  const bool write_pending_metadata;
  const int num_spec_decodes;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
  const float scale;
  const bool use_qk_l2norm;
  const int null_block_id;
};

template <
    typename T,
    typename StateT,
    int k_bucket_size,
    int MaxSpecLen,
    int CacheLen>
void gdn_replayssm_spec_launcher(
    sycl::queue& queue,
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& checkpoint_state,
    torch::Tensor& d_cache,
    torch::Tensor& k_cache,
    torch::Tensor& g_cache,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& ssm_state_indices,
    const torch::Tensor& write_pos,
    const torch::Tensor& cache_base,
    const torch::Tensor& is_flush,
    torch::Tensor& pending,
    torch::Tensor& pending_len,
    const bool write_pending_metadata,
    const float scale,
    const bool use_qk_l2norm,
    const int null_block_id) {
  using KERNEL =
      gdn_replayssm_spec_kernel<T, StateT, k_bucket_size, MaxSpecLen, CacheLen>;
  const int num_spec_decodes = ssm_state_indices.size(0);
  const int d_cache_dtype = replay_cache_dtype_tag(d_cache.scalar_type());
  const int k_cache_dtype = replay_cache_dtype_tag(k_cache.scalar_type());
  auto range =
      KERNEL::get_nd_range(num_spec_decodes, v.size(2), v.size(3));
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(out.data_ptr()),
        reinterpret_cast<const T*>(q.data_ptr()),
        reinterpret_cast<const T*>(k.data_ptr()),
        reinterpret_cast<const T*>(v.data_ptr()),
        reinterpret_cast<const T*>(a.data_ptr()),
        reinterpret_cast<const T*>(b.data_ptr()),
        reinterpret_cast<const float*>(A_log.data_ptr()),
        reinterpret_cast<const T*>(dt_bias.data_ptr()),
        reinterpret_cast<StateT*>(checkpoint_state.data_ptr()),
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        checkpoint_state.stride(2),
        checkpoint_state.stride(3),
        reinterpret_cast<void*>(d_cache.data_ptr()),
        reinterpret_cast<void*>(k_cache.data_ptr()),
        reinterpret_cast<float*>(g_cache.data_ptr()),
        d_cache_dtype,
        k_cache_dtype,
        reinterpret_cast<const int*>(query_start_loc.data_ptr()),
        reinterpret_cast<const int64_t*>(ssm_state_indices.data_ptr()),
        reinterpret_cast<const int*>(write_pos.data_ptr()),
        reinterpret_cast<const int*>(cache_base.data_ptr()),
        reinterpret_cast<const int8_t*>(is_flush.data_ptr()),
        reinterpret_cast<int8_t*>(pending.data_ptr()),
        reinterpret_cast<int*>(pending_len.data_ptr()),
        write_pending_metadata,
        num_spec_decodes,
        q.size(2),
        q.size(3),
        v.size(2),
        v.size(3),
        scale,
        use_qk_l2norm,
        null_block_id);
    cgh.parallel_for(range, task);
  });
}

template <
    typename T,
    typename StateT,
    int k_bucket_size,
    int MaxSpecLen>
void gdn_replayssm_spec_cache_dispatch(
    sycl::queue& queue,
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& checkpoint_state,
    torch::Tensor& d_cache,
    torch::Tensor& k_cache,
    torch::Tensor& g_cache,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& ssm_state_indices,
    const torch::Tensor& write_pos,
    const torch::Tensor& cache_base,
    const torch::Tensor& is_flush,
    torch::Tensor& pending,
    torch::Tensor& pending_len,
    const bool write_pending_metadata,
    const int max_cache_len,
    const float scale,
    const bool use_qk_l2norm,
    const int null_block_id) {
#define REPLAY_CACHE_CASE(cache_len_value)                                  \
  gdn_replayssm_spec_launcher<T, StateT, k_bucket_size, MaxSpecLen,          \
                              cache_len_value>(                             \
      queue, out, q, k, v, a, b, A_log, dt_bias, checkpoint_state, d_cache,  \
      k_cache, g_cache, query_start_loc, ssm_state_indices, write_pos,       \
      cache_base, is_flush, pending, pending_len, write_pending_metadata,      \
      scale, use_qk_l2norm, null_block_id)

  switch (max_cache_len) {
    case 2:
      REPLAY_CACHE_CASE(2);
      break;
    case 4:
      REPLAY_CACHE_CASE(4);
      break;
    case 8:
      REPLAY_CACHE_CASE(8);
      break;
    default:
      TORCH_CHECK(false, "Unsupported ReplaySSM cache length: ", max_cache_len);
  }
#undef REPLAY_CACHE_CASE
}

template <typename T, typename StateT, int k_bucket_size>
void gdn_replayssm_spec_len_dispatch(
    sycl::queue& queue,
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& checkpoint_state,
    torch::Tensor& d_cache,
    torch::Tensor& k_cache,
    torch::Tensor& g_cache,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& ssm_state_indices,
    const torch::Tensor& write_pos,
    const torch::Tensor& cache_base,
    const torch::Tensor& is_flush,
    torch::Tensor& pending,
    torch::Tensor& pending_len,
    const bool write_pending_metadata,
    const int max_cache_len,
    const int max_spec_len,
    const float scale,
    const bool use_qk_l2norm,
    const int null_block_id) {
#define REPLAY_SPEC_CASE(spec_len_value)                                      \
  gdn_replayssm_spec_cache_dispatch<T, StateT, k_bucket_size, spec_len_value>( \
      queue, out, q, k, v, a, b, A_log, dt_bias, checkpoint_state, d_cache,    \
      k_cache, g_cache, query_start_loc, ssm_state_indices, write_pos,         \
      cache_base, is_flush, pending, pending_len, write_pending_metadata,       \
      max_cache_len, scale, use_qk_l2norm, null_block_id)

  if (max_spec_len <= 1) {
    REPLAY_SPEC_CASE(1);
  } else if (max_spec_len <= 2) {
    REPLAY_SPEC_CASE(2);
  } else if (max_spec_len <= 4) {
    REPLAY_SPEC_CASE(4);
  } else {
    TORCH_CHECK(false, "Unsupported ReplaySSM max_spec_len: ", max_spec_len);
  }
#undef REPLAY_SPEC_CASE
}

template <typename T, typename StateT>
void gdn_replayssm_spec_bucket_dispatch(
    sycl::queue& queue,
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& checkpoint_state,
    torch::Tensor& d_cache,
    torch::Tensor& k_cache,
    torch::Tensor& g_cache,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& ssm_state_indices,
    const torch::Tensor& write_pos,
    const torch::Tensor& cache_base,
    const torch::Tensor& is_flush,
    torch::Tensor& pending,
    torch::Tensor& pending_len,
    const bool write_pending_metadata,
    const int max_cache_len,
    const int max_spec_len,
    const float scale,
    const bool use_qk_l2norm,
    const int null_block_id) {
  const int k_bucket_size = q.size(3) / 32;
  switch (k_bucket_size) {
    case 1:
      gdn_replayssm_spec_len_dispatch<T, StateT, 1>(
          queue, out, q, k, v, a, b, A_log, dt_bias, checkpoint_state,
          d_cache, k_cache, g_cache, query_start_loc, ssm_state_indices,
          write_pos, cache_base, is_flush, pending, pending_len,
          write_pending_metadata, max_cache_len, max_spec_len, scale,
          use_qk_l2norm, null_block_id);
      break;
    case 2:
      gdn_replayssm_spec_len_dispatch<T, StateT, 2>(
          queue, out, q, k, v, a, b, A_log, dt_bias, checkpoint_state,
          d_cache, k_cache, g_cache, query_start_loc, ssm_state_indices,
          write_pos, cache_base, is_flush, pending, pending_len,
          write_pending_metadata, max_cache_len, max_spec_len, scale,
          use_qk_l2norm, null_block_id);
      break;
    case 4:
      gdn_replayssm_spec_len_dispatch<T, StateT, 4>(
          queue, out, q, k, v, a, b, A_log, dt_bias, checkpoint_state,
          d_cache, k_cache, g_cache, query_start_loc, ssm_state_indices,
          write_pos, cache_base, is_flush, pending, pending_len,
          write_pending_metadata, max_cache_len, max_spec_len, scale,
          use_qk_l2norm, null_block_id);
      break;
    case 8:
      gdn_replayssm_spec_len_dispatch<T, StateT, 8>(
          queue, out, q, k, v, a, b, A_log, dt_bias, checkpoint_state,
          d_cache, k_cache, g_cache, query_start_loc, ssm_state_indices,
          write_pos, cache_base, is_flush, pending, pending_len,
          write_pending_metadata, max_cache_len, max_spec_len, scale,
          use_qk_l2norm, null_block_id);
      break;
    default:
      TORCH_CHECK(false, "Unsupported ReplaySSM head_k_dim bucket: ",
                  k_bucket_size);
  }
}

template <typename T>
void gdn_replayssm_spec_decode(
    sycl::queue& queue,
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& checkpoint_state,
    torch::Tensor& d_cache,
    torch::Tensor& k_cache,
    torch::Tensor& g_cache,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& ssm_state_indices,
    const torch::Tensor& write_pos,
    const torch::Tensor& cache_base,
    const torch::Tensor& is_flush,
    torch::Tensor& pending,
    torch::Tensor& pending_len,
    const bool write_pending_metadata,
    const int max_cache_len,
    const int max_spec_len,
    const float scale,
    const bool use_qk_l2norm,
    const int null_block_id) {
  if (checkpoint_state.scalar_type() == at::kFloat) {
    gdn_replayssm_spec_bucket_dispatch<T, float>(
        queue, out, q, k, v, a, b, A_log, dt_bias, checkpoint_state, d_cache,
        k_cache, g_cache, query_start_loc, ssm_state_indices, write_pos,
        cache_base, is_flush, pending, pending_len, write_pending_metadata,
        max_cache_len, max_spec_len, scale, use_qk_l2norm, null_block_id);
  } else if (checkpoint_state.scalar_type() == at::kBFloat16) {
    gdn_replayssm_spec_bucket_dispatch<T, sycl::ext::oneapi::bfloat16>(
        queue, out, q, k, v, a, b, A_log, dt_bias, checkpoint_state, d_cache,
        k_cache, g_cache, query_start_loc, ssm_state_indices, write_pos,
        cache_base, is_flush, pending, pending_len, write_pending_metadata,
        max_cache_len, max_spec_len, scale, use_qk_l2norm, null_block_id);
  } else if (checkpoint_state.scalar_type() == at::kHalf) {
    gdn_replayssm_spec_bucket_dispatch<T, sycl::half>(
        queue, out, q, k, v, a, b, A_log, dt_bias, checkpoint_state, d_cache,
        k_cache, g_cache, query_start_loc, ssm_state_indices, write_pos,
        cache_base, is_flush, pending, pending_len, write_pending_metadata,
        max_cache_len, max_spec_len, scale, use_qk_l2norm, null_block_id);
  } else {
    TORCH_CHECK(
        false,
        "checkpoint_state dtype must be float32/float16/bfloat16, but got ",
        checkpoint_state.scalar_type());
  }
}

template <typename T>
struct gdn_replayssm_copy_slots_kernel {
  static constexpr int group_size = 256;

  gdn_replayssm_copy_slots_kernel(
      T* d_cache,
      T* k_cache,
      float* g_cache,
      int* write_pos,
      int* cache_base,
      int8_t* is_flush,
      int8_t* pending,
      int* pending_len,
      T* conv_pending,
      const int64_t* src_indices,
      const int64_t* dst_indices,
      const int rows,
      const int num_slots,
      const int d_elems,
      const int k_elems,
      const int g_elems,
      const int conv_elems,
      const int total_elems,
      const int null_block_id)
      : d_cache(d_cache),
        k_cache(k_cache),
        g_cache(g_cache),
        write_pos(write_pos),
        cache_base(cache_base),
        is_flush(is_flush),
        pending(pending),
        pending_len(pending_len),
        conv_pending(conv_pending),
        src_indices(src_indices),
        dst_indices(dst_indices),
        rows(rows),
        num_slots(num_slots),
        d_elems(d_elems),
        k_elems(k_elems),
        g_elems(g_elems),
        conv_elems(conv_elems),
        total_elems(total_elems),
        null_block_id(null_block_id) {}

  static inline sycl::nd_range<1> get_nd_range(
      const int rows,
      const int total_elems) {
    const int row_elems = total_elems > 0 ? total_elems : 1;
    const int total = rows * row_elems;
    sycl::range<1> local(group_size);
    sycl::range<1> global((total + group_size - 1) / group_size);
    return sycl::nd_range<1>(global * local, local);
  }

  inline bool valid_slot(const int64_t slot) const {
    return slot > static_cast<int64_t>(null_block_id) &&
           slot < static_cast<int64_t>(num_slots);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int linear = item.get_global_linear_id();
    const int row_elems = total_elems > 0 ? total_elems : 1;
    const int total = rows * row_elems;
    if (linear >= total) {
      return;
    }

    const int row = linear / row_elems;
    const int offset = linear - row * row_elems;
    const int64_t src64 = src_indices[row];
    const int64_t dst64 = dst_indices[row];
    if (!valid_slot(src64) || !valid_slot(dst64)) {
      return;
    }
    const int src = static_cast<int>(src64);
    const int dst = static_cast<int>(dst64);

    if (offset == 0) {
      write_pos[dst] = write_pos[src];
      cache_base[dst] = cache_base[src];
      is_flush[dst] = is_flush[src];
      pending[dst] = pending[src];
      pending_len[dst] = pending_len[src];
    }

    int local = offset;
    if (local < d_elems) {
      d_cache[static_cast<int64_t>(dst) * d_elems + local] =
          d_cache[static_cast<int64_t>(src) * d_elems + local];
      return;
    }
    local -= d_elems;
    if (local < k_elems) {
      k_cache[static_cast<int64_t>(dst) * k_elems + local] =
          k_cache[static_cast<int64_t>(src) * k_elems + local];
      return;
    }
    local -= k_elems;
    if (local < g_elems) {
      g_cache[static_cast<int64_t>(dst) * g_elems + local] =
          g_cache[static_cast<int64_t>(src) * g_elems + local];
      return;
    }
    local -= g_elems;
    if (local < conv_elems) {
      conv_pending[static_cast<int64_t>(dst) * conv_elems + local] =
          conv_pending[static_cast<int64_t>(src) * conv_elems + local];
    }
  }

 private:
  T* d_cache;
  T* k_cache;
  float* g_cache;
  int* write_pos;
  int* cache_base;
  int8_t* is_flush;
  int8_t* pending;
  int* pending_len;
  T* conv_pending;
  const int64_t* src_indices;
  const int64_t* dst_indices;
  const int rows;
  const int num_slots;
  const int d_elems;
  const int k_elems;
  const int g_elems;
  const int conv_elems;
  const int total_elems;
  const int null_block_id;
};

struct gdn_replayssm_reset_slots_kernel {
  static constexpr int group_size = 256;

  gdn_replayssm_reset_slots_kernel(
      int* write_pos,
      int* cache_base,
      int8_t* is_flush,
      int8_t* pending,
      int* pending_len,
      const int64_t* state_indices,
      const int rows,
      const int num_slots,
      const int init_flush,
      const int null_block_id)
      : write_pos(write_pos),
        cache_base(cache_base),
        is_flush(is_flush),
        pending(pending),
        pending_len(pending_len),
        state_indices(state_indices),
        rows(rows),
        num_slots(num_slots),
        init_flush(init_flush),
        null_block_id(null_block_id) {}

  static inline sycl::nd_range<1> get_nd_range(const int rows) {
    sycl::range<1> local(group_size);
    sycl::range<1> global((rows + group_size - 1) / group_size);
    return sycl::nd_range<1>(global * local, local);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int row = item.get_global_linear_id();
    if (row >= rows) {
      return;
    }
    const int64_t slot64 = state_indices[row];
    if (slot64 <= static_cast<int64_t>(null_block_id) ||
        slot64 >= static_cast<int64_t>(num_slots)) {
      return;
    }
    const int slot = static_cast<int>(slot64);
    write_pos[slot] = 0;
    cache_base[slot] = 0;
    is_flush[slot] = static_cast<int8_t>(init_flush);
    pending[slot] = static_cast<int8_t>(0);
    pending_len[slot] = 0;
  }

 private:
  int* write_pos;
  int* cache_base;
  int8_t* is_flush;
  int8_t* pending;
  int* pending_len;
  const int64_t* state_indices;
  const int rows;
  const int num_slots;
  const int init_flush;
  const int null_block_id;
};

template <typename T>
void gdn_replayssm_copy_slots(
    sycl::queue& queue,
    torch::Tensor& d_cache,
    torch::Tensor& k_cache,
    torch::Tensor& g_cache,
    torch::Tensor& write_pos,
    torch::Tensor& cache_base,
    torch::Tensor& is_flush,
    torch::Tensor& pending,
    torch::Tensor& pending_len,
    torch::Tensor& conv_pending,
    const torch::Tensor& src_indices,
    const torch::Tensor& dst_indices,
    const int null_block_id) {
  using KERNEL = gdn_replayssm_copy_slots_kernel<T>;
  const int rows = std::min(src_indices.numel(), dst_indices.numel());
  if (rows <= 0) {
    return;
  }
  const int d_elems =
      static_cast<int>(d_cache.numel() / std::max<int64_t>(1, d_cache.size(0)));
  const int k_elems =
      static_cast<int>(k_cache.numel() / std::max<int64_t>(1, k_cache.size(0)));
  const int g_elems =
      static_cast<int>(g_cache.numel() / std::max<int64_t>(1, g_cache.size(0)));
  const int conv_elems = static_cast<int>(
      conv_pending.numel() / std::max<int64_t>(1, conv_pending.size(0)));
  const int total_elems = d_elems + k_elems + g_elems + conv_elems;
  auto range = KERNEL::get_nd_range(rows, total_elems);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(d_cache.data_ptr()),
        reinterpret_cast<T*>(k_cache.data_ptr()),
        reinterpret_cast<float*>(g_cache.data_ptr()),
        reinterpret_cast<int*>(write_pos.data_ptr()),
        reinterpret_cast<int*>(cache_base.data_ptr()),
        reinterpret_cast<int8_t*>(is_flush.data_ptr()),
        reinterpret_cast<int8_t*>(pending.data_ptr()),
        reinterpret_cast<int*>(pending_len.data_ptr()),
        reinterpret_cast<T*>(conv_pending.data_ptr()),
        reinterpret_cast<const int64_t*>(src_indices.data_ptr()),
        reinterpret_cast<const int64_t*>(dst_indices.data_ptr()),
        rows,
        d_cache.size(0),
        d_elems,
        k_elems,
        g_elems,
        conv_elems,
        total_elems,
        null_block_id);
    cgh.parallel_for(range, task);
  });
}

inline void gdn_replayssm_reset_slots(
    sycl::queue& queue,
    torch::Tensor& write_pos,
    torch::Tensor& cache_base,
    torch::Tensor& is_flush,
    torch::Tensor& pending,
    torch::Tensor& pending_len,
    const torch::Tensor& state_indices,
    const int init_flush,
    const int null_block_id) {
  using KERNEL = gdn_replayssm_reset_slots_kernel;
  const int rows = state_indices.numel();
  if (rows <= 0) {
    return;
  }
  auto range = KERNEL::get_nd_range(rows);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<int*>(write_pos.data_ptr()),
        reinterpret_cast<int*>(cache_base.data_ptr()),
        reinterpret_cast<int8_t*>(is_flush.data_ptr()),
        reinterpret_cast<int8_t*>(pending.data_ptr()),
        reinterpret_cast<int*>(pending_len.data_ptr()),
        reinterpret_cast<const int64_t*>(state_indices.data_ptr()),
        rows,
        write_pos.size(0),
        init_flush,
        null_block_id);
    cgh.parallel_for(range, task);
  });
}

template <typename T>
struct gdn_replayssm_commit_pending_kernel {
  static constexpr int group_size = 256;

  gdn_replayssm_commit_pending_kernel(
      T* conv_state,
      const int64_t conv_stride_0,
      const int64_t conv_stride_1,
      const int64_t conv_stride_2,
      int* write_pos,
      int* cache_base,
      int8_t* is_flush,
      int8_t* pending,
      const int* pending_len,
      const T* conv_pending,
      const int64_t pending_stride_0,
      const int64_t pending_stride_1,
      const int64_t pending_stride_2,
      const int* num_accepted_tokens,
      const int64_t* state_indices,
      const int rows,
      const int num_slots,
      const int conv_dim,
      const int conv_base_len,
      const int max_cache_len,
      const int max_spec_len,
      const int null_block_id)
      : conv_state(conv_state),
        conv_stride_0(conv_stride_0),
        conv_stride_1(conv_stride_1),
        conv_stride_2(conv_stride_2),
        write_pos(write_pos),
        cache_base(cache_base),
        is_flush(is_flush),
        pending(pending),
        pending_len(pending_len),
        conv_pending(conv_pending),
        pending_stride_0(pending_stride_0),
        pending_stride_1(pending_stride_1),
        pending_stride_2(pending_stride_2),
        num_accepted_tokens(num_accepted_tokens),
        state_indices(state_indices),
        rows(rows),
        num_slots(num_slots),
        conv_dim(conv_dim),
        conv_base_len(conv_base_len),
        max_cache_len(max_cache_len),
        max_spec_len(max_spec_len),
        null_block_id(null_block_id) {}

  static inline sycl::nd_range<1> get_nd_range(
      const int rows,
      const int conv_dim,
      const int conv_base_len) {
    const int elems_per_row = std::max(1, conv_dim * conv_base_len);
    const int total = rows * elems_per_row;
    sycl::range<1> local(group_size);
    sycl::range<1> global((total + group_size - 1) / group_size);
    return sycl::nd_range<1>(global * local, local);
  }

  inline int slot_for_row(const int row) const {
    const int64_t raw_slot = state_indices[row];
    if (raw_slot <= static_cast<int64_t>(null_block_id)) {
      return 0;
    }
    if (raw_slot >= static_cast<int64_t>(num_slots)) {
      return 0;
    }
    return static_cast<int>(raw_slot);
  }

  inline bool active_for_row(const int row, const int slot) const {
    const int64_t raw_slot = state_indices[row];
    return raw_slot > static_cast<int64_t>(null_block_id) &&
           raw_slot < static_cast<int64_t>(num_slots) &&
           pending[slot] != 0;
  }

  inline int accepted_for_row(
      const int row,
      const int slot,
      const bool active) const {
    if (!active) {
      return 0;
    }
    int accepted = num_accepted_tokens[row];
    if (accepted < 0) {
      accepted = 0;
    }
    const int prev_len = pending_len[slot];
    if (accepted > prev_len) {
      accepted = prev_len;
    }
    return accepted;
  }

  void operator()(sycl::nd_item<1> item) const {
    const int elems_per_row = sycl::max(1, conv_dim * conv_base_len);
    const int linear = item.get_global_linear_id();
    const int total = rows * elems_per_row;
    if (linear >= total) {
      return;
    }

    const int row = linear / elems_per_row;
    const int elem = linear - row * elems_per_row;
    const int slot = slot_for_row(row);
    const bool active = active_for_row(row, slot);
    const int accepted = accepted_for_row(row, slot, active);
    if (!active) {
      return;
    }

    if (conv_base_len > 0 && elem < conv_dim * conv_base_len) {
      const int state_pos = elem / conv_dim;
      const int conv_elem = elem - state_pos * conv_dim;
      const int source_pos = accepted + state_pos;
      T value = T(0);
      if (source_pos < conv_base_len) {
        value = conv_state[static_cast<int64_t>(slot) * conv_stride_0 +
                           static_cast<int64_t>(conv_elem) * conv_stride_1 +
                           static_cast<int64_t>(source_pos) * conv_stride_2];
      } else {
        const int pending_pos = source_pos - conv_base_len;
        value = conv_pending[static_cast<int64_t>(slot) * pending_stride_0 +
                             static_cast<int64_t>(pending_pos) * pending_stride_1 +
                             static_cast<int64_t>(conv_elem) * pending_stride_2];
      }
      conv_state[static_cast<int64_t>(slot) * conv_stride_0 +
                 static_cast<int64_t>(conv_elem) * conv_stride_1 +
                 static_cast<int64_t>(state_pos) * conv_stride_2] = value;
    }

    // Cursor update: run once per row on work item d==0.
    if (elem == 0) {
      const int old_wp = write_pos[slot];
      const int old_base = cache_base[slot];
      const bool old_flush = is_flush[slot] != 0;
      const bool flush_now = accepted > 0 && old_flush;
      const int new_base =
          flush_now ? (old_base + old_wp) & (max_cache_len - 1) : old_base;
      const int new_wp = old_flush ? accepted : old_wp + accepted;
      const bool next_flush = (new_wp + 2 * max_spec_len) > max_cache_len;
      write_pos[slot] = new_wp;
      cache_base[slot] = new_base;
      is_flush[slot] = next_flush ? int8_t(1) : int8_t(0);
      pending[slot] = int8_t(0);
    }
  }

 private:
  T* conv_state;
  const int64_t conv_stride_0;
  const int64_t conv_stride_1;
  const int64_t conv_stride_2;
  int* write_pos;
  int* cache_base;
  int8_t* is_flush;
  int8_t* pending;
  const int* pending_len;
  const T* conv_pending;
  const int64_t pending_stride_0;
  const int64_t pending_stride_1;
  const int64_t pending_stride_2;
  const int* num_accepted_tokens;
  const int64_t* state_indices;
  const int rows;
  const int num_slots;
  const int conv_dim;
  const int conv_base_len;
  const int max_cache_len;
  const int max_spec_len;
  const int null_block_id;
};

template <typename T>
void gdn_replayssm_commit_pending(
    sycl::queue& queue,
    torch::Tensor& conv_state,
    torch::Tensor& write_pos,
    torch::Tensor& cache_base,
    torch::Tensor& is_flush,
    torch::Tensor& pending,
    const torch::Tensor& pending_len,
    const torch::Tensor& conv_pending,
    const torch::Tensor& num_accepted_tokens,
    const torch::Tensor& state_indices,
    const int max_cache_len,
    const int max_spec_len,
    const int conv_base_len,
    const int null_block_id) {
  using KERNEL = gdn_replayssm_commit_pending_kernel<T>;
  const int rows = std::min(num_accepted_tokens.numel(), state_indices.numel());
  if (rows <= 0) {
    return;
  }
  auto range = KERNEL::get_nd_range(rows, conv_state.size(1), conv_base_len);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        reinterpret_cast<T*>(conv_state.data_ptr()),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        reinterpret_cast<int*>(write_pos.data_ptr()),
        reinterpret_cast<int*>(cache_base.data_ptr()),
        reinterpret_cast<int8_t*>(is_flush.data_ptr()),
        reinterpret_cast<int8_t*>(pending.data_ptr()),
        reinterpret_cast<const int*>(pending_len.data_ptr()),
        reinterpret_cast<const T*>(conv_pending.data_ptr()),
        conv_pending.stride(0),
        conv_pending.stride(1),
        conv_pending.stride(2),
        reinterpret_cast<const int*>(num_accepted_tokens.data_ptr()),
        reinterpret_cast<const int64_t*>(state_indices.data_ptr()),
        rows,
        conv_state.size(0),
        conv_state.size(1),
        conv_base_len,
        max_cache_len,
        max_spec_len,
        null_block_id);
    cgh.parallel_for(range, task);
  });
}

}  // namespace spec_decode
}  // namespace gdn
