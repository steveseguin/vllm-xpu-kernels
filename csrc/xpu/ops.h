#pragma once

#include <torch/all.h>

torch::Tensor qwen_gemma_rms_norm_f32_weight_out(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    torch::Tensor& output,
    double epsilon);

/**
 * Make sure the shape of A and B is correctly setting before calling below gemm
 * method implemented with OneDNN.
 *  A should be one of [b, m, k] and [m, k] or [m, k//2] in fp4 precision
 *  B should be [k, n] or [k//8, n] in int4 precision, where [k//8, n] indicates
 * a packed representation with 8 int4 values packed into one byte along the k
 * dimension.
 */
// Computes A @ B into a newly allocated output tensor using `out_dtype`
// (defaulting to fp16).
torch::Tensor fp8_gemm(
    const torch::Tensor& A,
    const torch::Tensor& B,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& A_scale_,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_);

// Same as fp8_gemm, but writes the result in place into `out` (its dtype,
// shape and device must already match A/B) and returns `out` itself.
torch::Tensor fp8_gemm_out(
    torch::Tensor out,
    const torch::Tensor& A,
    const torch::Tensor& B,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& A_scale_,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_);

torch::Tensor fp8_gemm_w8a16(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_);

torch::Tensor fp4_gemm(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const torch::Tensor& A_scale,
    const torch::Tensor& B_scale,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& bias);

torch::Tensor int4_gemm_w4a16(
    const torch::Tensor& A_,
    const torch::Tensor& B,
    const std::optional<torch::Tensor>& bias,
    const torch::Tensor& B_scale,
    const torch::Tensor& B_zp,
    int64_t group_size,
    const std::optional<torch::Tensor>& g_idx,
    bool input_dependency);

torch::Tensor int4_gemm_w4a8(
    const torch::Tensor& A_,
    const torch::Tensor& A_scale,
    const torch::Tensor& A_zp,
    const torch::Tensor& B,
    const torch::Tensor& B_scale,
    const torch::Tensor& B_zp,
    int64_t group_size,
    const std::optional<torch::Tensor>& g_idx,
    const std::optional<torch::Tensor>& bias);

torch::Tensor int8_gemm_w8a8(
    const torch::Tensor& A,
    const torch::Tensor& A_scale,
    const torch::Tensor& B,
    const torch::Tensor& B_scale,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& bias);

torch::Tensor int8_gemm_w8a8_out(
    const torch::Tensor& A,
    const torch::Tensor& A_scale,
    const torch::Tensor& B,
    const torch::Tensor& B_scale,
    torch::Tensor& output,
    const std::optional<torch::Tensor>& bias);

std::tuple<torch::Tensor, torch::Tensor> per_token_quant_int8_xpu(
    const torch::Tensor& x);

std::tuple<torch::Tensor, torch::Tensor> per_token_quant_int8_xpu_out(
    const torch::Tensor& x,
    torch::Tensor& q,
    torch::Tensor& scales);

std::tuple<torch::Tensor, torch::Tensor> silu_and_mul_quant_int8_xpu(
    const torch::Tensor& x);

std::tuple<torch::Tensor, torch::Tensor> silu_and_mul_quant_int8_xpu_out(
    const torch::Tensor& x,
    torch::Tensor& q,
    torch::Tensor& scales);

#ifdef VLLM_MOE_ENABLED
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
    int64_t execute_mode);

torch::Tensor qwen36_rows_per_expert_offsets_int64_out(
    torch::Tensor rows_per_expert,
    torch::Tensor offsets);

torch::Tensor qwen36_topk_ids_to_active_expert_ids_int32_out(
    torch::Tensor topk_ids,
    torch::Tensor active_expert_ids,
    int64_t topk);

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
    int64_t num_experts);

torch::Tensor qwen36_moe_w8a8_full_layerlet(
    torch::Tensor hidden_states,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor workspace,
    torch::Tensor remapped_hidden_states,
    torch::Tensor unpermuted_row_to_permuted_row,
    torch::Tensor expert_first_token_offset,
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
    torch::Tensor output,
    int64_t hidden_size,
    int64_t inter_size,
    int64_t num_experts);

torch::Tensor qwen36_shared_expert_w8a8_out(
    const torch::Tensor& hidden_states,
    torch::Tensor& hidden_q,
    torch::Tensor& hidden_scales,
    const torch::Tensor& gate_up_w,
    const torch::Tensor& gate_up_w_scales,
    torch::Tensor& gate_up_out,
    torch::Tensor& act_q,
    torch::Tensor& act_scales,
    const torch::Tensor& down_w,
    const torch::Tensor& down_w_scales,
    torch::Tensor& down_out,
    const torch::Tensor& expert_gate_w,
    torch::Tensor& output);
#endif

std::tuple<at::Tensor, at::Tensor> deepseek_scaling_rope(
    const at::Tensor& positions,
    const at::Tensor& query,
    const at::Tensor& key,
    const c10::optional<at::Tensor>& offsets_opt,
    const at::Tensor& cos_sin_cache,
    int64_t rotary_dim,
    bool is_neox);

void multimodal_rotary_embedding(
    torch::Tensor& positions,  // [num_mrope_sections, num_tokens]
    torch::Tensor& query,
    std::optional<torch::Tensor> key,
    int64_t head_size,
    torch::Tensor& cos_sin_cache,  // [max_position, rot_dim]
    bool is_neox,
    std::vector<int64_t> mrope_section);  // host int list [num_mrope_sections]

#ifdef VLLM_GDN_ENABLED
void gdn_attention(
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
    const int64_t num_prefills,
    const int64_t num_decodes,
    const std::optional<torch::Tensor>& has_initial_state,
    const torch::Tensor& non_spec_query_start_loc,
    const torch::Tensor& non_spec_state_indices_tensor,
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const bool reorder_input);

void gdn_attention_spec_decode(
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
    const torch::Tensor& spec_query_start_loc,
    const torch::Tensor& spec_state_indices_tensor,
    const torch::Tensor& spec_token_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int64_t num_spec_decodes,
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const bool reorder_input);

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
    const bool reorder_input);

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
    const bool reorder_input);

void gdn_replayssm_spec_decode(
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
    const int64_t max_cache_len,
    const int64_t max_spec_len,
    const double scale,
    const bool use_qk_l2norm_in_kernel,
    const int64_t null_block_id);
void gdn_replayssm_stage_conv(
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
    const int64_t num_spec_decodes,
    const int64_t num_actual_tokens,
    const int64_t max_spec_len,
    const std::string& activation,
    const int64_t null_block_id);

void gdn_replayssm_copy_slots(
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
    const int64_t null_block_id);

void gdn_replayssm_reset_slots(
    torch::Tensor& write_pos,
    torch::Tensor& cache_base,
    torch::Tensor& is_flush,
    torch::Tensor& pending,
    torch::Tensor& pending_len,
    const torch::Tensor& state_indices,
    const int64_t init_flush,
    const int64_t null_block_id);

void gdn_replayssm_commit_pending(
    torch::Tensor& conv_state,
    torch::Tensor& write_pos,
    torch::Tensor& cache_base,
    torch::Tensor& is_flush,
    torch::Tensor& pending,
    const torch::Tensor& pending_len,
    const torch::Tensor& conv_pending,
    const torch::Tensor& num_accepted_tokens,
    const torch::Tensor& state_indices,
    const int64_t max_cache_len,
    const int64_t max_spec_len,
    const int64_t conv_base_len,
    const int64_t null_block_id);
#endif

bool is_bmg(int64_t device_index);

bool is_pvc(int64_t device_index);

void kv_cache_copy_slots(
    torch::Tensor& kv_cache,
    const torch::Tensor& source_slots,
    const torch::Tensor& destination_slots);

void paged_tree_attention_xpu(
    torch::Tensor& output,
    const torch::Tensor& query,
    const torch::Tensor& key_cache,
    const torch::Tensor& value_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    const torch::Tensor& tree_bias,
    const double scale);

void exponential_2d_(
    torch::Tensor& tensor,
    torch::Tensor& seeds,  // should on CPU
    const double lambda);

void topk_topp_sampler(
    torch::Tensor& random_sampled,
    const std::optional<torch::Tensor>& logits_to_return,
    torch::Tensor& logits,
    const std::optional<torch::Tensor>& k,
    const std::optional<torch::Tensor>& p,
    const std::string& logprobs_mode,
    torch::Tensor& seeds,  // should on CPU
    const double lambda);

#ifdef VLLM_MQA_LOGITS_ENABLED
torch::Tensor fp8_mqa_logits(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& kv_scales,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke);

torch::Tensor fp8_paged_mqa_logits(
    const torch::Tensor& q_fp8,
    const torch::Tensor& kv_cache_fp8,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_tables,
    const c10::optional<at::Tensor>& schedule_metadata,
    int64_t max_model_len);
#endif
