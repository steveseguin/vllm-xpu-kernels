#include "core/registration.h"
#include "xpu/ops.h"
#ifdef VLLM_MOE_ENABLED
  #include "xpu/grouped_gemm/grouped_gemm_interface.h"
#endif
#include "xpu/lora/lora_ops.h"

#include <torch/library.h>
#include <torch/version.h>

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, xpu_ops) {
  at::Tag stride_tag = at::Tag::needs_fixed_stride_order;

  // fp8_gemm is exposed as two schemas sharing one C++ implementation:
  // a pure functional variant, and an explicit out-variant. Keeping the
  // mutable `out` out of the functional schema is required for
  // torch.compile: a `Tensor(a!)?` argument makes functionalization wrap
  // every call in `auto_functionalized`, which Inductor cannot decompose
  // for optional mutable tensors.
  xpu_ops.def(
      "qwen_gemma_rms_norm_f32_weight_out(Tensor input, Tensor weight, "
      "Tensor! output, float epsilon) -> Tensor");
  xpu_ops.impl(
      "qwen_gemma_rms_norm_f32_weight_out",
      torch::kXPU,
      &qwen_gemma_rms_norm_f32_weight_out);

  xpu_ops.def(
      "fp8_gemm(Tensor A, Tensor B, ScalarType? out_dtype, Tensor? A_scale_, "
      "Tensor? B_scale_, Tensor? bias_) -> Tensor");
  xpu_ops.impl("fp8_gemm", torch::kXPU, &fp8_gemm);

  // Writes the result in place into `out` (whose shape and device must
  // already match A/B) and returns it.
  xpu_ops.def(
      "fp8_gemm_out(Tensor(a!) out, Tensor A, Tensor B, ScalarType? out_dtype, "
      "Tensor? A_scale_, Tensor? B_scale_, Tensor? bias_) -> Tensor");
  xpu_ops.impl("fp8_gemm_out", torch::kXPU, &fp8_gemm_out);

  xpu_ops.def(
      "fp8_gemm_w8a16(Tensor A, Tensor B, Tensor? B_scale_, "
      "Tensor? bias_) -> Tensor");
  xpu_ops.impl("fp8_gemm_w8a16", torch::kXPU, &fp8_gemm_w8a16);

  xpu_ops.def(
      "fp4_gemm(Tensor A, Tensor B, Tensor A_scale, Tensor B_scale, "
      "ScalarType? out_dtype, Tensor? bias_) -> Tensor");
  xpu_ops.impl("fp4_gemm", torch::kXPU, &fp4_gemm);

  xpu_ops.def(
      "int4_gemm_w4a16(Tensor A, Tensor B, Tensor? bias, Tensor B_scale, "
      "Tensor B_zp, int group_size, Tensor? g_idx, "
      "bool input_dependency=False) -> Tensor");
  xpu_ops.impl("int4_gemm_w4a16", torch::kXPU, &int4_gemm_w4a16);

  xpu_ops.def(
      "int4_gemm_w4a8(Tensor A_, Tensor A_scale, Tensor A_zp, Tensor B, "
      "Tensor B_scale, Tensor B_zp, int group_size, Tensor? g_idx, Tensor? "
      "bias) -> Tensor");
  xpu_ops.impl("int4_gemm_w4a8", torch::kXPU, &int4_gemm_w4a8);

  xpu_ops.def(
      "int8_gemm_w8a8(Tensor A, Tensor A_scale, Tensor B, Tensor B_scale, "
      "ScalarType? out_dtype, Tensor? bias) -> Tensor");
  xpu_ops.impl("int8_gemm_w8a8", torch::kXPU, &int8_gemm_w8a8);

  xpu_ops.def(
      "int8_gemm_w8a8_out(Tensor A, Tensor A_scale, Tensor B, Tensor B_scale, "
      "Tensor! output, Tensor? bias) -> Tensor");
  xpu_ops.impl("int8_gemm_w8a8_out", torch::kXPU, &int8_gemm_w8a8_out);

  xpu_ops.def("per_token_quant_int8_xpu(Tensor x) -> (Tensor, Tensor)");
  xpu_ops.impl("per_token_quant_int8_xpu", torch::kXPU, &per_token_quant_int8_xpu);

  xpu_ops.def(
      "per_token_quant_int8_xpu_out(Tensor x, Tensor! q, Tensor! scales) -> "
      "(Tensor, Tensor)");
  xpu_ops.impl(
      "per_token_quant_int8_xpu_out",
      torch::kXPU,
      &per_token_quant_int8_xpu_out);

  xpu_ops.def("silu_and_mul_quant_int8_xpu(Tensor x) -> (Tensor, Tensor)");
  xpu_ops.impl(
      "silu_and_mul_quant_int8_xpu",
      torch::kXPU,
      &silu_and_mul_quant_int8_xpu);

  xpu_ops.def(
      "silu_and_mul_quant_int8_xpu_out(Tensor x, Tensor! q, Tensor! scales) -> "
      "(Tensor, Tensor)");
  xpu_ops.impl(
      "silu_and_mul_quant_int8_xpu_out",
      torch::kXPU,
      &silu_and_mul_quant_int8_xpu_out);

#ifdef VLLM_MOE_ENABLED
  xpu_ops.def(
      "cutlass_grouped_gemm_interface(Tensor ptr_A, Tensor ptr_B, Tensor? "
      "ptr_scales, "
      "Tensor? ptr_bias, "
      "Tensor "
      "ptr_D, Tensor "
      "rows_per_expert, int N, int K, int "
      "num_experts, bool is_B_int4, bool is_B_mxfp4) -> "
      "Tensor");
  xpu_ops.impl(
      "cutlass_grouped_gemm_interface",
      torch::kXPU,
      &cutlass_grouped_gemm_interface);

  xpu_ops.def(
      "cutlass_grouped_gemm_w8a8_int8_interface(Tensor ptr_A, Tensor "
      "ptr_A_scales, Tensor ptr_B, Tensor ptr_B_scales, Tensor? ptr_bias, "
      "Tensor ptr_D, Tensor rows_per_expert, int N, int K, int num_experts) "
      "-> Tensor");
  xpu_ops.impl(
      "cutlass_grouped_gemm_w8a8_int8_interface",
      torch::kXPU,
      &cutlass_grouped_gemm_w8a8_int8_interface);

  xpu_ops.def(
      "cutlass_grouped_gemm_w8a8_int8_offsets_interface(Tensor ptr_A, Tensor "
      "ptr_A_scales, Tensor ptr_B, Tensor ptr_B_scales, Tensor? ptr_bias, "
      "Tensor ptr_D, Tensor expert_first_token_offset, int N, int K, int "
      "num_experts) -> Tensor");
  xpu_ops.impl(
      "cutlass_grouped_gemm_w8a8_int8_offsets_interface",
      torch::kXPU,
      &cutlass_grouped_gemm_w8a8_int8_offsets_interface);

  xpu_ops.def(
      "cutlass_grouped_gemm_w8a8_int8_active_offsets_interface(Tensor ptr_A, "
      "Tensor ptr_A_scales, Tensor ptr_B, Tensor ptr_B_scales, Tensor? "
      "ptr_bias, Tensor ptr_D, Tensor expert_first_token_offset, Tensor "
      "active_expert_ids, int N, int K, int num_experts, int "
      "num_active_experts) -> Tensor");
  xpu_ops.impl(
      "cutlass_grouped_gemm_w8a8_int8_active_offsets_interface",
      torch::kXPU,
      &cutlass_grouped_gemm_w8a8_int8_active_offsets_interface);

  xpu_ops.def(
      "cutlass_grouped_gemm_w8a8_int8_topk8_gemm1_interface(Tensor ptr_A, "
      "Tensor ptr_A_scales, Tensor ptr_B, Tensor ptr_B_scales, Tensor? "
      "ptr_bias, Tensor ptr_D, Tensor topk_ids, Tensor "
      "unpermuted_row_to_permuted_row, int N, int K, int num_experts) -> "
      "Tensor");
  xpu_ops.impl(
      "cutlass_grouped_gemm_w8a8_int8_topk8_gemm1_interface",
      torch::kXPU,
      &cutlass_grouped_gemm_w8a8_int8_topk8_gemm1_interface);

  xpu_ops.def(
      "qwen36_moe_onednn_sidecar_probe(Tensor hidden_states, Tensor "
      "topk_weights, Tensor topk_ids, Tensor w13, Tensor w13_scales, Tensor "
      "w2, Tensor w2_scales, Tensor output, Tensor remapped_hidden_states, "
      "Tensor rows_per_expert, Tensor unpermuted_row_to_permuted_row, Tensor "
      "gemm1_a, Tensor gemm1_a_scales, Tensor gemm1_output, Tensor "
      "act_output, Tensor gemm2_a, Tensor gemm2_a_scales, Tensor "
      "gemm2_output, Tensor? onednn_grouped_offsets, int layer_index, "
      "bool dry_create_descriptors, int execute_mode) -> Tensor");
  xpu_ops.impl(
      "qwen36_moe_onednn_sidecar_probe",
      torch::kXPU,
      &qwen36_moe_onednn_sidecar_probe);

  xpu_ops.def(
      "qwen36_rows_per_expert_offsets_int64_out(Tensor rows_per_expert, "
      "Tensor! offsets) -> Tensor");
  xpu_ops.impl(
      "qwen36_rows_per_expert_offsets_int64_out",
      torch::kXPU,
      &qwen36_rows_per_expert_offsets_int64_out);

  xpu_ops.def(
      "qwen36_topk_ids_to_active_expert_ids_int32_out(Tensor topk_ids, "
      "Tensor! active_expert_ids, int topk) -> Tensor");
  xpu_ops.impl(
      "qwen36_topk_ids_to_active_expert_ids_int32_out",
      torch::kXPU,
      &qwen36_topk_ids_to_active_expert_ids_int32_out);

  xpu_ops.def(
      "qwen36_moe_w8a8_middle_layerlet(Tensor gemm1_a, Tensor "
      "gemm1_a_scales, Tensor w13, Tensor w13_scales, Tensor? w13_bias, "
      "Tensor gemm1_output, Tensor gemm2_a, Tensor gemm2_a_scales, Tensor "
      "w2, Tensor w2_scales, Tensor? w2_bias, Tensor gemm2_output, Tensor "
      "expert_first_token_offset, int gemm1_n, int gemm1_k, int gemm2_n, "
      "int gemm2_k, int num_experts) -> Tensor");
  xpu_ops.impl(
      "qwen36_moe_w8a8_middle_layerlet",
      torch::kXPU,
      &qwen36_moe_w8a8_middle_layerlet);
  xpu_ops.def(
      "qwen36_moe_w8a8_full_layerlet(Tensor hidden_states, Tensor topk_ids, "
      "Tensor topk_weights, Tensor workspace, Tensor remapped_hidden_states, "
      "Tensor unpermuted_row_to_permuted_row, Tensor "
      "expert_first_token_offset, Tensor gemm1_a, Tensor gemm1_a_scales, "
      "Tensor w13, Tensor w13_scales, Tensor? w13_bias, Tensor gemm1_output, "
      "Tensor gemm2_a, Tensor gemm2_a_scales, Tensor w2, Tensor w2_scales, "
      "Tensor? w2_bias, Tensor gemm2_output, Tensor output, int hidden_size, "
      "int inter_size, int num_experts) -> Tensor");
  xpu_ops.impl(
      "qwen36_moe_w8a8_full_layerlet",
      torch::kXPU,
      &qwen36_moe_w8a8_full_layerlet);

  xpu_ops.def(
      "qwen36_shared_expert_w8a8_out(Tensor hidden_states, Tensor! hidden_q, "
      "Tensor! hidden_scales, Tensor gate_up_w, Tensor gate_up_w_scales, "
      "Tensor! gate_up_out, Tensor! act_q, Tensor! act_scales, Tensor down_w, "
      "Tensor down_w_scales, Tensor! down_out, Tensor expert_gate_w, "
      "Tensor! output) -> Tensor");
  xpu_ops.impl(
      "qwen36_shared_expert_w8a8_out",
      torch::kXPU,
      &qwen36_shared_expert_w8a8_out);
#endif

  xpu_ops.def(
      "deepseek_scaling_rope(Tensor! positions, Tensor! query, Tensor! key, "
      "Tensor? offsets_opt, Tensor! cos_sin_cache, int rotary_dim, bool "
      "is_neox_style) "
      "-> (Tensor, Tensor)");
  xpu_ops.impl("deepseek_scaling_rope", torch::kXPU, &deepseek_scaling_rope);

  // Multi-modal Rotary Embedding (M-RoPE) — used by e.g. Qwen2-VL.
  // positions has shape [num_mrope_sections, num_tokens]; mrope_section is
  // an int32 device tensor of length num_mrope_sections that partitions the
  // rotation dimensions across positional axes (e.g. time / height / width).
  xpu_ops.def(
      "multimodal_rotary_embedding(Tensor positions, Tensor! query,"
      "                            Tensor!? key, int head_size,"
      "                            Tensor cos_sin_cache, bool is_neox,"
      "                            int[] mrope_section) -> ()");
  xpu_ops.impl(
      "multimodal_rotary_embedding", torch::kXPU, &multimodal_rotary_embedding);

  xpu_ops.def(
      "bgmv_shrink(Tensor! outputs, Tensor inputs, Tensor weights, Tensor "
      "indices, float scale) -> ()");
  xpu_ops.impl("bgmv_shrink", torch::kXPU, &bgmv_shrink);

  xpu_ops.def(
      "bgmv_expand(Tensor! outputs, Tensor inputs, Tensor weights, Tensor "
      "indices, bool add_to_output) -> ()");
  xpu_ops.impl("bgmv_expand", torch::kXPU, &bgmv_expand);

  xpu_ops.def(
      "bgmv_expand_slice(Tensor! outputs, Tensor inputs, Tensor weights, "
      "Tensor indices, int slice_offset, int slice_size, bool add_to_output) "
      "-> ()");
  xpu_ops.impl("bgmv_expand_slice", torch::kXPU, &bgmv_expand_slice);

#ifdef VLLM_GDN_ENABLED
  xpu_ops.def(
      "gdn_attention(Tensor! core_attn_out, Tensor! z, Tensor "
      "projected_states_qkvz, Tensor projected_states_ba,"
      "int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim,"
      "Tensor! conv_state, Tensor! ssm_state, Tensor conv_weights, Tensor? "
      "conv_bias, str activation, Tensor A_log, Tensor dt_bias,"
      "int num_prefills, int num_decodes, Tensor? has_initial_state, Tensor "
      "non_spec_query_start_loc,"
      "Tensor non_spec_state_indices_tensor, int num_actual_tokens, int "
      "tp_size, bool reorder_input) -> ()");
  xpu_ops.impl("gdn_attention", torch::kXPU, &gdn_attention);
  xpu_ops.def(
      "gdn_attention_spec_decode(Tensor! core_attn_out, Tensor! z, Tensor "
      "projected_states_qkvz, Tensor projected_states_ba,"
      "int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim,"
      "Tensor! conv_state, Tensor! ssm_state, Tensor conv_weights, Tensor? "
      "conv_bias, str activation, Tensor A_log, Tensor dt_bias,"
      "Tensor spec_query_start_loc, Tensor spec_state_indices_tensor, Tensor "
      "spec_token_indices, Tensor? num_accepted_tokens, int num_spec_decodes, "
      "int num_actual_tokens, int tp_size, bool reorder_input) -> ()");
  xpu_ops.impl(
      "gdn_attention_spec_decode",
      torch::kXPU,
      &gdn_attention_spec_decode);
  xpu_ops.def(
      "gdn_attention_indexed_decode(Tensor! core_attn_out, Tensor! z, Tensor "
      "projected_states_qkvz, Tensor projected_states_ba,"
      "int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim,"
      "Tensor! conv_state, Tensor! ssm_state, Tensor conv_weights, Tensor? "
      "conv_bias, str activation, Tensor A_log, Tensor dt_bias,"
      "Tensor token_indices, Tensor state_indices, Tensor? "
      "source_state_indices, int num_decodes, int num_actual_tokens, int "
      "tp_size, bool reorder_input) -> ()");
  xpu_ops.impl(
      "gdn_attention_indexed_decode",
      torch::kXPU,
      &gdn_attention_indexed_decode);
  xpu_ops.def(
      "gdn_attention_tree_indexed_decode(Tensor! core_attn_out, Tensor! z, "
      "Tensor projected_states_qkvz, Tensor projected_states_ba,"
      "int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim,"
      "Tensor! conv_state, Tensor! ssm_state, Tensor conv_weights, Tensor? "
      "conv_bias, str activation, Tensor A_log, Tensor dt_bias,"
      "Tensor token_indices, Tensor state_indices, Tensor "
      "source_state_indices, int num_decodes, int num_actual_tokens, int "
      "tp_size, bool reorder_input) -> ()");
  xpu_ops.impl(
      "gdn_attention_tree_indexed_decode",
      torch::kXPU,
      &gdn_attention_tree_indexed_decode);
  xpu_ops.def(
      "gdn_replayssm_spec_decode(Tensor! out, Tensor q, Tensor k, Tensor v, "
      "Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, Tensor! "
      "checkpoint_state, Tensor! d_cache, Tensor! k_cache, Tensor! g_cache, "
      "Tensor query_start_loc, Tensor ssm_state_indices, Tensor write_pos, "
      "Tensor cache_base, Tensor is_flush, Tensor! pending, Tensor! "
      "pending_len, bool write_pending_metadata, int max_cache_len, int "
      "max_spec_len, float scale, bool use_qk_l2norm_in_kernel, int "
      "null_block_id) -> ()");
  xpu_ops.impl(
      "gdn_replayssm_spec_decode",
      torch::kXPU,
      &gdn_replayssm_spec_decode);
  xpu_ops.def(
      "gdn_replayssm_stage_conv(Tensor! q, Tensor! k, Tensor! v, Tensor! "
      "a_out, Tensor! b_out, Tensor mixed_qkv, Tensor a, Tensor b, Tensor! "
      "conv_state, Tensor conv_weights, Tensor? conv_bias, Tensor! "
      "conv_pending, Tensor spec_token_indices, Tensor query_start_loc, "
      "Tensor state_indices, int num_spec_decodes, int num_actual_tokens, "
      "int max_spec_len, str activation, int null_block_id) -> ()");
  xpu_ops.impl(
      "gdn_replayssm_stage_conv",
      torch::kXPU,
      &gdn_replayssm_stage_conv);
  xpu_ops.def(
      "gdn_replayssm_copy_slots(Tensor! d_cache, Tensor! k_cache, Tensor! "
      "g_cache, Tensor! write_pos, Tensor! cache_base, Tensor! is_flush, "
      "Tensor! pending, Tensor! pending_len, Tensor! conv_pending, Tensor "
      "src_indices, Tensor dst_indices, int null_block_id) -> ()");
  xpu_ops.impl(
      "gdn_replayssm_copy_slots",
      torch::kXPU,
      &gdn_replayssm_copy_slots);
  xpu_ops.def(
      "gdn_replayssm_reset_slots(Tensor! write_pos, Tensor! cache_base, "
      "Tensor! is_flush, Tensor! pending, Tensor! pending_len, Tensor "
      "state_indices, int init_flush, int null_block_id) -> ()");
  xpu_ops.impl(
      "gdn_replayssm_reset_slots",
      torch::kXPU,
      &gdn_replayssm_reset_slots);
  xpu_ops.def(
      "gdn_replayssm_commit_pending(Tensor! conv_state, Tensor! write_pos, "
      "Tensor! cache_base, Tensor! is_flush, Tensor! pending, Tensor "
      "pending_len, Tensor conv_pending, Tensor num_accepted_tokens, Tensor "
      "state_indices, int max_cache_len, int max_spec_len, int conv_base_len, "
      "int null_block_id) -> ()");
  xpu_ops.impl(
      "gdn_replayssm_commit_pending",
      torch::kXPU,
      &gdn_replayssm_commit_pending);
#endif

  // for empty tensor functions, we don't need dispatch key like torch::kXPU
  xpu_ops.def("is_bmg(int device_index) -> bool");
  xpu_ops.impl("is_bmg", &is_bmg);

  xpu_ops.def("is_pvc(int device_index) -> bool");
  xpu_ops.impl("is_pvc", &is_pvc);

  xpu_ops.def(
      "kv_cache_copy_slots(Tensor! kv_cache, Tensor source_slots, Tensor "
      "destination_slots) -> ()");
  xpu_ops.impl("kv_cache_copy_slots", torch::kXPU, &kv_cache_copy_slots);

  xpu_ops.def(
      "paged_tree_attention_xpu(Tensor! output, Tensor query, Tensor "
      "key_cache, Tensor value_cache, Tensor block_table, Tensor seq_lens, "
      "Tensor tree_bias, float scale) -> ()");
  xpu_ops.impl(
      "paged_tree_attention_xpu", torch::kXPU, &paged_tree_attention_xpu);

  // test only, will not use in vllm
  xpu_ops.def(
      "exponential_2d_(Tensor! tensor, Tensor! seeds, float lambda) -> ()");
  xpu_ops.impl("exponential_2d_", torch::kXPU, &exponential_2d_);

  xpu_ops.def(
      "topk_topp_sampler(Tensor! random_sampled, Tensor? logits_to_return,"
      "Tensor! logits, Tensor? k, Tensor? p, str logprobs_mode, Tensor! seeds, "
      "float lambda) -> ()");
  xpu_ops.impl("topk_topp_sampler", torch::kXPU, &topk_topp_sampler);

#ifdef VLLM_MQA_LOGITS_ENABLED
  xpu_ops.def(
      "fp8_mqa_logits(Tensor q, Tensor kv, Tensor kv_scales, Tensor weights, "
      "Tensor cu_seqlen_ks, Tensor cu_seqlen_ke) -> Tensor");
  xpu_ops.impl("fp8_mqa_logits", torch::kXPU, &fp8_mqa_logits);

  xpu_ops.def(
      "fp8_paged_mqa_logits(Tensor q_fp8, Tensor kv_cache_fp8, Tensor "
      "weights, Tensor context_lens, Tensor block_tables, Tensor? "
      "schedule_metadata, int max_model_len) -> Tensor");
  xpu_ops.impl("fp8_paged_mqa_logits", torch::kXPU, &fp8_paged_mqa_logits);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
