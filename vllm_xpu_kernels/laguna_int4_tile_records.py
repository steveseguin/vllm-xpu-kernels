# SPDX-License-Identifier: Apache-2.0
"""Pure-tensor packing for Laguna's INT4/BF16 tile-record layout."""

from __future__ import annotations

import torch


LAGUNA_INT4_TILE_N = 64
LAGUNA_INT4_GROUP_SIZE = 32
LAGUNA_INT4_WEIGHT_BYTES_PER_RECORD = 1024
LAGUNA_INT4_SCALE_BYTES_PER_RECORD = 128
LAGUNA_INT4_RECORD_BYTES = 1152


def _uint4b8_to_signed_bytes(
    packed: torch.Tensor,
) -> torch.Tensor:
    """Match ``implement_zp`` while bounding temporaries to the input chunk."""
    return torch.bitwise_xor(packed, 0x88)


def pack_laguna_int4_tile_records(
    weight: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace contiguous ``[E,N,K/2]`` weights and ``[E,N,K/32]`` scales.

    The returned tensors alias one allocation. The signed-INT4 byte view is
    shaped ``[E,N,18*K/32]`` for the C++ tile-major contract; the BF16 view is
    shaped ``[E,N,9*K/32]`` and exists only to preserve the existing scale
    parameter/call signature. Each physical record is:

    ``[64*32/2 signed INT4 bytes][64 BF16 scales]``.

    Packing is expert-chunked so nibble-conversion temporaries never scale with
    the whole layer. The destination itself is exactly the combined size of
    the source weights and scales.
    """
    if weight.dtype != torch.uint8:
        raise ValueError("Laguna tile-record input weights must be uint8")
    if scales.dtype != torch.bfloat16:
        raise ValueError("Laguna tile-record input scales must be bfloat16")
    if weight.ndim != 3 or scales.ndim != 3:
        raise ValueError("Laguna tile-record weights and scales must be rank 3")
    if not weight.is_contiguous() or not scales.is_contiguous():
        raise ValueError("Laguna tile-record inputs must be contiguous")
    if weight.device != scales.device:
        raise ValueError("Laguna tile-record inputs must share one device")

    experts, output_size, packed_k = weight.shape
    logical_k = packed_k * 2
    if output_size % LAGUNA_INT4_TILE_N != 0:
        raise ValueError("Laguna tile-record N must be divisible by 64")
    if logical_k % LAGUNA_INT4_GROUP_SIZE != 0:
        raise ValueError("Laguna tile-record K must be divisible by 32")
    group_count = logical_k // LAGUNA_INT4_GROUP_SIZE
    expected_scales = (experts, output_size, group_count)
    if tuple(scales.shape) != expected_scales:
        raise ValueError(
            "Laguna tile-record scale shape mismatch: "
            f"expected {expected_scales}, got {tuple(scales.shape)}"
        )

    n_tiles = output_size // LAGUNA_INT4_TILE_N
    records = torch.empty(
        (experts, n_tiles, group_count, LAGUNA_INT4_RECORD_BYTES),
        dtype=torch.uint8,
        device=weight.device,
    )
    record_weights = records[..., :LAGUNA_INT4_WEIGHT_BYTES_PER_RECORD].reshape(
        experts,
        n_tiles,
        group_count,
        LAGUNA_INT4_TILE_N,
        LAGUNA_INT4_GROUP_SIZE // 2,
    )
    record_scales = records[..., LAGUNA_INT4_WEIGHT_BYTES_PER_RECORD:].view(
        torch.bfloat16
    )

    source_weights = weight.reshape(
        experts,
        n_tiles,
        LAGUNA_INT4_TILE_N,
        group_count,
        LAGUNA_INT4_GROUP_SIZE // 2,
    )
    source_scales = scales.reshape(
        experts,
        n_tiles,
        LAGUNA_INT4_TILE_N,
        group_count,
    )
    for expert in range(experts):
        expert_weights = source_weights[expert].permute(0, 2, 1, 3)
        record_weights[expert].copy_(_uint4b8_to_signed_bytes(expert_weights))
        record_scales[expert].copy_(source_scales[expert].permute(0, 2, 1))

    packed_record_weights = records.view(torch.int8).reshape(
        experts,
        output_size,
        group_count * 18,
    )
    packed_record_scales = records.view(torch.bfloat16).reshape(
        experts,
        output_size,
        group_count * 9,
    )
    if packed_record_weights.data_ptr() != packed_record_scales.data_ptr():
        raise RuntimeError(
            "Laguna tile-record weight and scale views must alias"
        )
    return packed_record_weights, packed_record_scales


def replace_laguna_int4_with_tile_records(
    weight: torch.nn.Parameter,
    scales: torch.nn.Parameter,
) -> None:
    """Rebind existing parameters to one aliased tile-record allocation."""
    packed_weight, packed_scales = pack_laguna_int4_tile_records(
        weight.data, scales.data
    )
    weight.data = packed_weight
    scales.data = packed_scales
    weight.xpu_fused_moe = True
    weight.xpu_laguna_int4_tile_records = True
    scales.xpu_laguna_int4_tile_records = True
