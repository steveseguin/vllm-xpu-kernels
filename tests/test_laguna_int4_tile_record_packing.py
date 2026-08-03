# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path

import pytest
import torch


MODULE_PATH = (
    Path(__file__).parents[1]
    / "vllm_xpu_kernels"
    / "laguna_int4_tile_records.py"
)
SPEC = importlib.util.spec_from_file_location(
    "laguna_int4_tile_records_host_test", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
tile_records = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tile_records)


def _reference_signed_bytes(packed: torch.Tensor) -> torch.Tensor:
    return packed ^ 0x88


def test_signed_byte_conversion_exhausts_uint8_domain() -> None:
    packed = torch.arange(256, dtype=torch.uint8)
    original = packed.clone()

    actual = tile_records._uint4b8_to_signed_bytes(packed)

    torch.testing.assert_close(actual, packed ^ 0x88, rtol=0, atol=0)
    torch.testing.assert_close(packed, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("experts", "output_size", "logical_k"),
    [(1, 64, 32), (2, 128, 64), (1, 192, 96)],
)
def test_pack_tile_records_preserves_signed_weights_and_bf16_scales(
    experts: int,
    output_size: int,
    logical_k: int,
) -> None:
    generator = torch.Generator().manual_seed(20260803)
    weight = torch.randint(
        0,
        256,
        (experts, output_size, logical_k // 2),
        dtype=torch.uint8,
        generator=generator,
    )
    scales = torch.randn(
        (experts, output_size, logical_k // 32),
        dtype=torch.bfloat16,
        generator=generator,
    )

    packed_weight, packed_scales = tile_records.pack_laguna_int4_tile_records(
        weight, scales
    )

    group_count = logical_k // 32
    n_tiles = output_size // 64
    raw_records = packed_weight.view(torch.uint8).reshape(
        experts, n_tiles, group_count, 1152
    )
    actual_weights = raw_records[..., :1024].reshape(
        experts, n_tiles, group_count, 64, 16
    )
    actual_scales = raw_records[..., 1024:].view(torch.bfloat16)
    expected_weights = (
        _reference_signed_bytes(weight)
        .reshape(experts, n_tiles, 64, group_count, 16)
        .permute(0, 1, 3, 2, 4)
    )
    expected_scales = scales.reshape(experts, n_tiles, 64, group_count).permute(
        0, 1, 3, 2
    )

    torch.testing.assert_close(actual_weights, expected_weights, rtol=0, atol=0)
    torch.testing.assert_close(actual_scales, expected_scales, rtol=0, atol=0)
    assert packed_weight.dtype == torch.int8
    assert packed_weight.shape == (experts, output_size, group_count * 18)
    assert packed_scales.dtype == torch.bfloat16
    assert packed_scales.shape == (experts, output_size, group_count * 9)
    assert packed_weight.data_ptr() == packed_scales.data_ptr()
    assert packed_weight.untyped_storage().nbytes() == (
        weight.numel() * weight.element_size()
        + scales.numel() * scales.element_size()
    )


@pytest.mark.parametrize(
    ("weight", "scales", "message"),
    [
        (
            torch.empty((1, 64, 16), dtype=torch.int8),
            torch.empty((1, 64, 1), dtype=torch.bfloat16),
            "weights must be uint8",
        ),
        (
            torch.empty((1, 64, 16), dtype=torch.uint8),
            torch.empty((1, 64, 1), dtype=torch.float16),
            "scales must be bfloat16",
        ),
        (
            torch.empty((1, 32, 16), dtype=torch.uint8),
            torch.empty((1, 32, 1), dtype=torch.bfloat16),
            "N must be divisible by 64",
        ),
        (
            torch.empty((1, 64, 32), dtype=torch.uint8),
            torch.empty((1, 64, 1), dtype=torch.bfloat16),
            "scale shape mismatch",
        ),
    ],
)
def test_pack_tile_records_rejects_contract_drift(
    weight: torch.Tensor,
    scales: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        tile_records.pack_laguna_int4_tile_records(weight, scales)


def test_replace_preserves_parameter_identity_and_releases_source_views() -> (
    None
):
    generator = torch.Generator().manual_seed(20260803)
    weight = torch.nn.Parameter(
        torch.randint(
            0,
            256,
            (1, 64, 16),
            dtype=torch.uint8,
            generator=generator,
        ),
        requires_grad=False,
    )
    scales = torch.nn.Parameter(
        torch.randn(
            (1, 64, 1),
            dtype=torch.bfloat16,
            generator=generator,
        ),
        requires_grad=False,
    )
    weight_id = id(weight)
    scales_id = id(scales)
    old_weight_pointer = weight.data_ptr()
    old_scale_pointer = scales.data_ptr()

    tile_records.replace_laguna_int4_with_tile_records(weight, scales)

    assert id(weight) == weight_id
    assert id(scales) == scales_id
    assert weight.data_ptr() == scales.data_ptr()
    assert weight.data_ptr() not in (old_weight_pointer, old_scale_pointer)
    assert weight.dtype == torch.int8
    assert scales.dtype == torch.bfloat16
    assert weight.shape == (1, 64, 18)
    assert scales.shape == (1, 64, 9)
    assert weight.xpu_fused_moe is True
    assert weight.xpu_laguna_int4_tile_records is True
    assert scales.xpu_laguna_int4_tile_records is True
