"""HCU device heuristics for the HIP MMAC backend."""

import math

from humming import dtypes
from humming.config import WeightScaleType
from humming.device import current_device
from humming.tune.base import DeviceHeuristics


class HCUHeuristics(DeviceHeuristics):
    b16_allowed_dtypes = [dtypes.float16, dtypes.bfloat16]
    b8_allowed_dtypes = [dtypes.int8]
    masked_w4a8_shapes: frozenset[tuple[int, int]] = frozenset()

    @classmethod
    def supports_masked_w4a8_split_k(cls, experts: int, n: int, k: int) -> bool:
        return 1 <= experts <= 64 and (n, k) in cls.masked_w4a8_shapes

    @classmethod
    def supports_w4a8_n32(cls, experts: int, n: int, k: int) -> bool:
        return experts >= 1 and n > 0 and n % 512 == 0 and k > 0 and k % 256 == 0

    @staticmethod
    def supports_mxfp8_panel(layer_config) -> bool:
        has_fp8_operands = (
            layer_config.a_dtype == dtypes.float8e4m3
            and layer_config.b_dtype == dtypes.float8e4m3
        )
        has_mx_scales = (
            layer_config.as_dtype == dtypes.float8e8m0
            and layer_config.bs_dtype == dtypes.float8e8m0
            and layer_config.input_scale_group_size == 32
            and layer_config.weight_scale_group_size == 32
            and layer_config.weight_scale_type == WeightScaleType.GROUP
            and (layer_config.weight_scale_group_size_n or 1) == 1
        )
        return has_fp8_operands and has_mx_scales and not layer_config.has_zero_point

    @staticmethod
    def use_integer_mmac(layer_config):
        a, b = layer_config.a_dtype, layer_config.b_dtype
        k = layer_config.shape_k - layer_config.pad_shape_k
        group_k = math.gcd(
            layer_config.weight_scale_group_size or k, layer_config.input_scale_group_size or k
        )
        if group_k > (2**31 - 1) // 16384:
            return False
        if a.is_integer_type and b in (dtypes.float4e2m1, dtypes.float4e0m3):
            return not layer_config.has_zero_point
        return (
            a.is_integer_type
            and b.is_integer_type
            and not layer_config.is_fp_zero_point
            and (not layer_config.has_zero_point or b.num_bits < 8)
        )

    @classmethod
    def use_fp8_mmac(cls, a, b, has_zero_point=False, use_f16_accum=False):
        if has_zero_point or use_f16_accum or a not in (dtypes.float8e4m3, dtypes.float8e5m2):
            return False
        if a not in cls.b8_allowed_dtypes:
            return False
        return b in (dtypes.float8e4m3, dtypes.float8e5m2, dtypes.float4e2m1, dtypes.float4e0m3, dtypes.uint4)

    @staticmethod
    def grouped_row_blocks(total_rows, experts):
        return max(1, min(1024, (total_rows + 16 * experts - 1) // (16 * experts)))

    @staticmethod
    def mixed_block_n(block_shape):
        width = block_shape[1]
        return width if width in (16, 32) else 64

    @staticmethod
    def integer_panel_config(mode, n, experts, activation_bits, group_k, rows_hint, fp16, half_accum, compact_scale, cus):
        """Return waves per block, persistent blocks and 16-column tiles per wave."""
        if mode != 1 or experts > 64 or n % 32 or half_accum or (activation_bits == 16 and group_k != 32):
            return 4, 4 * cus, 1
        if 0 < rows_hint <= 2:
            return 4, 4 * cus, 1
        if activation_bits in (4, 8):
            if 0 < rows_hint <= 8:
                return 2, 8 * cus, 2
            return 4, 2 * cus, 2
        if n % 64 == 0 and rows_hint >= 8 * experts:
            return 4, 4 * cus, 4
        if compact_scale and not fp16:
            if 0 < rows_hint <= 8:
                return 2, 16 * cus, 1
            if n % 64 == 0:
                return 4, 8 * cus, 4
        if fp16:
            return 4, 16 * cus, 2
        return 2, (8 if 0 < rows_hint <= 8 else 16) * cus, 2

    @classmethod
    def small_m_limit(cls, layer_config):
        return 0

    @classmethod
    def get_config(cls, layer_config, shape_m, use_f16_accum=False, **options):
        native_fp8 = cls.use_fp8_mmac(
            layer_config.a_dtype, layer_config.b_dtype, layer_config.has_zero_point, use_f16_accum
        )
        is_mxfp8 = not use_f16_accum and cls.supports_mxfp8_panel(layer_config)
        tile_k = 32 if cls.use_integer_mmac(layer_config) or native_fp8 or is_mxfp8 else 16
        block_n = 16 if 0 < shape_m <= cls.small_m_limit(layer_config) else 64
        return {
            "block_shape": (16, block_n, tile_k),
            "warp_shape": (16, 16, tile_k),
            "mma_type": "mmac",
            "use_f16_accum": use_f16_accum,
            "use_stream_k": False,
        }

    @classmethod
    def get_configs(cls, layer_config, **options):
        boundary = cls.small_m_limit(layer_config)
        configs = []
        if boundary:
            configs.append((0, boundary, cls.get_config(layer_config, boundary, **options)))
        configs.append((boundary, 1 << 30, cls.get_config(layer_config, boundary + 1, **options)))
        return configs


class Gfx936Heuristics(HCUHeuristics):
    masked_w4a8_shapes = frozenset({(4096, 4096), (4096, 2048)})

    @classmethod
    def small_m_limit(cls, layer_config):
        if layer_config.a_dtype != dtypes.int8 or layer_config.b_dtype.num_bits != 4:
            return 0
        if not layer_config.is_group_weight_scale or layer_config.has_zero_point:
            return 0
        n = layer_config.shape_n - layer_config.pad_shape_n
        experts = layer_config.num_experts or 1
        return 16 * experts if (n + 63) // 64 * experts < current_device.sm_count else 0


class Gfx938Heuristics(HCUHeuristics):
    b8_allowed_dtypes = [dtypes.int8, dtypes.float8e4m3, dtypes.float8e5m2]

    @classmethod
    def small_m_limit(cls, layer_config):
        if not cls.use_fp8_mmac(layer_config.a_dtype, layer_config.b_dtype, layer_config.has_zero_point):
            return 0
        n = layer_config.shape_n - layer_config.pad_shape_n
        experts = layer_config.num_experts or 1
        return 16 * experts if (n + 63) // 64 < current_device.sm_count else 0


hcu_heuristics_map = {"gfx936": Gfx936Heuristics, "gfx938": Gfx938Heuristics}
