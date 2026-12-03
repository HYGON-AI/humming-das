"""HCU device heuristics for the HIP MMAC backend."""

import math

from humming import dtypes
from humming.tune.base import DeviceHeuristics


class HCUHeuristics(DeviceHeuristics):
    b16_allowed_dtypes = [dtypes.float16, dtypes.bfloat16]
    b8_allowed_dtypes = [dtypes.int8]
    masked_w4a8_shapes: frozenset[tuple[int, int]] = frozenset()

    @classmethod
    def supports_masked_w4a8_split_k(cls, experts: int, n: int, k: int) -> bool:
        return 1 <= experts <= 64 and (n, k) in cls.masked_w4a8_shapes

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
            # Twice E2M1, or E0M3 directly, is an exact signed INT8 operand.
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
        return b in (dtypes.float8e4m3, dtypes.float8e5m2, dtypes.float4e2m1, dtypes.float4e0m3)

    @classmethod
    def get_config(cls, layer_config, shape_m, use_f16_accum=False, **options):
        native_fp8 = cls.use_fp8_mmac(
            layer_config.a_dtype, layer_config.b_dtype, layer_config.has_zero_point, use_f16_accum
        )
        tile_k = 32 if cls.use_integer_mmac(layer_config) or native_fp8 else 16
        return {
            "block_shape": (16, 64, tile_k),
            "warp_shape": (16, 16, tile_k),
            "mma_type": "mmac",
            "use_f16_accum": use_f16_accum,
            "use_stream_k": False,
        }

    @classmethod
    def get_configs(cls, layer_config, **options):
        return [(0, 1 << 30, cls.get_config(layer_config, 1, **options))]


class Gfx936Heuristics(HCUHeuristics):
    masked_w4a8_shapes = frozenset({(4096, 4096), (4096, 2048)})


class Gfx938Heuristics(HCUHeuristics):
    b8_allowed_dtypes = [dtypes.int8, dtypes.float8e4m3, dtypes.float8e5m2]


hcu_heuristics_map = {"gfx936": Gfx936Heuristics, "gfx938": Gfx938Heuristics}
