"""HCU device heuristics for the HIP MMAC backend."""

from humming import dtypes
from humming.tune.base import DeviceHeuristics


class HCUHeuristics(DeviceHeuristics):
    masked_w4a8_shapes: frozenset[tuple[int, int]] = frozenset()

    @classmethod
    def supports_masked_w4a8_split_k(cls, experts: int, n: int, k: int) -> bool:
        return 1 <= experts <= 64 and (n, k) in cls.masked_w4a8_shapes

    @classmethod
    def get_config(cls, layer_config, shape_m, use_f16_accum=False, **options):
        integer_mmac = layer_config.a_dtype.is_integer_type and layer_config.b_dtype.is_integer_type
        integer_mmac &= not layer_config.is_fp_zero_point
        integer_mmac &= not layer_config.has_zero_point or layer_config.b_dtype.num_bits < 8
        integer_mmac |= layer_config.use_fused_e8m0_scale and layer_config.a_dtype == dtypes.int8
        native_fp8 = (
            layer_config.hip_arch == "gfx938"
            and layer_config.a_dtype == dtypes.float8e4m3
            and layer_config.b_dtype in (dtypes.float8e4m3, dtypes.float4e2m1)
            and not layer_config.has_zero_point
            and not use_f16_accum
        )
        tile_k = 32 if integer_mmac or native_fp8 else 16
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


hcu_heuristics_map = {"gfx936": Gfx936Heuristics, "gfx938": HCUHeuristics}
