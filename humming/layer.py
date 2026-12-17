# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

import dataclasses
import json
import os
import re
from typing import Any

import torch

from humming import dtypes
from humming.config import ComputeConfig, GemmType, LayerConfig
from humming.device import current_device
from humming.forward import humming_forward, may_process_input, may_quant_input
from humming.schema import BaseInputSchema, BaseWeightSchema, HummingInputSchema, HummingWeightSchema
from humming.schema.compressed_tensors import CompressedTensorsWeightSchema
from humming.schema.humming import supports_hip_w4a8
from humming.schema.quark import QuarkWeightSchema, parse_quark_tensor_config
from humming.transform import (
    check_and_pad_tensors,
    prepare_fp16_e8m0_scale,
    prepare_layer_config,
    process_fused_e8m0_scale,
    process_int_weight_scale,
    transform_humming_tensors,
)
from humming.tune import get_heuristics_config


@dataclasses.dataclass(kw_only=True, unsafe_hash=True)
class HummingLayerMeta(LayerConfig):
    sublayer_name: str = ""

    def __post_init__(self):
        super().__post_init__()
        self._config_str = self.to_str()

    @classmethod
    def from_layer_config(cls, config: LayerConfig, sublayer_name: str = "") -> "HummingLayerMeta":
        values = {f.name: getattr(config, f.name) for f in dataclasses.fields(LayerConfig) if f.init}
        return cls(**values, sublayer_name=sublayer_name)

    @property
    def name_prefix(self):
        return self.sublayer_name + "_" if self.sublayer_name else ""

    @property
    def weight_name(self):
        return self.name_prefix + "weight"

    @property
    def zero_point_name(self):
        return self.name_prefix + "zero_point"

    @property
    def weight_scale_name(self):
        return self.name_prefix + "weight_scale"

    @property
    def weight_scale_2_name(self):
        return self.name_prefix + "weight_scale_2"

    @property
    def input_scale_name(self):
        return self.name_prefix + "input_scale"

    @property
    def input_scale_2_name(self):
        return self.name_prefix + "input_scale_2"

    @property
    def bias_name(self):
        return self.name_prefix + "bias"


class HummingLayerMethod:
    completed_layer_configs: set[tuple[HummingLayerMeta, tuple[str, ...]]] = set()

    @classmethod
    def _get_meta(cls, layer: torch.nn.Module, sublayer_name: str = "") -> HummingLayerMeta:
        metas = getattr(layer, "humming_metas", None)
        assert isinstance(metas, dict), "call prepare_layer_meta() before this"
        return metas[sublayer_name]

    @classmethod
    def may_set_param(cls, layer: torch.nn.Module, name: str, tensor: torch.Tensor | None):
        if tensor is None:
            return
        setattr(layer, name, torch.nn.Parameter(tensor, requires_grad=False))

    @classmethod
    def prepare_layer_meta(
        cls,
        layer: torch.nn.Module,
        shape_n: int,
        shape_k: int,
        weight_schema: HummingWeightSchema,
        input_schema: HummingInputSchema | None = None,
        num_experts: int | None = None,
        pad_n_to_multiple: int = 1,
        pad_k_to_multiple: int = 1,
        has_bias: bool = False,
        torch_dtype: torch.dtype | None = None,
        sublayer_name: str = "",
        tensors: dict[str, torch.Tensor] | None = None,
        allow_inplace: bool = False,
    ) -> HummingLayerMeta:
        device = next((param.device for param in layer.parameters() if param.is_cuda), None)
        config = prepare_layer_config(
            shape_n=shape_n,
            shape_k=shape_k,
            weight_schema=weight_schema,
            input_schema=input_schema,
            num_experts=num_experts,
            pad_n_to_multiple=pad_n_to_multiple,
            pad_k_to_multiple=pad_k_to_multiple,
            has_bias=has_bias,
            torch_dtype=torch_dtype,
            device=device,
            tensors=tensors,
            allow_inplace=allow_inplace,
        )
        meta = HummingLayerMeta.from_layer_config(config, sublayer_name)

        if not isinstance(getattr(layer, "humming_metas", None), dict):
            layer.humming_metas = {}  # type: ignore[assignment]
        layer.humming_metas[sublayer_name] = meta
        return meta

    @classmethod
    def check_and_pad_tensors(cls, meta: HummingLayerMeta, tensors: dict[str, torch.Tensor]):
        return check_and_pad_tensors(meta, tensors)

    @classmethod
    def may_process_int_weight_scale(
        cls,
        meta: HummingLayerMeta,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return process_int_weight_scale(meta, weight_scale=weight_scale, weight_scale_2=weight_scale_2)

    @classmethod
    def may_process_fused_e8m0_scale(
        cls,
        meta: HummingLayerMeta,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor | None,
        allow_inplace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return process_fused_e8m0_scale(
            meta,
            weight=weight,
            weight_scale=weight_scale,
            weight_scale_2=weight_scale_2,
            allow_inplace=allow_inplace,
        )

    @classmethod
    def get_default_tuning_configs(
        cls,
        layer: torch.nn.Module,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        use_m_major_input_scale: bool = False,
        gemm_type: GemmType | str = GemmType.DENSE,
        sublayer_name: str = "",
    ) -> list[Any]:
        device = next((param.device for param in layer.parameters() if param.is_cuda), None)
        return get_heuristics_config(
            layer_config=cls._get_meta(layer, sublayer_name),
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            use_m_major_input_scale=use_m_major_input_scale,
            gemm_type=gemm_type,
            device=device,
        )

    @classmethod
    def transform_humming_layer(
        cls,
        layer: torch.nn.Module,
        sublayer_name: str = "",
        already_padded: bool = False,
        allow_inplace: bool = False,
    ):
        meta = cls._get_meta(layer, sublayer_name)
        prefix = meta.name_prefix
        tensors = {
            key.removeprefix(prefix): value
            for key, value in layer.state_dict().items()
            if key.startswith(prefix)
        }

        meta, tensors = prepare_fp16_e8m0_scale(meta, tensors)
        layer.humming_metas[sublayer_name] = meta
        outputs = transform_humming_tensors(
            meta,
            tensors,
            already_padded=already_padded,
            allow_inplace=allow_inplace,
        )

        for key, name in [
            ("weight", meta.weight_name),
            ("weight_scale", meta.weight_scale_name),
            ("zero_point", meta.zero_point_name),
            ("weight_scale_2", meta.weight_scale_2_name),
            ("bias", meta.bias_name),
        ]:
            cls.may_set_param(layer, name, outputs.get(key))

    @classmethod
    def may_quant_input(
        cls,
        layer: torch.nn.Module,
        inputs: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        quanted_input: torch.Tensor | None = None,
        sublayer_name: str = "",
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return may_quant_input(
            cls._get_meta(layer, sublayer_name),
            inputs=inputs,
            input_scale=input_scale,
            quanted_input=quanted_input,
            use_pdl=use_pdl,
        )

    @classmethod
    def may_process_input(
        cls,
        layer: torch.nn.Module,
        inputs: torch.Tensor,
        *,
        outputs: torch.Tensor | None = None,
        group_scales: torch.Tensor | None = None,
        token_scales: torch.Tensor | None = None,
        activation_type: str = "none",
        activation_impl: str | None = None,
        hadamard_block_size: int | None = None,
        layout: str = "normal",
        expert_tokens: torch.Tensor | None = None,
        scatter_idx: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        zero_invalid: bool = False,
        m_major_scale: bool = False,
        sublayer_name: str = "",
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        return may_process_input(
            cls._get_meta(layer, sublayer_name),
            inputs=inputs,
            outputs=outputs,
            group_scales=group_scales,
            token_scales=token_scales,
            activation_type=activation_type,
            activation_impl=activation_impl,
            hadamard_block_size=hadamard_block_size,
            layout=layout,
            expert_tokens=expert_tokens,
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
            zero_invalid=zero_invalid,
            m_major_scale=m_major_scale,
            use_pdl=use_pdl,
        )

    @classmethod
    def forward_layer(
        cls,
        layer: torch.nn.Module,
        inputs: torch.Tensor,
        outputs: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
        input_scale_2: torch.Tensor | None = None,
        sorted_ids: torch.Tensor | None = None,
        expert_ids: torch.Tensor | None = None,
        num_tokens_padded: torch.Tensor | None = None,
        expert_layout: torch.Tensor | None = None,
        top_k: int = 1,
        valid_shape_m: int = 0,
        compute_config: dict | str | None = None,
        tuning_config: dict | list | str | None = None,
        sublayer_name: str = "",
        hadamard_block_size: int | None = None,
        use_pdl: bool | None = None,
        workspace: torch.Tensor | None = None,
    ):
        meta = cls._get_meta(layer, sublayer_name)
        if input_scale is None:
            input_scale = getattr(layer, meta.input_scale_name, None)
        if input_scale_2 is None:
            input_scale_2 = getattr(layer, meta.input_scale_2_name, None)
        return humming_forward(
            meta,
            inputs=inputs,
            weight=getattr(layer, meta.weight_name),
            weight_scale=getattr(layer, meta.weight_scale_name, None),
            zero_point=getattr(layer, meta.zero_point_name, None),
            bias=getattr(layer, meta.bias_name, None),
            weight_scale_2=getattr(layer, meta.weight_scale_2_name, None),
            outputs=outputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            expert_layout=expert_layout,
            locks=getattr(layer, "locks", None),
            workspace=workspace,
            top_k=top_k,
            valid_shape_m=valid_shape_m,
            compute_config=compute_config,
            tuning_config=tuning_config,
            hadamard_block_size=hadamard_block_size,
            use_pdl=use_pdl,
        )


class HummingMethod(HummingLayerMethod):
    pass


@dataclasses.dataclass(repr=False, eq=False)
class HummingLayer(torch.nn.Module):
    shape_n: int
    shape_k: int
    weight_config: BaseWeightSchema | dict[str, Any]
    input_config: BaseInputSchema | dict[str, Any] | None = None
    pad_n_to_multiple: int = 1
    pad_k_to_multiple: int = 1
    num_experts: int | None = None
    has_bias: bool = False
    torch_dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        super().__init__()

        self.humming_config: LayerConfig | None = None
        self._humming_metas: dict[str, HummingLayerMeta] = {}

        if self.torch_dtype is None:
            self.torch_dtype = torch.get_default_dtype()
            if self.torch_dtype not in [torch.float16, torch.bfloat16]:
                supports_bf16 = torch.version.hip is not None or current_device.sm_major >= 8
                self.torch_dtype = torch.bfloat16 if supports_bf16 else torch.float16
        assert self.torch_dtype in [torch.float16, torch.bfloat16], self.torch_dtype

        self.input_config = self.input_config or {}

        if isinstance(self.input_config, dict):
            if "quant_method" not in self.input_config:
                self.input_config["quant_method"] = "humming"
            if "dtype" not in self.input_config:
                self.input_config["dtype"] = dtypes.DataType.from_torch_dtype(self.torch_dtype)
        if isinstance(self.weight_config, dict) and "quant_method" not in self.weight_config:
            self.weight_config["quant_method"] = "humming"

        self.input_schema: BaseInputSchema = (
            self.input_config
            if isinstance(self.input_config, BaseInputSchema)
            else BaseInputSchema.from_config(self.input_config)
        )

        self.weight_schema: BaseWeightSchema = (
            self.weight_config
            if isinstance(self.weight_config, BaseWeightSchema)
            else BaseWeightSchema.from_config(self.weight_config)
        )

        weight_param_dtype = self.torch_dtype
        if torch.version.hip is not None and isinstance(self.weight_schema, CompressedTensorsWeightSchema):
            if self.weight_schema.format == "pack-quantized" and self.weight_schema.strategy == "channel":
                weight_param_dtype = torch.float32
        tensors_attrs = self.weight_schema.get_tensors_attrs(
            shape_n=self.shape_n,
            shape_k=self.shape_k,
            param_dtype=weight_param_dtype,
            num_experts=self.num_experts,
            has_bias=self.has_bias,
        )
        input_tensors_attrs = self.input_schema.get_tensors_attrs(
            shape_k=self.shape_k,
            param_dtype=self.torch_dtype,
            num_experts=self.num_experts,
        )
        assert not (tensors_attrs.keys() & input_tensors_attrs.keys())
        tensors_attrs.update(input_tensors_attrs)

        for name, attrs in tensors_attrs.items():
            tensor = torch.empty(attrs["shape"], dtype=attrs["dtype"])
            param = torch.nn.Parameter(tensor, requires_grad=False)
            for key, value in attrs.items():
                if key not in ["shape", "dtype"]:
                    setattr(param, key, value)
            setattr(self, name, param)

        if torch.version.hip is not None:
            self.register_buffer("_hip_mmac_weight", None, persistent=False)
            self.register_buffer("_hip_mmac_scale", None, persistent=False)
            self._hip_weight_name: str | None = None
            self.register_load_state_dict_post_hook(self._refresh_hip_weight)
            return

        # Stream-K synchronization state must not be shared between layers:
        # separate layers may execute concurrently on different CUDA streams.
        locks = torch.zeros((2048,), dtype=torch.int32, device=torch.cuda.current_device())
        self.register_buffer("locks", locks)

    def _refresh_hip_weight(self, module, incompatible_keys):
        from humming.ops.hip_w4a8 import _pack_layer_w4a8, can_pack_layer_w4a8

        if self._hip_weight_name is not None:
            weight = getattr(self, self._hip_weight_name)
            if can_pack_layer_w4a8(weight, self.weight_scale):
                self._hip_mmac_weight = _pack_layer_w4a8(weight)
                self._hip_mmac_scale = self.weight_scale.detach().float()
            else:
                self._hip_mmac_weight = None
                self._hip_mmac_scale = None

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if getattr(self, "_hip_weight_name", None) is not None:
            self._refresh_hip_weight(self, None)
        return self

    @property
    def humming_metas(self) -> dict[str, HummingLayerMeta]:
        if not self._humming_metas and self.humming_config is not None:
            self._humming_metas = {"": HummingLayerMeta.from_layer_config(self.humming_config)}
        return self._humming_metas

    @humming_metas.setter
    def humming_metas(self, value: dict[str, HummingLayerMeta]) -> None:
        self._humming_metas = value

    @staticmethod
    def filter_tensors(tensors: dict[str, torch.Tensor], prefix: str = "") -> dict[str, torch.Tensor]:
        tensors_new = {}
        for key in tensors:
            if key.startswith(prefix):
                key_new = key.removeprefix(prefix).lstrip(".")
                tensors_new[key_new] = tensors[key]
        return tensors_new

    def load_from_unquantized(self, tensor: torch.Tensor):
        assert isinstance(self.weight_schema, HummingWeightSchema)
        assert tensor.dtype in [torch.float16, torch.bfloat16, torch.float32]
        expected_shape: tuple[int, ...] = (self.shape_n, self.shape_k)
        if self.num_experts is not None and self.num_experts != 0:
            expected_shape = (self.num_experts,) + expected_shape
        assert tensor.shape == expected_shape

        assert self.torch_dtype is not None
        tensors = HummingWeightSchema.quant_tensor(tensor, self.weight_schema, self.torch_dtype)
        self.load_from_tensors(tensors)

    def load_from_tensors(self, tensors: dict[str, torch.Tensor], prefix: str = ""):
        tensors = self.filter_tensors(tensors, prefix)
        if isinstance(self.weight_schema, QuarkWeightSchema):
            tensors = {
                name: self.weight_schema.process_loaded_weight(tensor, name)
                for name, tensor in tensors.items()
            }
        self.load_state_dict(tensors, strict=False)

    def load_from_safetensors(self, name: str, prefix: str = ""):
        assert os.path.exists(name)
        import safetensors.torch

        if os.path.isfile(name):
            tensors = safetensors.torch.load_file(name)
            return self.load_from_tensors(tensors, prefix)

        filename = os.path.join(name, "model.safetensors")
        index_filename = os.path.join(name, "model.safetensors.index.json")
        if os.path.exists(filename):
            return self.load_from_safetensors(filename, prefix)

        assert os.path.exists(index_filename)
        with open(index_filename, "r") as f:
            index_data = json.load(f)
        loaded_filenames = set()
        for key, filename in index_data["weight_map"].items():
            filename = os.path.join(name, filename)
            if filename in loaded_filenames:
                continue
            if key.startswith(prefix):
                self.load_from_safetensors(filename, prefix)
                loaded_filenames.add(filename)

    @classmethod
    def from_safetensors(
        cls,
        name: str,
        prefix: str = "",
        pad_n_to_multiple: int = 1,
        pad_k_to_multiple: int = 1,
        torch_dtype: torch.dtype | None = None,
    ):
        assert os.path.isdir(name)
        import safetensors.torch

        config_filename = os.path.join(name, "config.json")
        with open(config_filename, "r") as f:
            config = json.load(f)
            if torch_dtype is None and config.get("torch_dtype", "") == "float16":
                torch_dtype = torch.float16

            assert "quantization_config" in config, "not a quantization model"
            config = config["quantization_config"]

        keys = ["ignored_layers", "ignore", "modules_to_not_convert"]
        for key in keys:
            ignore_layers = config.get(key, []) or []
            assert not any(x in prefix for x in ignore_layers), f"layer {prefix} is unquantized"

        layer_config = config.copy()
        for regex in config.get("dynamic", {}):
            if regex.startswith("-:"):
                assert not re.match(regex.removeprefix("-:"), prefix), f"layer {prefix} is unquantized"
            elif re.match(regex.removeprefix("+:"), prefix):
                layer_config.update(config["dynamic"][regex])
                break

        input_layer_config = None
        uses_config_groups = config["quant_method"] == "compressed-tensors" or (
            config["quant_method"] == "modelopt" and "config_groups" in config
        )
        if uses_config_groups:
            target_input_config = None
            # A mixed-precision checkpoint may select individual modules by name or regex.
            groups = config["config_groups"].values()
            module_name = prefix.rstrip(".")
            group_config = next(
                (
                    group
                    for group in groups
                    if any(
                        target == module_name
                        or (target.startswith("re:") and re.match(target[3:], module_name))
                        for target in group["targets"]
                    )
                ),
                None,
            )
            if group_config is None:
                group_config = next((group for group in groups if "Linear" in group["targets"]), None)
            assert group_config is not None, f"layer {prefix} is unquantized"
            target_group_config = group_config["weights"].copy()
            if group_config.get("input_activations") is not None:
                target_input_config = group_config["input_activations"].copy()
            target_group_config["quant_method"] = config["quant_method"]
            quant_format = group_config.get("format", config.get("format"))
            if quant_format is not None:
                target_group_config["format"] = quant_format
            if "quant_algo" in config:
                target_group_config["quant_algo"] = config["quant_algo"]
            layer_config = target_group_config
            if target_input_config is None and config["quant_method"] == "modelopt":
                target_input_config = target_group_config.copy()
            if target_input_config is not None:
                target_input_config["quant_method"] = config["quant_method"]
                if quant_format is not None:
                    target_input_config["format"] = quant_format
                if "quant_algo" in config:
                    target_input_config["quant_algo"] = config["quant_algo"]
                input_layer_config = target_input_config
        elif config["quant_method"] == "quark":
            global_config = config["global_quant_config"]
            if global_config.get("output_tensors") is not None or global_config.get("bias") is not None:
                raise ValueError("Quark output/bias quantization is not supported")
            quark_weight_config = parse_quark_tensor_config(global_config.get("weight"))
            if quark_weight_config is None:
                raise ValueError("Quark weight is unquantized")
            layer_config = quark_weight_config
            layer_config["pack_method"] = (config.get("export") or {}).get("pack_method", "reorder")
            input_layer_config = parse_quark_tensor_config(global_config.get("input_tensors"))
        elif config["quant_method"] in BaseInputSchema.INPUT_SCHEMA_MAP:
            input_layer_config = layer_config

        schema = BaseWeightSchema.from_config(layer_config)
        input_schema = None
        if input_layer_config is not None:
            input_schema = BaseInputSchema.from_config(input_layer_config)

        filename = os.path.join(name, "model.safetensors")
        index_filename = os.path.join(name, "model.safetensors.index.json")
        if os.path.exists(filename):
            tensors = safetensors.torch.load_file(filename)
            tensors = cls.filter_tensors(tensors, prefix)
        else:
            assert os.path.exists(index_filename)
            with open(index_filename, "r") as f:
                index_data = json.load(f)
            loaded_filenames = set()
            tensors = {}
            for key, filename in index_data["weight_map"].items():
                filename = os.path.join(name, filename)
                if filename in loaded_filenames:
                    continue
                if key.startswith(prefix):
                    tensors2 = safetensors.torch.load_file(filename)
                    tensors.update(cls.filter_tensors(tensors2, prefix))
                    loaded_filenames.add(filename)

        shape_n, shape_k, num_experts, has_bias = schema.infer_shape(tensors)

        layer = cls(
            shape_n=shape_n,
            shape_k=shape_k,
            weight_config=schema,
            input_config=input_schema,
            num_experts=num_experts or 0,
            pad_n_to_multiple=pad_n_to_multiple,
            pad_k_to_multiple=pad_k_to_multiple,
            has_bias=has_bias,
            torch_dtype=torch_dtype,
        )

        if config["quant_method"] == "quark":
            missing = set(dict(layer.named_parameters())) - tensors.keys()
            if missing:
                raise ValueError(f"Quark checkpoint is missing required tensors: {sorted(missing)}")
        layer.load_from_tensors(tensors)
        return layer

    def transform(self, allow_inplace: bool = False):
        assert self.torch_dtype is not None
        if torch.version.hip:
            weight_name = None
            if isinstance(self.weight_schema, HummingWeightSchema):
                weight_name = "weight"
            elif isinstance(self.weight_schema, CompressedTensorsWeightSchema):
                if self.weight_schema.format == "pack-quantized" and self.weight_schema.type == "int":
                    weight_name = self.weight_schema.weight_key
            can_keep_checkpoint = weight_name is not None and not self.has_bias
            can_keep_checkpoint &= self.pad_n_to_multiple == self.pad_k_to_multiple == 1
            if self.num_experts:
                can_keep_checkpoint &= self.shape_k < 131072 and (
                    (self.shape_n % 64 == 0 and self.shape_k % 32 == 0)
                    or (self.shape_n % 32 == 0 and self.shape_k % 64 == 0)
                )
            if can_keep_checkpoint and supports_hip_w4a8(
                self.input_schema.to_humming_schema(self.torch_dtype),
                self.weight_schema.to_humming_schema(self.torch_dtype),
            ):
                if self.shape_k % 8 or self.shape_k <= 0 or self.shape_n <= 0:
                    raise ValueError("Humming INT4 requires positive N and K, with K divisible by eight")
                device = next((param.device for param in self.parameters() if param.is_cuda), None)
                self.humming_config = prepare_layer_config(
                    shape_n=self.shape_n,
                    shape_k=self.shape_k,
                    weight_schema=self.weight_schema.to_humming_schema(self.torch_dtype),
                    input_schema=self.input_schema.to_humming_schema(self.torch_dtype),
                    num_experts=self.num_experts,
                    pad_n_to_multiple=self.pad_n_to_multiple,
                    pad_k_to_multiple=self.pad_k_to_multiple,
                    has_bias=self.has_bias,
                    torch_dtype=self.torch_dtype,
                    device=device,
                )
                self._hip_weight_name = weight_name
                self._refresh_hip_weight(self, None)
                return

        device = next((param.device for param in self.parameters() if param.is_cuda), None)
        input_schema = self.input_schema.to_humming_schema(self.torch_dtype)
        input_dtype = input_schema.a_dtype
        convert_symmetric_integer = input_dtype is None or input_dtype.is_floating_point_type
        convert_weight = not isinstance(self.weight_schema, HummingWeightSchema)
        convert_input = not isinstance(self.input_schema, HummingInputSchema)
        if convert_weight or convert_input:
            state_dict = self.state_dict()
            if convert_weight:
                self.weight_schema, weight_tensors = self.weight_schema.convert_humming(
                    tensors=state_dict,
                    shape_n_stacks=[self.shape_n],
                    shape_k_stacks=[self.shape_k],
                    param_dtype=self.torch_dtype,
                    num_experts=self.num_experts,
                    device=device,
                    convert_symmetric_integer=convert_symmetric_integer,
                    allow_inplace=allow_inplace,
                )
            else:
                weight_attrs = self.weight_schema.get_tensors_attrs(
                    shape_n=self.shape_n,
                    shape_k=self.shape_k,
                    param_dtype=self.torch_dtype,
                    num_experts=self.num_experts,
                    has_bias=self.has_bias,
                )
                weight_tensors = {name: state_dict[name] for name in weight_attrs}

            if convert_input:
                self.input_schema, input_tensors = self.input_schema.convert_humming(
                    tensors=state_dict,
                    shape_n_stacks=[self.shape_n],
                    shape_k_stacks=[self.shape_k],
                    param_dtype=self.torch_dtype,
                    num_experts=self.num_experts,
                    device=device,
                    allow_inplace=allow_inplace,
                )
            else:
                input_attrs = self.input_schema.get_tensors_attrs(
                    shape_k=self.shape_k,
                    param_dtype=self.torch_dtype,
                    num_experts=self.num_experts,
                )
                input_tensors = {name: state_dict[name] for name in input_attrs}

            assert not (weight_tensors.keys() & input_tensors.keys())
            tensors = weight_tensors | input_tensors

            for name, _ in list(self.named_parameters()):
                delattr(self, name)

            for name, tensor in tensors.items():
                param = torch.nn.Parameter(tensor, requires_grad=False)
                setattr(self, name, param)

        assert isinstance(self.input_schema, HummingInputSchema)
        assert isinstance(self.weight_schema, HummingWeightSchema)
        if convert_symmetric_integer and not torch.version.hip:
            self.weight_schema, weight_tensors = self.weight_schema.convert_symmetric_integer_weight(
                self.state_dict(), allow_inplace=allow_inplace
            )
            for name in ("weight", "zero_point"):
                if name in weight_tensors:
                    setattr(self, name, torch.nn.Parameter(weight_tensors[name], requires_grad=False))
        tensors = {
            name: tensor
            for name in ["weight", "weight_scale", "zero_point", "bias", "weight_scale_2"]
            if (tensor := getattr(self, name, None)) is not None
        }
        self.humming_config = prepare_layer_config(
            shape_n=self.shape_n,
            shape_k=self.shape_k,
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            num_experts=self.num_experts,
            pad_n_to_multiple=self.pad_n_to_multiple,
            pad_k_to_multiple=self.pad_k_to_multiple,
            torch_dtype=self.torch_dtype,
            has_bias=self.has_bias,
            device=device,
            tensors=tensors,
            allow_inplace=allow_inplace,
        )
        self._humming_metas = {}

        self.humming_config, tensors = prepare_fp16_e8m0_scale(self.humming_config, tensors)
        tensors = transform_humming_tensors(self.humming_config, tensors, allow_inplace=allow_inplace)
        for name, tensor in tensors.items():
            setattr(self, name, torch.nn.Parameter(tensor, requires_grad=False))

    def forward(
        self,
        inputs: torch.Tensor,
        outputs: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
        input_scale_2: torch.Tensor | None = None,
        sorted_ids: torch.Tensor | None = None,
        expert_ids: torch.Tensor | None = None,
        num_tokens_padded: torch.Tensor | None = None,
        expert_layout: torch.Tensor | None = None,
        top_k: int = 1,
        valid_shape_m: int = 0,
        compute_config: dict | str | None = None,
        tuning_config: dict | list | str | None = None,
        hadamard_block_size: int | None = None,
        use_pdl: bool | None = None,
        workspace: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if torch.version.hip is not None and self._hip_weight_name is not None:
            from humming.ops.hip_w4a8 import hip_w4a8_gemm

            if inputs.dtype in (torch.bfloat16, torch.float16, torch.float32):
                from humming import ops

                original_shape = inputs.shape
                inputs, _, input_scale = ops.process_input(
                    inputs.reshape(-1, inputs.size(-1)),
                    quant_mode="dynamic_token",
                    quant_dtype="int8",
                    hadamard_block_size=hadamard_block_size,
                )
                inputs = inputs.reshape(original_shape)
            elif input_scale is None:
                raise ValueError("prequantized INT8 inputs require FP32 token scales")
            elif (hadamard_block_size or 0) > 1:
                raise ValueError("Hadamard transform requires floating point inputs")
            compute = json.loads(compute_config) if isinstance(compute_config, str) else compute_config
            options = ComputeConfig(**(compute or {}))
            gemm_type = options.gemm_type.value if options.gemm_type else None
            if options.use_f16_accum:
                raise ValueError("INT8 MMAC requires INT32 accumulation")
            if input_scale_2 is not None or use_pdl:
                raise NotImplementedError("secondary input scales and PDL are unsupported for HIP W4A8")
            tuning = json.loads(tuning_config) if isinstance(tuning_config, str) else tuning_config
            block_size = None
            masked = gemm_type == "grouped_masked" or (gemm_type is None and expert_layout is not None)
            use_gate_lds = False
            schedule_id = 0
            persistent_ctas = 0
            if tuning:
                phys_rows = inputs.numel() // inputs.shape[-1]
                if isinstance(tuning, list):
                    m = phys_rows if not self.num_experts else (valid_shape_m or phys_rows)
                    choices = (cfg for lo, hi, cfg in tuning if lo < max(1, m) and (hi <= 0 or m <= hi))
                    tuning = next(choices, {}) if (masked or gemm_type != "indexed") else next(choices)
                if isinstance(tuning, dict):
                    if masked:
                        use_gate_lds = tuning.get("use_gate_lds", False)
                    if gemm_type == "indexed":
                        block_size = tuning.get("block_shape", [None])[0]
                    schedule_id = int(tuning.get("hcu_w4a8_schedule", 0) or 0)
                    if not self.num_experts and phys_rows > 64 and 40 <= schedule_id <= 56:
                        schedule_id = 0
                    persistent_ctas = int(tuning.get("hcu_persistent_ctas", 0) or 0)
            return hip_w4a8_gemm(
                inputs,
                self._hip_mmac_weight
                if self._hip_mmac_weight is not None
                else getattr(self, self._hip_weight_name),
                input_scale,
                self._hip_mmac_scale if self._hip_mmac_weight is not None else self.weight_scale,
                expert_layout=expert_layout,
                gemm_type=gemm_type,
                sorted_ids=sorted_ids,
                expert_ids=expert_ids,
                num_tokens_padded=num_tokens_padded,
                top_k=(top_k or 1) if gemm_type == "indexed" else (1 if (expert_layout is not None or top_k == 0) else top_k),
                block_size=block_size,
                outputs=outputs,
                output_dtype=self.torch_dtype,
                weight_format="mmac" if self._hip_mmac_weight is not None else "humming",
                use_gate_lds=use_gate_lds,
                valid_shape_m=valid_shape_m,
                schedule_id=schedule_id,
                persistent_ctas=persistent_ctas,
                workspace=workspace,
            )

        assert self.humming_config is not None, "call transform() before forward()"
        if input_scale is None:
            input_scale = getattr(self, "input_scale", None)
        if input_scale_2 is None:
            input_scale_2 = getattr(self, "input_scale_2", None)
        return humming_forward(
            self.humming_config,
            inputs=inputs,
            weight=self.weight,
            weight_scale=getattr(self, "weight_scale", None),
            zero_point=getattr(self, "zero_point", None),
            bias=getattr(self, "bias", None),
            weight_scale_2=getattr(self, "weight_scale_2", None),
            outputs=outputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            expert_layout=expert_layout,
            locks=getattr(self, "locks", None),
            workspace=workspace,
            top_k=top_k,
            valid_shape_m=valid_shape_m,
            compute_config=compute_config,
            tuning_config=tuning_config,
            hadamard_block_size=hadamard_block_size,
            use_pdl=use_pdl,
        )
