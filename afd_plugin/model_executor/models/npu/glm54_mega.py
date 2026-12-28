# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GLM-5.4 W8A8/MXFP8 and W4A8/MXFP4 Mega admission and F shell."""

from __future__ import annotations

from collections.abc import Iterable
from copy import copy
from typing import TYPE_CHECKING

import torch
from torch import nn

from afd_plugin.compat.patches.npu.glm54_config import (
    validate_glm54_afd_common_config,
    validate_glm54_afd_ffn_effective_config,
)
from afd_plugin.config import MEGA_CONNECTOR, parse_afd_config
from afd_plugin.connectors.npu.async_mega.mega_layers import MegaModelSpec
from afd_plugin.connectors.npu.async_mega.mega_weights import (
    convert_expert_weights,
    convert_expert_weights_w8a8,
)
from afd_plugin.model_executor.models.npu.glm54 import (
    Glm54FfnShell,
    _load_glm54_native,
)
from afd_plugin.model_executor.models.npu.glm54_weights import (
    Glm54ExecutionPlan,
    Glm54FfnModule,
    build_glm54_execution_plan,
    filter_glm54_role_weights,
    flatten_glm54_runtime_quant_config,
    map_glm54_checkpoint_weight,
    validate_glm54_routed_expert_exclusions,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from afd_plugin.connectors.npu.async_mega.mega_layers import LayerWeights


_GLM54_MEGA_GEOMETRY = (6144, 2048, 256, 8)
_MAX_SWIGLU_LIMIT = 3.4028234663852886e38
_GLM54_MEGA_MODEL_TYPES = frozenset(("glm_loop", "glm_loop_text"))
_MEGA_W8A8_OWNED_WEIGHTS = "_afd_mega_w8a8_owned_weights"
_MEGA_W4A8_OWNED_WEIGHTS = "_afd_mega_w4a8_owned_weights"


def _glm54_text_config(config: VllmConfig):
    model_config = config.model_config
    return getattr(model_config, "hf_text_config", model_config.hf_config)


def _glm54_routed_scale_mode(native, text_config):
    use_mha = text_config.model_type == "deepseek" or all(
        (
            getattr(text_config, "qk_nope_head_dim", 0) == 0,
            getattr(text_config, "qk_rope_head_dim", 0) == 0,
        )
    )
    if native.deepseek_v2.rocm_aiter_ops.is_fused_moe_enabled():
        return native.deepseek_v2.RoutedScaleMode.ROUTER
    if use_mha:
        return native.deepseek_v2.RoutedScaleMode.OUTPUT
    return native.deepseek_v2.RoutedScaleMode.OUTPUT_FP16_GUARD


def is_glm54_mega_config(config: VllmConfig) -> bool:
    model_config = config.model_config
    hf = model_config.hf_config
    text = _glm54_text_config(config)
    architectures = getattr(hf, "architectures", ())
    return (
        getattr(hf, "model_type", None) in _GLM54_MEGA_MODEL_TYPES
        or getattr(text, "model_type", None) in _GLM54_MEGA_MODEL_TYPES
        or any(
            str(architecture).startswith(("AFDGlm54", "AFDGlmLoop", "GlmLoop"))
            for architecture in architectures
        )
    )


def glm54_mega_model_spec(config: VllmConfig) -> MegaModelSpec:
    """Admit the W8A8/MXFP8 GLM-5.4 Mega checkpoint geometry."""
    text = _glm54_text_config(config)
    if getattr(text, "model_type", None) not in _GLM54_MEGA_MODEL_TYPES:
        raise ValueError("Mega GLM-5.4 requires a glm_loop/glm_loop_text model")
    if getattr(text, "hidden_act", None) != "silu":
        raise ValueError("Mega GLM-5.4 requires standard SiLU/SwiGLU activation")
    geometry = (
        text.hidden_size,
        text.moe_intermediate_size,
        text.n_routed_experts,
        text.num_experts_per_tok,
    )
    if geometry != _GLM54_MEGA_GEOMETRY:
        raise ValueError(
            "Mega GLM-5.4 requires the validated W4A8/W8A8 checkpoint "
            f"geometry {_GLM54_MEGA_GEOMETRY}, got {geometry}"
        )
    if config.additional_config.get("enable_fused_mc2", 0) or (
        config.kernel_config.moe_backend
        in ("deep_gemm_mega_moe", "deep_gemm_mega_moe_opt")
    ):
        raise ValueError(
            "Mega GLM-5.4 requires enable_fused_mc2=0 and a non-DeepGEMM "
            "MegaMoE backend for packed layer weights"
        )
    swiglu_limit = getattr(text, "swiglu_limit", None)
    if swiglu_limit is None:
        swiglu_limit = _MAX_SWIGLU_LIMIT
    return MegaModelSpec(
        *geometry,
        activation_parameters=(float(swiglu_limit), 1.702, 1.0),
    )


def _drop_mega_f_router(moe: nn.Module) -> None:
    """Remove F-unused router state after native MoE construction."""
    gate = getattr(moe, "gate", None)
    if gate is not None:
        moe.gate = None
    experts = getattr(moe, "experts", None)
    if experts is not None:
        if getattr(experts, "gate", None) is not None:
            experts.gate = None
        if getattr(experts, "_gate", None) is not None:
            experts._gate = None
        if getattr(experts, "router", None) is not None:
            experts.router = None
        routed_experts = getattr(experts, "routed_experts", None)
        if routed_experts is not None:
            if getattr(routed_experts, "router", None) is not None:
                routed_experts.router = None
            if getattr(routed_experts, "e_score_correction_bias", None) is not None:
                routed_experts.e_score_correction_bias = None


def _take_owner_w8a8_weights(
    owner: nn.Module,
    *,
    hidden: int,
    intermediate: int,
) -> LayerWeights:
    """Take sole ownership of one W8A8 bank's output-major weight views.

    Native W8A8 post-load storage is transposed and may still be retained by
    the native buffers. Convert once, replace the owner parameters, and release
    those buffers; repeated extraction returns the same storage.
    """
    owned = getattr(owner, _MEGA_W8A8_OWNED_WEIGHTS, None)
    if owned is not None:
        return owned
    weight1 = owner.w13_weight.detach().transpose(1, 2).contiguous()
    weight2 = owner.w2_weight.detach().transpose(1, 2).contiguous()
    scale1 = (
        owner.w13_weight_scale.detach().view(torch.uint8).transpose(1, 2).contiguous()
    )
    scale2 = (
        owner.w2_weight_scale.detach().view(torch.uint8).transpose(1, 2).contiguous()
    )
    weights = convert_expert_weights_w8a8(
        weight1,
        weight2,
        scale1,
        scale2,
        hidden=hidden,
        intermediate=intermediate,
    )
    owner.w13_weight.data = weight1
    owner.w2_weight.data = weight2
    owner.w13_weight_scale.data = scale1
    owner.w2_weight_scale.data = scale2
    for attribute in ("_mxfp8_moe_buffers", "_mxfp8_moe_parameters"):
        buffers = getattr(owner, attribute, None)
        if isinstance(buffers, dict):
            buffers.clear()
    setattr(owner, _MEGA_W8A8_OWNED_WEIGHTS, weights)
    return weights


def _take_owner_w4a8_weights(
    owner: nn.Module,
    *,
    hidden: int,
    intermediate: int,
) -> LayerWeights:
    """Take sole ownership of one W4A8 packed-FP4 bank's output-major views.

    The target Mega endpoint consumes packed FP4 weights and group-32 E8M0
    scales. Convert once, replace the owner parameters, and return the same
    storage on repeated extraction.
    """
    owned = getattr(owner, _MEGA_W4A8_OWNED_WEIGHTS, None)
    if owned is not None:
        return owned
    weight1 = owner.w13_weight.detach().transpose(1, 2)
    weight2 = owner.w2_weight.detach().transpose(1, 2)
    scale1 = owner.w13_weight_scale.detach().view(torch.uint8).transpose(1, 2)
    scale2 = owner.w2_weight_scale.detach().view(torch.uint8).transpose(1, 2)
    weights = convert_expert_weights(
        weight1,
        weight2,
        scale1,
        scale2,
        hidden=hidden,
        intermediate=intermediate,
    )
    owner.w13_weight.data = weights[0][0].transpose(1, 2)
    owner.w2_weight.data = weights[1][0].transpose(1, 2)
    setattr(owner, _MEGA_W4A8_OWNED_WEIGHTS, weights)
    return weights


def extract_glm54_mega_expert_weights(
    layers: Iterable[object],
    plan: Glm54ExecutionPlan,
    *,
    rank: int,
    hidden: int,
    intermediate: int,
) -> dict[int, LayerWeights]:
    """Extract output-major W4A8/W8A8 routed-expert views keyed by physical bank."""
    from vllm_ascend.quantization.quant_type import QuantType

    layers = tuple(layers)
    result: dict[int, LayerWeights] = {}
    for descriptor in plan.ffn_modules:
        layer = layers[descriptor.canonical_module_slot]
        moe = layer.mlp
        experts = moe.experts
        owner = experts.routed_experts
        if owner.moe_config.moe_parallel_config.enable_eplb:
            raise ValueError("Mega GLM-5.4 routed experts require static weights")
        if experts.quant_type == QuantType.W8A8MXFP:
            take_weights = _take_owner_w8a8_weights
        elif experts.quant_type == QuantType.W4A8MXFP:
            take_weights = _take_owner_w4a8_weights
        else:
            raise ValueError(
                "Mega GLM-5.4 routed experts require W4A8/W8A8 MXFP weights"
            )
        local = moe.n_local_physical_experts
        if moe.ep_rank != rank or moe.physical_expert_start != rank * local:
            raise ValueError("FFN EP rank must own contiguous experts")
        if descriptor.physical_bank in result:
            raise ValueError("GLM-5.4 Mega physical bank has multiple owners")
        result[descriptor.physical_bank] = take_weights(
            owner,
            hidden=hidden,
            intermediate=intermediate,
        )
    if not result:
        raise ValueError("GLM-5.4 Mega FFN requires at least one routed expert bank")
    return result


class AFDGlm54MegaFFN(Glm54FfnShell):
    """F-only GLM-5.4 Mega shell for W4A8/W8A8 physical-bank extraction.

    This is the single-source F-side slice. The A-side Mega adapter and target
    device qualification are separate work; this class does not claim
    end-to-end service qualification.
    """

    fall_back_to_pt_during_load = False
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        afd_config = parse_afd_config(vllm_config, validate=False)
        if afd_config.role != "ffn":
            raise ValueError("AFDGlm54MegaFFN requires the FFN role")
        if afd_config.connector != MEGA_CONNECTOR:
            raise ValueError(
                "AFDGlm54MegaFFN requires CAMAsyncMegaAFDConnector; "
                "use AFDGlm54SyncFFN for synchronous CAMP2P"
            )
        if not afd_config.compute_gate_on_attention:
            raise ValueError(
                "AFDGlm54MegaFFN requires compute_gate_on_attention; "
                "the router and shared experts must stay on Attention"
            )
        validate_glm54_afd_common_config(vllm_config)
        validate_glm54_afd_ffn_effective_config(vllm_config)
        del prefix

        role_vllm_config = copy(vllm_config)
        role_vllm_config.quant_config = flatten_glm54_runtime_quant_config(
            vllm_config.quant_config
        )
        validate_glm54_routed_expert_exclusions(role_vllm_config.quant_config)
        if role_vllm_config.quant_config is not None:
            role_vllm_config.quant_config.packed_modules_mapping = (
                self.packed_modules_mapping
            )

        text_config = vllm_config.model_config.hf_text_config
        native = _load_glm54_native()
        layout = native.layout.Glm54Layout.from_config(text_config)
        plan = build_glm54_execution_plan(
            layout,
            first_k_dense_replace=int(text_config.first_k_dense_replace),
        )

        routed_scale_mode = _glm54_routed_scale_mode(native, text_config)

        def build_moe(descriptor: Glm54FfnModule) -> nn.Module:
            moe_config = copy(text_config)
            object.__setattr__(moe_config, "n_shared_experts", None)
            moe = native.deepseek_v2.DeepseekV2MoE(
                config=moe_config,
                parallel_config=role_vllm_config.parallel_config,
                quant_config=role_vllm_config.quant_config,
                prefix=descriptor.module_prefix,
                routed_scale_mode=routed_scale_mode,
            )
            _drop_mega_f_router(moe)
            return moe

        super().__init__(plan=plan, build_moe=build_moe)
        self.vllm_config = role_vllm_config
        self.config = text_config
        self.quant_config = role_vllm_config.quant_config
        self.afd_config = afd_config
        self.use_mha = text_config.model_type == "deepseek" or all(
            (
                getattr(text_config, "qk_nope_head_dim", 0) == 0,
                getattr(text_config, "qk_rope_head_dim", 0) == 0,
            )
        )
        self.fused_shared_expert_layers: frozenset[int] = frozenset()
        self.num_redundant_experts = int(
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )

    def get_mega_expert_weights(self, rank: int) -> dict[int, LayerWeights]:
        return extract_glm54_mega_expert_weights(
            (layer for layer in self.model.layers),
            self.plan,
            rank=rank,
            hidden=int(self.config.hidden_size),
            intermediate=int(self.config.moe_intermediate_size),
        )

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        native = _load_glm54_native()
        layout = native.layout.Glm54Layout.from_config(self.config)
        quant_config = self.quant_config

        def physical_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                name, tensor = map_glm54_checkpoint_weight(
                    name,
                    tensor,
                    quant_config,
                )
                name = native.layout.remap_glm54_weight_name(name, layout)
                if name is not None:
                    yield name, tensor

        filtered = filter_glm54_role_weights(
            physical_weights(),
            role="ffn",
            routes_on_attention=True,
        )
        return native.deepseek_v2.DeepseekV2Model.load_weights(self, filtered)


__all__ = [
    "AFDGlm54MegaFFN",
    "extract_glm54_mega_expert_weights",
    "glm54_mega_model_spec",
    "is_glm54_mega_config",
]
