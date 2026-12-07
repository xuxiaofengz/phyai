"""LightNav-0 model boundaries over the shared Qwen3-VL implementation."""

from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import phyai.parallel as P
from phyai.layers.attention.enums import AttnLayout, AttnMode
from phyai.layers.attention.nocache.base import AttnCtx
from phyai.layers.linear.layers import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from phyai.layers.rotary_embedding import InterleavedMRotaryEmbedding
from phyai.layers.transformer_block import TransformerBlock
from phyai.models.lightnav.configuration_lightnav import LightNavConfig
from phyai.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    apply_rotary_pos_emb_vision,
    get_vision_cu_seqlens,
    get_vision_position_ids,
)


@dataclass(frozen=True)
class LightNavVisionOutput:
    """Visual features consumed by the LightNav language model."""

    video_embeds: torch.Tensor
    deepstack_visual_embeds: list[torch.Tensor]


@dataclass
class _LightNavVisionAttentionState:
    ctx: AttnCtx | None = None


_vision_attention_state: ContextVar[_LightNavVisionAttentionState | None] = ContextVar(
    "lightnav_vision_attention_state", default=None
)


class LightNavVisionAttention(nn.Module):
    """Run LightNav visual attention over packed per-frame sequences."""

    def __init__(self, attention: nn.Module) -> None:
        super().__init__()
        self.dim = attention.dim
        self.num_heads = attention.num_heads
        self.head_dim = attention.head_dim
        self.qkv = attention.qkv
        self.proj = attention.proj
        self.attn = attention.attn
        _check_vision_projections(self.qkv, self.proj)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        qkv = _vision_linear(self.qkv, hidden_states)
        q, k, v = (
            qkv.reshape(seq_length, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        if (
            q.device.type != "cuda"
            or q.dtype not in (torch.float16, torch.bfloat16)
            or self.head_dim not in (64, 128, 256)
            or self.attn.backend in ("sdpa", "eager")
        ):
            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            frames = [
                self.attn(
                    q_frame.unsqueeze(0), k_frame.unsqueeze(0), v_frame.unsqueeze(0)
                ).squeeze(0)
                for q_frame, k_frame, v_frame in zip(
                    q.split(lengths), k.split(lengths), v.split(lengths)
                )
            ]
            out = torch.cat(frames, dim=0)
        else:
            state = _vision_attention_state.get()
            if state is None:
                out = self.attn(
                    q, k, v, cu_seqlens_q=cu_seqlens, cu_seqlens_kv=cu_seqlens
                )
            else:
                if state.ctx is None:
                    state.ctx = self.attn._build_default_ctx(
                        q, k, v, AttnLayout.RAGGED_3D, cu_seqlens, cu_seqlens
                    )
                out = self.attn(q, k, v, ctx=state.ctx)
        out = out.reshape(seq_length, -1)
        return _vision_linear(self.proj, out)


def _check_vision_projections(*projections: ReplicatedLinear) -> None:
    if any(
        projection.spec.physical_signature.format != "bf16"
        or projection.skip_bias_add
        or projection.out_dtype != projection.params_dtype
        for projection in projections
    ):
        raise ValueError("LightNav Vision requires unquantized BF16 projections.")


def _vision_linear(projection: ReplicatedLinear, x: torch.Tensor) -> torch.Tensor:
    return F.linear(x, projection.weight, projection.bias)


def get_lightnav_bilinear_indices_and_weights(
    grid_thw: torch.Tensor, num_grid_per_side: int, spatial_merge_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build LightNav position interpolation data on the input device."""
    side = num_grid_per_side
    merge = spatial_merge_size
    device = grid_thw.device
    idx_parts: list[list[torch.Tensor]] = [[] for _ in range(4)]
    weight_parts: list[list[torch.Tensor]] = [[] for _ in range(4)]
    for t, h, w in grid_thw.tolist():
        t, h, w = int(t), int(h), int(w)
        h_grid = torch.linspace(0, side - 1, h, dtype=torch.float32, device=device)
        w_grid = torch.linspace(0, side - 1, w, dtype=torch.float32, device=device)
        h_floor = h_grid.to(torch.long)
        w_floor = w_grid.to(torch.long)
        h_ceil = torch.clamp(h_floor + 1, max=side - 1)
        w_ceil = torch.clamp(w_floor + 1, max=side - 1)
        dh = h_grid - h_floor
        dw = w_grid - w_floor
        dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
        w11 = dh_grid * dw_grid
        w10 = dh_grid - w11
        w01 = dw_grid - w11
        w00 = 1 - dh_grid - w01

        h_floor_offset = h_floor * side
        h_ceil_offset = h_ceil * side
        corner_indices = [
            (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
            (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
        ]
        corner_weights = [
            w00.flatten(),
            w01.flatten(),
            w10.flatten(),
            w11.flatten(),
        ]
        h_idx = torch.arange(h, device=device).view(h // merge, merge)
        w_idx = torch.arange(w, device=device).view(w // merge, merge)
        reorder = (
            (h_idx[:, :, None, None] * w + w_idx[None, None, :, :])
            .transpose(1, 2)
            .flatten()
            .repeat(t)
        )
        for index in range(4):
            idx_parts[index].append(corner_indices[index][reorder])
            weight_parts[index].append(corner_weights[index][reorder])

    return (
        torch.stack([torch.cat(parts) for parts in idx_parts]),
        torch.stack([torch.cat(parts) for parts in weight_parts]),
    )


class LightNavVisionPatchEmbed(nn.Module):
    """LightNav patchifier using the official unfold-plus-linear path."""

    def __init__(self, patch_embed: nn.Module) -> None:
        super().__init__()
        self.patch_size = patch_embed.patch_size
        self.temporal_patch_size = patch_embed.temporal_patch_size
        self.in_channels = patch_embed.in_channels
        self.embed_dim = patch_embed.embed_dim
        self.proj = patch_embed.proj

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        ).to(dtype=target_dtype)
        kernel_t, kernel_h, kernel_w = self.proj.kernel_size
        stride_t, stride_h, stride_w = self.proj.stride
        patches = hidden_states.unfold(2, kernel_t, stride_t)
        patches = patches.unfold(3, kernel_h, stride_h)
        patches = patches.unfold(4, kernel_w, stride_w)
        patches = patches.permute(0, 2, 3, 4, 1, 5, 6, 7).reshape(
            -1, self.in_channels * kernel_t * kernel_h * kernel_w
        )
        return F.linear(
            patches,
            self.proj.weight.reshape(self.embed_dim, -1),
            self.proj.bias,
        )


class LightNavVisionBackbone(nn.Module):
    """LightNav-only visual tower with aligned numerical execution paths."""

    def __init__(self, visual: nn.Module) -> None:
        super().__init__()
        self.config = visual.config
        self.prefix = visual.prefix
        self.spatial_merge_size = visual.spatial_merge_size
        self.spatial_merge_unit = visual.spatial_merge_unit
        self.num_grid_per_side = visual.num_grid_per_side
        self.deepstack_visual_indexes = visual.deepstack_visual_indexes
        self.patch_embed = LightNavVisionPatchEmbed(visual.patch_embed)
        self.pos_embed_weight = visual.pos_embed_weight
        self.rotary_pos_emb = visual.rotary_pos_emb
        self.blocks = visual.blocks
        self.merger = visual.merger
        self.deepstack_merger_list = visual.deepstack_merger_list

    @property
    def dtype(self) -> torch.dtype:
        return self.pos_embed_weight.dtype

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        bilinear_indices, bilinear_weights = get_lightnav_bilinear_indices_and_weights(
            grid_thw, self.num_grid_per_side, self.spatial_merge_size
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size)
        cu_seqlens = get_vision_cu_seqlens(grid_thw)

        hidden_states = self.patch_embed(hidden_states)
        corners = self.pos_embed_weight[bilinear_indices] * bilinear_weights[
            :, :, None
        ].to(self.pos_embed_weight.dtype)
        pos_embeds = corners.sum(dim=0)
        hidden_states = hidden_states + pos_embeds

        rotary_pos_emb = self.rotary_pos_emb(position_ids)
        seq_len = hidden_states.shape[0]
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        deepstack_feature_lists: list[torch.Tensor] = []
        for layer_num, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )
            if layer_num in self.deepstack_visual_indexes:
                index = self.deepstack_visual_indexes.index(layer_num)
                deepstack_feature_lists.append(
                    self.deepstack_merger_list[index](hidden_states)
                )

        merged_hidden_states = self.merger(hidden_states)
        return merged_hidden_states, deepstack_feature_lists


class LightNavVisionMLP(nn.Module):
    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        self.linear_fc1 = mlp.linear_fc1
        self.linear_fc2 = mlp.linear_fc2
        _check_vision_projections(self.linear_fc1, self.linear_fc2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(_vision_linear(self.linear_fc1, x), approximate="tanh")
        return _vision_linear(self.linear_fc2, x)


class LightNavVisionMerger(nn.Module):
    def __init__(self, merger: nn.Module) -> None:
        super().__init__()
        self.merged_dim = merger.merged_dim
        self.use_postshuffle_norm = merger.use_postshuffle_norm
        self.norm = merger.norm
        self.linear_fc1 = merger.linear_fc1
        self.linear_fc2 = merger.linear_fc2
        _check_vision_projections(self.linear_fc1, self.linear_fc2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.merged_dim) if self.use_postshuffle_norm else x)
        x = x.view(-1, self.merged_dim)
        x = F.gelu(_vision_linear(self.linear_fc1, x))
        return _vision_linear(self.linear_fc2, x)


class LightNavVisionModel(nn.Module):
    """LightNav visual forward boundary over the shared Qwen3-VL vision tower."""

    def __init__(self, visual: nn.Module, *, spatial_merge_size: int) -> None:
        super().__init__()
        self.visual = visual
        self.spatial_merge_size = int(spatial_merge_size)

    def forward(
        self,
        pixel_values_videos: torch.Tensor,
        *,
        original_video_grid_thw: torch.Tensor,
        post_vit_pool_factors: torch.Tensor,
    ) -> LightNavVisionOutput:
        output = self.forward_unpooled(pixel_values_videos, original_video_grid_thw)
        merged, deepstack = _pool_video_embeddings(
            output.video_embeds,
            output.deepstack_visual_embeds,
            original_video_grid_thw,
            post_vit_pool_factors,
            self.spatial_merge_size,
        )
        return LightNavVisionOutput(
            video_embeds=merged,
            deepstack_visual_embeds=deepstack,
        )

    def forward_unpooled(
        self, pixel_values_videos: torch.Tensor, grid_thw: torch.Tensor
    ) -> LightNavVisionOutput:
        token = _vision_attention_state.set(_LightNavVisionAttentionState())
        try:
            merged, deepstack = self.visual(pixel_values_videos, grid_thw)
        finally:
            _vision_attention_state.reset(token)
        return LightNavVisionOutput(merged, deepstack)

    def pool_output(
        self,
        output: LightNavVisionOutput,
        grid_thw: torch.Tensor,
        factors: torch.Tensor,
    ) -> LightNavVisionOutput:
        merged, deepstack = _pool_video_embeddings(
            output.video_embeds,
            output.deepstack_visual_embeds,
            grid_thw,
            factors,
            self.spatial_merge_size,
        )
        return LightNavVisionOutput(merged, deepstack)


class LightNavLanguageBlock(TransformerBlock):
    """LightNav text block with fused attention residual and RMSNorm."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        if (
            self.norm_type != "rmsnorm"
            or self.sandwich_norm
            or self.attn_kind != "paged"
            or self._rope_input_kind != "cos_sin"
            or not self.mlp.gated
            or self.mlp.cast_before_multiply
            or any(
                projection.spec.physical_signature.format != "bf16"
                for projection in (
                    self.qkv_proj,
                    self.o_proj,
                    self.mlp.gate_up_proj,
                    self.mlp.down_proj,
                )
            )
        ):
            raise ValueError(
                "LightNavLanguageBlock requires pre-norm RMSNorm, paged attention, "
                "precomputed RoPE, and gated BF16 projections."
            )

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_ctx,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_kv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dim() not in (2, 3):
            raise ValueError(
                f"x must be 2-D (ragged) or 3-D (padded), got shape {tuple(x.shape)}."
            )
        if x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"x last dim {x.shape[-1]} != hidden_size={self.hidden_size}."
            )

        prefill = attn_ctx.mode == AttnMode.PREFILL
        residual = x
        h = self.input_norm(x)
        fused, _ = (
            self._prefill_column(self.qkv_proj, h) if prefill else self.qkv_proj(h)
        )
        q_dim = self.q_heads_local * self.head_dim
        kv_dim = self.kv_heads_local * self.head_dim
        q, k, v = fused.split([q_dim, kv_dim, kv_dim], dim=-1)
        leading = fused.shape[:-1]
        q = self.q_norm(q.reshape(*leading, self.q_heads_local, self.head_dim))
        k = self.k_norm(k.reshape(*leading, self.kv_heads_local, self.head_dim))
        v = v.reshape(*leading, self.kv_heads_local, self.head_dim)
        q, k = self._apply_rope(q, k, None, cos, sin)
        attn_out = self._attn_forward(q, k, v, attn_ctx, cu_seqlens_q, cu_seqlens_kv)
        attn_flat = attn_out.reshape(
            *attn_out.shape[:-2], self.q_heads_local * self.head_dim
        )
        out, _ = (
            self._prefill_row(self.o_proj, attn_flat)
            if prefill
            else self.o_proj(attn_flat)
        )
        # The fused norm updates residual (x) in place after attention has read it.
        m, residual = self.pre_ff_norm(out, residual)
        m = self._prefill_mlp(m) if prefill else self.mlp(m)
        m = self.post_ff_norm(m)
        return residual + m

    @staticmethod
    def _prefill_column(
        projection: ColumnParallelLinear, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if projection.sequence_parallel:
            x = P.all_gather(
                x, group=projection.group, dim=0, mesh=projection.mesh_name
            )
        bias = projection.bias if not projection.skip_bias_add else None
        output = F.linear(x, projection.weight, bias)
        if projection.gather_output and projection.tp_size > 1:
            output = P.all_gather(
                output, group=projection.group, dim=-1, mesh=projection.mesh_name
            )
        return output, (projection.bias if projection.skip_bias_add else None)

    @staticmethod
    def _prefill_row(
        projection: RowParallelLinear, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not projection.input_is_parallel and projection.tp_size > 1:
            shard = x.shape[-1] // projection.tp_size
            x = x.narrow(-1, projection.tp_rank * shard, shard).contiguous()
        bias = (
            projection.bias
            if (
                projection.bias is not None
                and projection.tp_rank == 0
                and not projection.skip_bias_add
            )
            else None
        )
        output = F.linear(x, projection.weight, bias)
        if projection.reduce_results and projection.tp_size > 1:
            output = (
                P.reduce_scatter(
                    output, group=projection.group, dim=0, mesh=projection.mesh_name
                )
                if projection.sequence_parallel
                else P.all_reduce(
                    output, group=projection.group, mesh=projection.mesh_name
                )
            )
        return output, (projection.bias if projection.skip_bias_add else None)

    def _prefill_mlp(self, x: torch.Tensor) -> torch.Tensor:
        fused, _ = self._prefill_column(self.mlp.gate_up_proj, x)
        activated = self.mlp._act_and_mul(fused)
        return self._prefill_row(self.mlp.down_proj, activated)[0]


class LightNavPagedTextModel(nn.Module):
    """Qwen3-VL text stack with model-local paged attention support."""

    def __init__(
        self,
        config,
        *,
        embed_tokens: nn.Module,
        norm: nn.Module,
        rotary_emb: InterleavedMRotaryEmbedding,
        params_dtype: torch.dtype,
        device: torch.device | str,
        attn_backend: str | None = None,
        norm_backend: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = embed_tokens
        self.rotary_emb = rotary_emb
        self.layers = nn.ModuleList(
            [
                LightNavLanguageBlock(
                    hidden_size=config.hidden_size,
                    num_heads=config.num_attention_heads,
                    num_kv_heads=config.num_key_value_heads,
                    head_dim=config.head_dim,
                    intermediate_size=config.intermediate_size,
                    attn_kind="paged",
                    layer_idx=index,
                    attn_causal=True,
                    attn_bias=config.attention_bias,
                    attn_qk_norm=True,
                    rope=self.rotary_emb,
                    precompute_rope=True,
                    mlp_gated=True,
                    mlp_activation=config.hidden_act,
                    mlp_bias=False,
                    norm_type="rmsnorm",
                    norm_eps=config.rms_norm_eps,
                    attn_backend=attn_backend,
                    norm_backend=norm_backend,
                    params_dtype=params_dtype,
                    prefix=f"model.language_model.layers.{index}",
                    device=device,
                )
                for index in range(config.num_hidden_layers)
            ]
        )
        self.norm = norm

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_ctx,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
        return_pre_norm_hidden_state: bool = False,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds.ndim == 3:
            batch_size, seq_len, hidden_size = inputs_embeds.shape
            inputs_embeds = inputs_embeds.reshape(batch_size * seq_len, hidden_size)
        hidden_states = inputs_embeds
        cos = cos.reshape(-1, cos.shape[-1]).to(inputs_embeds.dtype)
        sin = sin.reshape(-1, sin.shape[-1]).to(inputs_embeds.dtype)
        visual_pos_masks = (
            visual_pos_masks.reshape(-1) if visual_pos_masks is not None else None
        )
        for layer_index, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states,
                cos=cos,
                sin=sin,
                attn_ctx=attn_ctx,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
            )
            if (
                deepstack_visual_embeds is not None
                and visual_pos_masks is not None
                and layer_index < len(deepstack_visual_embeds)
            ):
                mask = visual_pos_masks.reshape(-1)
                hidden_states[mask] = hidden_states[mask] + deepstack_visual_embeds[
                    layer_index
                ].to(hidden_states)
        if return_pre_norm_hidden_state:
            return hidden_states
        return self.norm(hidden_states)


class LightNavLanguageModel(nn.Module):
    """Stateless LightNav language boundary used by the request runner."""

    def __init__(
        self,
        multimodal_model: Qwen3VLModel,
        language_model: LightNavPagedTextModel,
        lm_head: nn.Module,
        *,
        video_token_id: int,
    ) -> None:
        super().__init__()
        self.multimodal_model = multimodal_model
        self.language_model = language_model
        self.lm_head = lm_head
        self.video_token_id = int(video_token_id)

    def embed_inputs(
        self,
        input_ids: torch.Tensor,
        vision_output: LightNavVisionOutput | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor] | None]:
        """Embed text and scatter request-local visual features."""
        inputs_embeds = self.language_model.embed_tokens(input_ids)
        if vision_output is None:
            return inputs_embeds, None, None
        video_mask = (input_ids == self.video_token_id).unsqueeze(-1)
        video_embeds = vision_output.video_embeds.to(
            inputs_embeds.device,
            inputs_embeds.dtype,
        )
        if int(video_mask.sum()) != video_embeds.shape[0]:
            raise ValueError(
                "LightNav video token count does not match visual embeddings: "
                f"mask={int(video_mask.sum())}, embeds={video_embeds.shape[0]}."
            )
        inputs_embeds = inputs_embeds.masked_scatter(
            video_mask.expand_as(inputs_embeds),
            video_embeds,
        )
        visual_pos_masks, deepstack_visual_embeds = Qwen3VLModel._merge_deepstack(
            None,
            video_mask,
            None,
            [
                value.to(inputs_embeds.device, inputs_embeds.dtype)
                for value in vision_output.deepstack_visual_embeds
            ],
        )
        return inputs_embeds, visual_pos_masks, deepstack_visual_embeds

    def build_position_ids(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build or reuse the M-RoPE coordinates for one request."""
        if position_ids is not None:
            return position_ids
        if video_grid_thw is not None:
            position_ids, _ = self.multimodal_model.get_rope_index(
                input_ids,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
            )
            return position_ids
        positions = torch.arange(
            input_ids.shape[1],
            device=input_ids.device,
            dtype=input_ids.dtype,
        )
        return positions.view(1, 1, -1).expand(3, input_ids.shape[0], -1)

    def _forward_impl(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attn_ctx,
        vision_output: LightNavVisionOutput | None = None,
        return_pre_norm_hidden_state: bool = False,
    ) -> torch.Tensor:
        inputs_embeds, visual_pos_masks, deepstack_visual_embeds = self.embed_inputs(
            input_ids,
            vision_output,
        )
        cos, sin = self.language_model.rotary_emb.get_cos_sin(position_ids)
        hidden_states = self.language_model(
            inputs_embeds,
            cos=cos,
            sin=sin,
            attn_ctx=attn_ctx,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            return_pre_norm_hidden_state=return_pre_norm_hidden_state,
        )
        if return_pre_norm_hidden_state:
            return hidden_states
        return self.lm_head(hidden_states)

    def prefill(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attn_ctx,
        vision_output: LightNavVisionOutput | None = None,
    ) -> torch.Tensor:
        """Run the prefix and return logits for its final token."""
        hidden_states = self._forward_impl(
            input_ids,
            position_ids=position_ids,
            attn_ctx=attn_ctx,
            vision_output=vision_output,
            return_pre_norm_hidden_state=True,
        )
        return self.lm_head(self.language_model.norm(hidden_states[-1:]))

    def decode(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attn_ctx,
    ) -> torch.Tensor:
        """Run one request-local autoregressive decode token."""
        return self._forward_impl(
            input_ids,
            position_ids=position_ids,
            attn_ctx=attn_ctx,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        vision_output: LightNavVisionOutput | None = None,
        position_ids: torch.Tensor | None = None,
        attn_ctx=None,
        return_pre_norm_hidden_state: bool = False,
    ) -> torch.Tensor:
        position_ids = self.build_position_ids(
            input_ids,
            attention_mask=attention_mask,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
        )
        return self._forward_impl(
            input_ids,
            position_ids=position_ids,
            attn_ctx=attn_ctx,
            vision_output=vision_output,
            return_pre_norm_hidden_state=return_pre_norm_hidden_state,
        )


class LightNavModel(Qwen3VLForConditionalGeneration):
    """Qwen3-VL model with explicit paged LightNav text boundaries."""

    def __init__(
        self,
        config: LightNavConfig,
        *,
        params_dtype: torch.dtype | None = None,
        vision_params_dtype: torch.dtype | None = None,
        attn_backend: str | None = None,
        norm_backend: str | None = None,
        device: torch.device | str | None = None,
        vision_attn_backend: str | None = None,
    ) -> None:
        self.lightnav_config = config
        super().__init__(
            config.qwen3vl,
            params_dtype=params_dtype,
            vision_params_dtype=vision_params_dtype,
            attn_backend=attn_backend,
            norm_backend=norm_backend,
            device=device,
            vision_attn_backend=vision_attn_backend,
            prefix="",
        )
        self.model.visual = LightNavVisionBackbone(self.model.visual)
        for block in self.model.visual.blocks:
            block.attn = LightNavVisionAttention(block.attn)
            block.mlp = LightNavVisionMLP(block.mlp)
        self.model.visual.merger = LightNavVisionMerger(self.model.visual.merger)
        for index, merger in enumerate(self.model.visual.deepstack_merger_list):
            self.model.visual.deepstack_merger_list[index] = LightNavVisionMerger(
                merger
            )
        old_text = self.model.language_model
        params_dtype = old_text.embed_tokens.weight.dtype
        del old_text.layers
        self.model.language_model = LightNavPagedTextModel(
            config.qwen3vl.text,
            embed_tokens=old_text.embed_tokens,
            norm=old_text.norm,
            rotary_emb=old_text.rotary_emb,
            params_dtype=params_dtype,
            device=old_text.embed_tokens.weight.device,
            attn_backend=attn_backend,
            norm_backend=norm_backend,
        )

    @property
    def vision_model(self) -> LightNavVisionModel:
        return LightNavVisionModel(
            self.model.visual,
            spatial_merge_size=self.model.spatial_merge_size,
        )

    @property
    def language_model(self) -> LightNavLanguageModel:
        return LightNavLanguageModel(
            self.model,
            self.model.language_model,
            self.lm_head,
            video_token_id=self.config.video_token_id,
        )


def _pool_video_embeddings(
    merged: torch.Tensor,
    deepstack: list[torch.Tensor],
    grid_thw: torch.Tensor,
    factors: torch.Tensor,
    merge_size: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    split_sizes = [
        int(row.prod().item()) // (merge_size * merge_size) for row in grid_thw
    ]
    if sum(split_sizes) != merged.shape[0]:
        raise ValueError(
            "Qwen3-VL visual output and original video grid disagree: "
            f"grid tokens={sum(split_sizes)}, visual rows={merged.shape[0]}."
        )
    merged_blocks = torch.split(merged, split_sizes, dim=0)
    deepstack_blocks = [torch.split(value, split_sizes, dim=0) for value in deepstack]
    pooled_merged: list[torch.Tensor] = []
    pooled_deepstack: list[list[torch.Tensor]] = [[] for _ in deepstack]
    for index, (block, row) in enumerate(zip(merged_blocks, grid_thw)):
        t, h, w = (int(value.item()) for value in row)
        factor = int(factors[index].item())
        pooled_merged.append(_pool_embedding_block(block, t, h, w, factor, merge_size))
        for depth, blocks in enumerate(deepstack_blocks):
            pooled_deepstack[depth].append(
                _pool_embedding_block(blocks[index], t, h, w, factor, merge_size)
            )
    return torch.cat(pooled_merged, dim=0), [
        torch.cat(blocks, dim=0) for blocks in pooled_deepstack
    ]


def _pool_embedding_block(
    block: torch.Tensor,
    temporal: int,
    height: int,
    width: int,
    factor: int,
    merge_size: int,
) -> torch.Tensor:
    if factor <= 1:
        return block
    merged_height = height // merge_size
    merged_width = width // merge_size
    target_height = math.ceil(merged_height / factor)
    target_width = math.ceil(merged_width / factor)
    values = block.view(temporal, merged_height, merged_width, block.shape[-1])
    values = values.permute(0, 3, 1, 2)
    values = F.adaptive_avg_pool2d(values, (target_height, target_width))
    return values.permute(0, 2, 3, 1).reshape(
        temporal * target_height * target_width,
        block.shape[-1],
    )


__all__ = [
    "LightNavLanguageModel",
    "LightNavModel",
    "LightNavPagedTextModel",
    "LightNavVisionModel",
    "LightNavVisionOutput",
]
