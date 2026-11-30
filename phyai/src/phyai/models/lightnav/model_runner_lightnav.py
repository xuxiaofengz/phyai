"""Request-local runners for LightNav-0 with paged KV and CUDA Graph decode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from phyai.cache import KVCachePool, StaticCache
from phyai.layers.attention import (
    AttnLayout,
    AttnMode,
    PagedAttention,
    PagedAttnCtx,
    PagedAttnMetadata,
    PagedAttnPlanHandle,
)
from phyai.layers.attention.paged.backends.flashinfer import FlashInferPagedBackend
from phyai.layers.attention.shared import select_paged_backend
from phyai.layers.attention.utils import get_global_fi_workspace
from phyai.models.lightnav.modeling_lightnav import (
    LightNavLanguageModel,
    LightNavPagedTextModel,
    LightNavVisionModel,
    LightNavVisionOutput,
)
from phyai.models.lightnav.prefill_backend_lightnav import (
    LightNavFlashInferPrefillBackend,
)
from phyai.runtime.cuda_graph_manager import CudaGraph, CudaGraphError
from phyai.runtime.model_runner import ModelRunner


@dataclass(frozen=True)
class LightNavVisionForwardBatch:
    pixel_values_videos: torch.Tensor
    original_video_grid_thw: torch.Tensor
    post_vit_pool_factors: torch.Tensor


@dataclass(frozen=True)
class LightNavLanguageForwardBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    video_grid_thw: torch.Tensor | None
    vision_output: LightNavVisionOutput | None
    position_ids: torch.Tensor | None = None


@dataclass(frozen=True)
class LightNavDecodeResult:
    token_ids: torch.Tensor
    text: str


@dataclass(frozen=True)
class LightNavDecodePlan(PagedAttnPlanHandle):
    wrapper: Any


@dataclass(frozen=True)
class _LightNavGraphState:
    graph: CudaGraph
    backend: "LightNavFlashInferDecodeBackend"
    plan: LightNavDecodePlan
    write_indices: torch.Tensor


class LightNavVisionRunner(ModelRunner):
    """Run the LightNav vision module for one request eagerly."""

    def __init__(
        self,
        model: LightNavVisionModel,
        *,
        device=None,
        params_dtype=torch.bfloat16,
    ) -> None:
        self.model = model
        self.device = (
            torch.device(device) if device is not None else _model_device(model)
        )
        self.params_dtype = params_dtype

    def setup(self) -> None:
        self.model.eval()

    @torch.no_grad()
    def forward(self, batch: LightNavVisionForwardBatch) -> LightNavVisionOutput:
        return self.model(
            batch.pixel_values_videos.to(self.device, self.params_dtype),
            original_video_grid_thw=batch.original_video_grid_thw.to(self.device),
            post_vit_pool_factors=batch.post_vit_pool_factors.to(self.device),
        )

    @torch.no_grad()
    def forward_episode(self, processed) -> LightNavVisionOutput:
        plan = processed.episode_plan
        miss_output = None
        if plan.misses:
            miss_output = self.model.forward_unpooled(
                processed.pixel_values_videos.to(self.device, self.params_dtype),
                processed.miss_video_grid_thw.to(self.device),
            )
        unpooled = plan.assemble(miss_output, self.model.spatial_merge_size)
        return self.model.pool_output(
            unpooled,
            processed.original_video_grid_thw.to(self.device),
            processed.post_vit_pool_factors.to(self.device),
        )

    def reset(self) -> None:
        return None

    def close(self) -> None:
        return None


class LightNavFlashInferDecodeBackend:
    """Runner-scoped FlashInfer decode backend over request-local KV."""

    def __init__(
        self,
        *,
        device: torch.device,
        params_dtype: torch.dtype,
        layer_proto: PagedAttention,
        max_paged_kv_indices: int,
        use_cuda_graph: bool,
    ) -> None:
        from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper

        if max_paged_kv_indices <= 0:
            raise ValueError("max_paged_kv_indices must be positive.")
        self.device = device
        self.params_dtype = params_dtype
        self.layer_proto = layer_proto
        self.use_cuda_graph = bool(use_cuda_graph)
        self.max_paged_kv_indices = int(max_paged_kv_indices)
        if self.use_cuda_graph:
            self._indptr_buffer = torch.zeros(2, dtype=torch.int32, device=device)
            self._indices_buffer = torch.zeros(
                self.max_paged_kv_indices,
                dtype=torch.int32,
                device=device,
            )
            self._last_page_len_buffer = torch.ones(
                1,
                dtype=torch.int32,
                device=device,
            )
        else:
            self._indptr_buffer = None
            self._indices_buffer = None
            self._last_page_len_buffer = None
        self.wrapper = BatchDecodeWithPagedKVCacheWrapper(
            get_global_fi_workspace(device),
            "NHD",
            use_cuda_graph=self.use_cuda_graph,
            paged_kv_indptr_buffer=self._indptr_buffer,
            paged_kv_indices_buffer=self._indices_buffer,
            paged_kv_last_page_len_buffer=self._last_page_len_buffer,
            backend="auto",
        )
        self._planned = False
        self._graph_plan_info: tuple[int, ...] | None = None

    def supports_capture(self) -> bool:
        return self.use_cuda_graph

    def init_forward_metadata(self, meta: PagedAttnMetadata) -> LightNavDecodePlan:
        if self._planned and self.use_cuda_graph:
            raise CudaGraphError(
                "Use refresh_metadata to update a captured decode plan."
            )
        self._plan_metadata(meta)
        self._planned = True
        if self.use_cuda_graph:
            self._graph_plan_info = tuple(self.wrapper._plan_info)
        return LightNavDecodePlan(wrapper=self.wrapper)

    def _plan_metadata(self, meta: PagedAttnMetadata) -> None:
        if (
            meta.paged_kv_indptr is None
            or meta.paged_kv_indices is None
            or meta.paged_kv_last_page_len is None
        ):
            raise ValueError(
                "LightNav decode metadata requires paged_kv_indptr, "
                "paged_kv_indices, and paged_kv_last_page_len."
            )
        if meta.paged_kv_indices.numel() > self.max_paged_kv_indices:
            raise ValueError(
                "LightNav decode KV profile exceeds its fixed page-table capacity: "
                f"{meta.paged_kv_indices.numel()} > {self.max_paged_kv_indices}."
            )
        self.wrapper.plan(
            meta.paged_kv_indptr.to(torch.int32),
            meta.paged_kv_indices.to(torch.int32),
            meta.paged_kv_last_page_len.to(torch.int32),
            num_qo_heads=self.layer_proto.num_heads,
            num_kv_heads=self.layer_proto.num_kv_heads,
            head_dim=self.layer_proto.head_dim,
            page_size=1,
            q_data_type=self.params_dtype,
            kv_data_type=self.params_dtype,
            sm_scale=self.layer_proto.scale,
            q_len_per_req=1,
        )

    def refresh_metadata(self, meta: PagedAttnMetadata) -> None:
        """Re-plan the current KV length into the captured graph's fixed buffers."""
        if not self.use_cuda_graph or not self._planned:
            raise RuntimeError("refresh_metadata requires a planned graph backend.")
        self._plan_metadata(meta)
        if tuple(self.wrapper._plan_info) != self._graph_plan_info:
            raise CudaGraphError(
                "FlashInfer changed the captured decode plan layout for this KV length."
            )

    def forward(self, layer, q, k, v, ctx: PagedAttnCtx) -> torch.Tensor:
        if ctx.mode.is_idle():
            return q.new_zeros(q.shape)
        if not isinstance(ctx.plan, LightNavDecodePlan):
            raise TypeError(
                "LightNavFlashInferDecodeBackend expected LightNavDecodePlan, "
                f"got {type(ctx.plan).__name__}."
            )
        ctx.kv_pool.write_kv(layer.layer_id, ctx.write_indices, k, v)
        return ctx.plan.wrapper.run(q, ctx.kv_pool.kv_buffer(layer.layer_id))

    def close(self) -> None:
        self.wrapper = None


class LightNavLanguageRunner(ModelRunner):
    """Run LightNav prefill and fixed-profile one-token decode."""

    def __init__(
        self,
        model: LightNavLanguageModel,
        *,
        tokenizer: Any,
        max_new_tokens: int = 64,
        max_cache_tokens: int = 8192,
        device=None,
        use_cuda_graph: bool = False,
    ) -> None:
        if max_new_tokens <= 0 or max_cache_tokens <= 0:
            raise ValueError("max_new_tokens and max_cache_tokens must be positive.")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_new_tokens = int(max_new_tokens)
        self.max_cache_tokens = int(max_cache_tokens)
        self.device = (
            torch.device(device) if device is not None else _model_device(model)
        )
        self.cuda_graph_requested = bool(use_cuda_graph)
        self.use_cuda_graph = self.cuda_graph_requested and self.device.type == "cuda"
        if not isinstance(model.language_model, LightNavPagedTextModel):
            raise TypeError("LightNavLanguageRunner requires LightNavPagedTextModel.")
        if not model.language_model.layers:
            raise ValueError("LightNav text model has no layers.")

        self.text_model = model.language_model
        attention = self.text_model.layers[0].attn
        if not isinstance(attention, PagedAttention):
            raise TypeError("LightNav language runner requires PagedAttention.")
        self.attn_proto = attention
        dtype = next(model.parameters()).dtype
        self.prefix_capacity = self.max_cache_tokens
        self.decode_capacity = self.max_new_tokens
        self.kv_pool = KVCachePool(
            num_layers=len(self.text_model.layers),
            num_slots=1 + self.prefix_capacity + self.decode_capacity,
            num_kv_heads=attention.num_kv_heads,
            head_dim=attention.head_dim,
            dtype=dtype,
            device=self.device,
        )
        self.prefix_cache = StaticCache(
            self.kv_pool,
            base_offset=1,
            capacity=self.prefix_capacity,
        )
        self.decode_cache = StaticCache(
            self.kv_pool,
            base_offset=1 + self.prefix_capacity,
            capacity=self.decode_capacity,
        )
        selected_prefill = select_paged_backend(
            "attention_paged",
            attention,
            self,
            device=self.device,
            params_dtype=dtype,
            num_tokens=self.prefix_capacity,
            capture=False,
            runner_tag="lightnav.language.prefill",
        )
        if not isinstance(selected_prefill, FlashInferPagedBackend):
            raise TypeError("LightNav prefill requires FlashInferPagedBackend.")
        self.prefill_backend = LightNavFlashInferPrefillBackend(
            prefill_backend=selected_prefill._prefill_backend,
        )
        self.decode_backend = LightNavFlashInferDecodeBackend(
            device=self.device,
            params_dtype=dtype,
            layer_proto=attention,
            max_paged_kv_indices=self.prefix_capacity + self.decode_capacity,
            use_cuda_graph=False,
        )

        self._kv_indices = torch.zeros(
            self.prefix_capacity + self.decode_capacity,
            dtype=torch.int32,
            device=self.device,
        )
        self._prefill_cu_q = torch.tensor([0, 0], dtype=torch.int32, device=self.device)
        self._prefill_kv_indptr = torch.tensor(
            [0, 0], dtype=torch.int32, device=self.device
        )
        self._prefill_last_page_len = torch.ones(
            1, dtype=torch.int32, device=self.device
        )
        self._decode_cu_q = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        self._decode_kv_indptr = torch.tensor(
            [0, 0], dtype=torch.int32, device=self.device
        )
        self._decode_last_page_len = torch.ones(
            1, dtype=torch.int32, device=self.device
        )
        self._prefill_plan: PagedAttnPlanHandle | None = None
        self._request_active = False
        self._prefix_length = 0
        self._sequence_length = 0
        self._last_position_ids: torch.Tensor | None = None
        self._graph_state: _LightNavGraphState | None = None

    @torch.no_grad()
    def setup(self) -> None:
        self.prefill_backend.init_cuda_graph_state(
            max_batch_size=1,
            max_num_tokens=self.prefix_capacity,
            max_paged_kv_indices=self.prefix_capacity,
            device=self.device,
            params_dtype=next(self.model.parameters()).dtype,
            layer_proto=self.attn_proto,
        )
        self.model.eval()
        if self.use_cuda_graph:
            input_ids = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
            position_ids = torch.zeros((3, 1, 1), dtype=torch.int64, device=self.device)
            write_indices = torch.zeros(1, dtype=torch.int64, device=self.device)
            max_paged_kv_indices = self.prefix_capacity + self.decode_capacity
            metadata = PagedAttnMetadata(
                mode=AttnMode.DECODE,
                layout=AttnLayout.RAGGED_3D,
                batch_size=1,
                num_query_tokens=1,
                cu_seqlens_q=self._decode_cu_q,
                paged_kv_indptr=torch.tensor(
                    [0, max_paged_kv_indices], dtype=torch.int32, device=self.device
                ),
                paged_kv_indices=torch.zeros(
                    max_paged_kv_indices, dtype=torch.int32, device=self.device
                ),
                paged_kv_last_page_len=self._decode_last_page_len,
                write_indices=write_indices,
                position_ids=position_ids[:, 0],
            )
            self._graph_state = self._capture_graph_profile(
                write_indices=write_indices,
                metadata=metadata,
                position_ids=position_ids,
                input_ids=input_ids,
            )
            self.reset()

    def reset(self) -> None:
        self.prefix_cache.reset()
        self.decode_cache.reset()
        self._prefill_plan = None
        self._request_active = False
        self._prefix_length = 0
        self._sequence_length = 0
        self._last_position_ids = None
        self._kv_indices.zero_()
        self._prefill_cu_q.zero_()
        self._prefill_kv_indptr.zero_()
        self._decode_kv_indptr.zero_()

    @torch.no_grad()
    def forward(self, batch: LightNavLanguageForwardBatch) -> torch.Tensor:
        self.reset()
        input_ids = batch.input_ids.to(self.device, dtype=torch.int64)
        attention_mask = batch.attention_mask.to(self.device)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("LightNav KV runner currently supports batch size one.")
        sequence_length = int(input_ids.shape[1])
        if sequence_length > self.prefix_capacity:
            raise ValueError(
                "LightNav prefix exceeds the configured fixed cache profile: "
                f"{sequence_length} > {self.prefix_capacity}."
            )
        position_ids = self.model.build_position_ids(
            input_ids,
            attention_mask=attention_mask,
            video_grid_thw=(
                batch.video_grid_thw.to(self.device)
                if batch.video_grid_thw is not None
                else None
            ),
            position_ids=(
                batch.position_ids.to(self.device)
                if batch.position_ids is not None
                else None
            ),
        )
        write_indices = self.prefix_cache.allocate(sequence_length)
        self._kv_indices[:sequence_length].copy_(write_indices.to(torch.int32))
        self._prefill_cu_q[1] = sequence_length
        self._prefill_kv_indptr[1] = sequence_length
        self._prefill_last_page_len[0] = 1
        metadata = PagedAttnMetadata(
            mode=AttnMode.PREFILL,
            layout=AttnLayout.RAGGED_3D,
            batch_size=1,
            num_query_tokens=sequence_length,
            cu_seqlens_q=self._prefill_cu_q,
            paged_kv_indptr=self._prefill_kv_indptr,
            paged_kv_indices=self._kv_indices[:sequence_length],
            paged_kv_last_page_len=self._prefill_last_page_len,
            write_indices=write_indices,
            position_ids=position_ids[:, 0],
        )
        self._prefill_plan = self.prefill_backend.init_forward_metadata(metadata)
        context = PagedAttnCtx(
            backend=self.prefill_backend,
            plan=self._prefill_plan,
            mode=AttnMode.PREFILL,
            layout=AttnLayout.RAGGED_3D,
            kv_pool=self.kv_pool,
            write_indices=write_indices,
        )
        logits = self.model.prefill(
            input_ids,
            position_ids=position_ids,
            attn_ctx=context,
            vision_output=batch.vision_output,
        )
        self._request_active = True
        self._prefix_length = sequence_length
        self._sequence_length = sequence_length
        self._last_position_ids = position_ids[:, :, -1:].clone()
        return logits

    def _prepare_decode(
        self,
    ) -> tuple[torch.Tensor, int, torch.Tensor, PagedAttnMetadata]:
        if not self._request_active or self._last_position_ids is None:
            raise RuntimeError("LightNav decode requires an active prefix request.")
        step = self.decode_cache.used
        if step >= self.decode_capacity:
            raise RuntimeError("LightNav decode cache capacity exhausted.")
        write_indices = self.decode_cache.allocate(1)
        sequence_length = self._prefix_length + step + 1
        self._kv_indices[self._prefix_length + step] = write_indices[0].to(torch.int32)
        self._decode_kv_indptr[1] = sequence_length
        position_ids = self._last_position_ids + 1
        metadata = PagedAttnMetadata(
            mode=AttnMode.DECODE,
            layout=AttnLayout.RAGGED_3D,
            batch_size=1,
            num_query_tokens=1,
            cu_seqlens_q=self._decode_cu_q,
            paged_kv_indptr=self._decode_kv_indptr,
            paged_kv_indices=self._kv_indices[:sequence_length],
            paged_kv_last_page_len=self._decode_last_page_len,
            write_indices=write_indices,
            position_ids=position_ids[:, 0],
        )
        return write_indices, sequence_length, position_ids, metadata

    @torch.no_grad()
    def _eager_decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        write_indices, sequence_length, position_ids, metadata = self._prepare_decode()
        plan = self.decode_backend.init_forward_metadata(metadata)
        context = PagedAttnCtx(
            backend=self.decode_backend,
            plan=plan,
            mode=AttnMode.DECODE,
            layout=AttnLayout.RAGGED_3D,
            kv_pool=self.kv_pool,
            write_indices=write_indices,
        )
        logits = self.model.decode(
            input_ids.to(self.device, dtype=torch.int64),
            position_ids=position_ids,
            attn_ctx=context,
        )
        self._sequence_length = sequence_length
        self._last_position_ids = position_ids
        return logits

    def _capture_graph_profile(
        self,
        *,
        write_indices: torch.Tensor,
        metadata: PagedAttnMetadata,
        position_ids: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> _LightNavGraphState:
        backend = LightNavFlashInferDecodeBackend(
            device=self.device,
            params_dtype=next(self.model.parameters()).dtype,
            layer_proto=self.attn_proto,
            max_paged_kv_indices=self.prefix_capacity + self.decode_capacity,
            use_cuda_graph=True,
        )
        plan = backend.init_forward_metadata(metadata)
        graph_write_indices = torch.empty_like(write_indices)
        graph_write_indices.copy_(write_indices)
        context = PagedAttnCtx(
            backend=backend,
            plan=plan,
            mode=AttnMode.DECODE,
            layout=AttnLayout.RAGGED_3D,
            kv_pool=self.kv_pool,
            write_indices=graph_write_indices,
        )

        def captured_decode(
            input_ids: torch.Tensor, position_ids: torch.Tensor
        ) -> torch.Tensor:
            return self.model.decode(
                input_ids,
                position_ids=position_ids,
                attn_ctx=context,
            )

        graph = CudaGraph()
        graph.capture(
            captured_decode,
            {"input_ids": input_ids, "position_ids": position_ids},
        )
        return _LightNavGraphState(graph, backend, plan, graph_write_indices)

    @torch.no_grad()
    def _graph_decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        write_indices, sequence_length, position_ids, metadata = self._prepare_decode()
        state = self._graph_state
        if state is None:
            raise CudaGraphError("LightNav decode graph was not captured during setup.")
        state.backend.refresh_metadata(metadata)
        state.write_indices.copy_(write_indices)
        logits = state.graph.replay(
            {
                "input_ids": input_ids.to(self.device, dtype=torch.int64),
                "position_ids": position_ids,
            }
        ).clone()
        self._sequence_length = sequence_length
        self._last_position_ids = position_ids
        return logits

    @torch.no_grad()
    def decode_step(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.use_cuda_graph:
            return self._graph_decode(input_ids)
        return self._eager_decode(input_ids)

    @torch.no_grad()
    def generate(self, batch: LightNavLanguageForwardBatch) -> LightNavDecodeResult:
        logits = self.forward(batch)
        generated: list[torch.Tensor] = []
        for index in range(self.max_new_tokens):
            token = logits[..., -1, :].argmax(dim=-1)
            if token.ndim == 0:
                token = token.unsqueeze(0)
            generated.append(token)
            if index + 1 == self.max_new_tokens:
                break
            if (
                self.tokenizer.eos_token_id is not None
                and token.item() == self.tokenizer.eos_token_id
            ):
                break
            logits = self.decode_step(token[:, None])
        token_ids = torch.stack(generated, dim=1)
        text = self.tokenizer.decode(token_ids[0].tolist(), skip_special_tokens=False)
        self.reset()
        return LightNavDecodeResult(token_ids=token_ids, text=text)

    def close(self) -> None:
        self.reset()
        if self._graph_state is not None:
            self._graph_state.backend.close()
            self._graph_state = None
        for backend in (self.decode_backend, self.prefill_backend):
            close = getattr(backend, "close", None)
            if callable(close):
                close()

    @property
    def cuda_graph_active(self) -> bool:
        return self.use_cuda_graph and self._graph_state is not None

    @property
    def cuda_graph_profile_count(self) -> int:
        return int(self._graph_state is not None)


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


__all__ = [
    "LightNavDecodeResult",
    "LightNavLanguageForwardBatch",
    "LightNavLanguageRunner",
    "LightNavVisionForwardBatch",
    "LightNavVisionRunner",
]
