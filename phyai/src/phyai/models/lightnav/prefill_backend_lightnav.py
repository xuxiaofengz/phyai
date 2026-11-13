"""Request-length-aware FlashInfer prefill for LightNav."""

from __future__ import annotations

import torch

from phyai.layers.attention.paged.backends.flashinfer import FlashInferPagedBackend
from phyai.layers.attention.utils import get_global_fi_workspace


class LightNavFlashInferPrefillBackend(FlashInferPagedBackend):
    """Plan each real prefix without imposing the first request's graph size."""

    def init_cuda_graph_state(
        self,
        *,
        max_batch_size: int,
        max_num_tokens: int,
        max_paged_kv_indices: int,
        device: torch.device,
        params_dtype: torch.dtype,
        layer_proto,
    ) -> None:
        from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper

        if self._wrapper is not None:
            return
        self._max_batch_size = int(max_batch_size)
        self._max_paged_kv_indices = int(max_paged_kv_indices)
        self._params_dtype = params_dtype
        self._layer_proto = layer_proto
        self._wrapper = BatchPrefillWithPagedKVCacheWrapper(
            get_global_fi_workspace(device, prefill_backend=self._prefill_backend),
            "NHD",
            backend=self._prefill_backend,
            use_cuda_graph=False,
        )

    def supports_capture(self) -> bool:
        return False
