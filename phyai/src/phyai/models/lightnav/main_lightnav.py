"""Engine registration and checkpoint loading for LightNav-0."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch

from phyai.engine import Engine, Entry, EntryArgs
from phyai.engine_config import get_engine_config
from phyai.models.lightnav.configuration_lightnav import LightNavConfig
from phyai.models.lightnav.modeling_lightnav import LightNavModel
from phyai.models.lightnav.weight_remap_lightnav import lightnav_weight_remap
from phyai.models.lightnav.requests_lightnav import LightNavRequest
from phyai.models.lightnav.scheduler_lightnav import (
    LightNavScheduler,
    LightNavSchedulerRequest,
)
from phyai.utils import load_config
from phyai.weights import load_pretrained


@dataclass
class LightNavArgs(EntryArgs):
    """Arguments used to construct a LightNav-0 inference plugin."""

    checkpoint_dir: str | Path | None = None
    config: LightNavConfig | None = None
    max_new_tokens: int = 3
    max_cache_tokens: int = 8192
    weight_strict: bool = True

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if self.max_cache_tokens <= 0:
            raise ValueError("max_cache_tokens must be positive.")


@Engine.register
class LightNavEntry(Entry):
    """Build, run, and release one LightNav-0 inference instance."""

    name: ClassVar[str] = "lightnav"
    args_cls: ClassVar[type[EntryArgs]] = LightNavArgs

    def __init__(self) -> None:
        self.model: LightNavModel | None = None
        self.processor = None
        self.scheduler: LightNavScheduler | None = None

    def setup(self, args: LightNavArgs) -> None:
        if self.model is not None or self.scheduler is not None:
            raise RuntimeError("LightNavEntry.setup may only be called once.")
        try:
            self._setup(args)
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note(
                    f"Cleanup after setup failure also failed: {cleanup_error!r}"
                )
            raise

    def _setup(self, args: LightNavArgs) -> None:
        if args.checkpoint_dir is None:
            raise ValueError("LightNav requires checkpoint_dir.")
        engine_config = get_engine_config()
        config = args.config or load_config(args.checkpoint_dir, LightNavConfig)
        model = LightNavModel(
            config,
            params_dtype=engine_config.device.params_dtype,
            device=engine_config.device.target,
        ).eval()
        load_pretrained(
            model,
            args.checkpoint_dir,
            remap=lightnav_weight_remap,
            strict=args.weight_strict,
        )

        from phyai_utils_tools.models.lightnav import LightNavProcessor

        processor = LightNavProcessor.from_pretrained(args.checkpoint_dir)
        scheduler = LightNavScheduler(
            model,
            checkpoint_dir=args.checkpoint_dir,
            max_new_tokens=args.max_new_tokens,
            max_cache_tokens=args.max_cache_tokens,
            device=engine_config.device.target,
            use_cuda_graph=engine_config.runtime.use_cuda_graph,
        )
        self.model = model
        self.processor = processor
        self.scheduler = scheduler
        scheduler.setup()

    def step(self, request: LightNavRequest):
        if self.scheduler is None or self.processor is None:
            raise RuntimeError("LightNavEntry.step called before setup.")
        processed = self.processor.preprocess(request)
        return self.scheduler.step(
            LightNavSchedulerRequest(processed_inputs=processed)
        )

    def close(self) -> None:
        try:
            if self.scheduler is not None:
                self.scheduler.close()
        finally:
            self.scheduler = None
            self.processor = None
            self.model = None

    def dump_targets(self) -> dict[str, torch.nn.Module]:
        return {} if self.model is None else {"model": self.model}


__all__ = ["LightNavArgs", "LightNavEntry"]
