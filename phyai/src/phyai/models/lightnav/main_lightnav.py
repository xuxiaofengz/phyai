"""Engine registration and checkpoint loading for LightNav-0."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch

from phyai.engine import Engine, Entry, EntryArgs
from phyai.engine_config import get_engine_config
from phyai.models.lightnav.configuration_lightnav import (
    LightNavConfig,
    LightNavSlowFastTierConfig,
)
from phyai.models.lightnav.episode_lightnav import LightNavEpisode, LightNavFrameRequest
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
    max_new_tokens: int = 64
    max_cache_tokens: int = 8192
    weight_strict: bool = True
    inference_mode: str = "stateless"
    episode_task: str = "vlnce"
    vit_cache_entries: int = 256

    def __post_init__(self) -> None:
        if self.inference_mode not in ("stateless", "episode"):
            raise ValueError("inference_mode must be 'stateless' or 'episode'.")
        if self.episode_task not in ("vlnce", "trackvla"):
            raise ValueError("episode_task must be 'vlnce' or 'trackvla'.")
        if self.vit_cache_entries <= 0:
            raise ValueError("vit_cache_entries must be positive.")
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
        self.episode: LightNavEpisode | None = None
        self.inference_mode = "stateless"
        self.episode_task = "vlnce"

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

        processor = LightNavProcessor.from_pretrained(
            args.checkpoint_dir,
            task=args.episode_task if args.inference_mode == "episode" else "vlnce",
            windowed=args.inference_mode == "episode",
        )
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
        self.inference_mode = args.inference_mode
        self.episode_task = args.episode_task
        if args.inference_mode == "episode":
            eval_config = json.loads(
                (Path(args.checkpoint_dir) / "eval_config.json").read_text(
                    encoding="utf-8"
                )
            )
            task_config = eval_config.get("tasks", {}).get(args.episode_task, {})
            tiers = task_config.get("slowfast_tiers", [])
            slowfast_tiers = tuple(
                LightNavSlowFastTierConfig.from_dict(tier) for tier in tiers
            )
            self.episode = LightNavEpisode(
                task=args.episode_task,
                slowfast_tiers=slowfast_tiers,
                num_history_frames=int(
                    task_config.get("num_history_frames", config.num_history_frames)
                ),
                video_fps=processor.video_fps,
                vit_cache_entries=args.vit_cache_entries,
                pool_enable=processor.pool_enable,
                pool_spatial=processor.pool_spatial,
            )
        scheduler.setup()

    def step(self, request: LightNavRequest | LightNavFrameRequest):
        if self.scheduler is None or self.processor is None:
            raise RuntimeError("LightNavEntry.step called before setup.")
        if self.inference_mode == "stateless":
            if not isinstance(request, LightNavRequest):
                raise TypeError("Stateless LightNav expects a LightNavRequest.")
            processed = self.processor.preprocess(request)
            return self.scheduler.step(
                LightNavSchedulerRequest(processed_inputs=processed)
            )
        if not isinstance(request, LightNavFrameRequest) or self.episode is None:
            raise TypeError("Episode LightNav expects a LightNavFrameRequest.")
        if request.task != self.episode_task:
            raise ValueError(
                "Frame request task must match the configured episode task."
            )
        if not request.instruction or not request.instruction.strip():
            raise ValueError("LightNav instruction must be non-empty.")
        if request.reset:
            self.episode.reset()
        self.episode.observe(request.frame)
        full_request = self.episode.request(request.instruction)
        if self.processor.pool_stage == "pre_vit":
            processed = self.processor.preprocess(full_request)
            return self.scheduler.step(
                LightNavSchedulerRequest(processed_inputs=processed)
            )
        processed = self.processor.preprocess_episode(full_request, self.episode.cache)
        return self.scheduler.step_episode(processed)

    def close(self) -> None:
        try:
            if self.scheduler is not None:
                self.scheduler.close()
        finally:
            self.scheduler = None
            self.processor = None
            self.model = None
            self.episode = None

    def dump_targets(self) -> dict[str, torch.nn.Module]:
        return {} if self.model is None else {"model": self.model}


__all__ = ["LightNavArgs", "LightNavEntry"]
