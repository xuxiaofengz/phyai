"""LightNav-0 preprocessing and output adaptation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from phyai_utils_tools.processing.base_processor import BaseModelProcessor
from phyai_utils_tools.processing.pipeline import ProcessorPipeline, ProcessorStep
from phyai_utils_tools.processing.transition import Transition


LIGHTNAV_DEFAULT_PROCESSOR_NAME = "Qwen/Qwen3-VL-4B-Instruct"
_LIGHTNAV_TASKS = {"vlnce", "trackvla"}
_LIGHTNAV_TIERS = {"current", "fast", "mid", "long", "anchor"}
_LIGHTNAV_POOL_MODES = {"avg", "max"}
_LIGHTNAV_POOL_STAGES = {"pre_vit", "post_vit"}


def build_qwen3vl_video_processor(config: Mapping[str, Any]) -> Any:
    """Build a Qwen3-VL video processor from checkpoint metadata."""
    from phyai_utils_tools.models.lightnav.video_processing_lightnav import (
        LightNavVideoProcessor,
    )

    options = dict(config)
    options.pop("video_processor_type", None)
    return LightNavVideoProcessor(**options)


def build_qwen3vl_processor(
    checkpoint: str | Path,
    *,
    video_processor_config: Mapping[str, Any],
) -> Any:
    """Build the standard Qwen3-VL processor from checkpoint components."""
    from transformers import AutoImageProcessor, AutoTokenizer
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    image_processor = AutoImageProcessor.from_pretrained(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    chat_template = getattr(tokenizer, "chat_template", None)
    chat_template_path = Path(checkpoint) / "chat_template.jinja"
    if chat_template is None and chat_template_path.is_file():
        chat_template = chat_template_path.read_text(encoding="utf-8")
    if chat_template is None:
        raise ValueError(f"No Qwen3-VL chat template found in {checkpoint!r}.")
    return Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=build_qwen3vl_video_processor(video_processor_config),
        chat_template=chat_template,
    )


_LIGHTNAV_PROMPT = (
    "You are a mobile robot. You are given visual observations over time, "
    "ordered from earliest to most recent: {videos}. "
    "Your assigned task is: <navigation_task>{task}</navigation_task>. "
    "You may be at the beginning, middle, or end of the task. "
    "Predict your future trajectory as a sequence of coarse-to-fine trajectory tokens."
)


def _segment_offsets(segments, temporal_patch_size):
    start = 0
    for segment in segments:
        yield start, segment
        start += (
            len(segment.frame_indices) + temporal_patch_size - 1
        ) // temporal_patch_size


@dataclass(frozen=True)
class LightNavVideoMetadata:
    """Absolute frame metadata retained for timestamp-aware video processing."""

    frame_indices: torch.Tensor
    total_frames: int
    video_fps: float
    pool_spatial: int
    pool_mode: str
    tier: str


@dataclass(frozen=True)
class LightNavProcessedInputs:
    """Model-ready single-request inputs for the LightNav scheduler."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    pixel_values_videos: torch.Tensor
    video_grid_thw: torch.Tensor
    original_video_grid_thw: torch.Tensor
    post_vit_pool_factors: torch.Tensor
    video_metadata: tuple[LightNavVideoMetadata, ...]
    prompt: str
    max_seq_len: int
    episode_plan: Any = None
    miss_video_grid_thw: torch.Tensor | None = None


@dataclass
class LightNavPrepareStep(ProcessorStep):
    """Validate a request and convert it through a Qwen3-VL processor."""

    processor: Any
    target_size: tuple[int, int]
    video_fps: float
    temporal_patch_size: int
    spatial_merge_size: int
    pool_enable: bool
    pool_spatial: int
    pool_mode: str
    pool_stage: str
    timestamp_relative: bool
    prompt_style: str
    tier_pool_spatial: Mapping[str, int]
    tier_pool_modes: Mapping[str, str]
    max_seq_len: int

    def __call__(self, transition: Transition) -> Transition:
        request = transition["request"]
        self._validate_request(request)
        videos: list[torch.Tensor] = []
        metadata: list[LightNavVideoMetadata] = []
        episode_cache = transition.get("episode_cache")
        episode_plan = None
        tubelet_mask = None
        if episode_cache is not None:
            if self.pool_stage != "post_vit":
                raise ValueError("Tubelet cache requires post_vit pooling.")
            patch = int(self.processor.video_processor.patch_size)
            height, width = self.target_size
            grid_h, grid_w = height // patch, width // patch
            keys = tuple(
                (
                    int(indices[min(t, len(indices) - 1)]),
                    int(indices[min(t + 1, len(indices) - 1)]),
                    grid_h,
                    grid_w,
                )
                for segment in request.video_segments
                for indices in [segment.frame_indices.tolist()]
                for t in range(0, len(indices), self.temporal_patch_size)
            )
            episode_plan = episode_cache.plan(keys)
            miss_keys = set(episode_plan.misses)
            tubelet_mask = [
                [
                    key not in miss_keys
                    for key in keys[
                        start : start
                        + (len(segment.frame_indices) + self.temporal_patch_size - 1)
                        // self.temporal_patch_size
                    ]
                ]
                for start, segment in _segment_offsets(
                    request.video_segments, self.temporal_patch_size
                )
            ]

        for segment in request.video_segments:
            frame_indices = segment.frame_indices.to(dtype=torch.int64, device="cpu")
            videos.append(
                segment.frames
                if episode_plan is not None
                else self._prepare_frames(segment.frames)
            )
            metadata.append(
                LightNavVideoMetadata(
                    frame_indices=frame_indices,
                    total_frames=int(request.total_frames),
                    video_fps=float(request.video_fps),
                    pool_spatial=self._pool_factor(segment.tier),
                    pool_mode=self._pool_mode(segment.tier),
                    tier=segment.tier,
                )
            )

        messages = self._build_messages(request, videos)
        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        video_processor = self.processor.video_processor
        window_reference = max(
            (len(item.frame_indices) - 1 for item in metadata), default=0
        )
        if episode_plan is not None:
            video_processor._episode_tubelet_mask = tubelet_mask
            video_processor._episode_prepare_frames = self._prepare_frames
            video_processor._episode_target_size = self.target_size
        try:
            processed = self.processor(
                text=prompt,
                videos=videos,
                video_metadata=[
                    self._to_transformers_metadata(
                        item,
                        request.current_frame_index,
                        request.window_timestamps,
                        window_reference,
                    )
                    for item in metadata
                ],
                return_tensors="pt",
                return_metadata=True,
            )
        finally:
            if episode_plan is not None:
                video_processor._episode_tubelet_mask = None
                video_processor._episode_prepare_frames = None
                video_processor._episode_target_size = None
        input_ids = self._ensure_batch(processed["input_ids"], "input_ids")
        attention_mask = processed.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = self._ensure_batch(attention_mask, "attention_mask").bool()

        pixel_values_videos = processed["pixel_values_videos"]
        if pixel_values_videos.ndim == 3 and pixel_values_videos.shape[0] == 1:
            pixel_values_videos = pixel_values_videos.squeeze(0)
        original_grid = processed["video_grid_thw"]
        if original_grid.ndim == 3 and original_grid.shape[0] == 1:
            original_grid = original_grid.squeeze(0)
        original_grid = original_grid.to(dtype=torch.int64, device="cpu")
        miss_grid = (
            torch.tensor(
                [[1, key[2], key[3]] for key in episode_plan.misses], dtype=torch.int64
            ).reshape(-1, 3)
            if episode_plan is not None
            else None
        )
        if original_grid.ndim != 2 or original_grid.shape[1] != 3:
            raise ValueError(
                "Qwen3-VL processor must return video_grid_thw with shape "
                f"(num_videos, 3), got {tuple(original_grid.shape)}."
            )

        pool_factors = torch.tensor(
            [item.pool_spatial for item in metadata], dtype=torch.int64
        )
        pool_modes = [item.pool_mode for item in metadata]
        if self.pool_stage == "pre_vit":
            pixel_values_videos, pooled_grid = pool_video_tokens(
                pixel_values_videos,
                original_grid,
                pool_factors,
                pool_modes,
                self.spatial_merge_size,
            )
            original_for_runner = pooled_grid
        else:
            pooled_grid = compute_pooled_grid_per_video(
                original_grid,
                pool_factors,
                self.spatial_merge_size,
            )
            original_for_runner = original_grid

        input_ids = replace_video_placeholders(
            input_ids,
            video_token_id=int(self.processor.video_token_id),
            vision_start_token_id=int(self.processor.vision_start_token_id),
            vision_end_token_id=int(self.processor.vision_end_token_id),
            original_grid=original_grid,
            target_grid=pooled_grid,
            merge_size=self.spatial_merge_size,
        )
        if attention_mask.shape != input_ids.shape:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if input_ids.numel() > self.max_seq_len:
            input_ids = input_ids[: self.max_seq_len]
            attention_mask = attention_mask[: self.max_seq_len]

        return {
            **transition,
            "processed": LightNavProcessedInputs(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=pooled_grid,
                original_video_grid_thw=original_for_runner,
                post_vit_pool_factors=pool_factors,
                video_metadata=tuple(metadata),
                prompt=prompt,
                max_seq_len=self.max_seq_len,
                episode_plan=episode_plan,
                miss_video_grid_thw=miss_grid,
            ),
        }

    def _validate_request(self, request: Any) -> None:
        if not hasattr(request, "video_segments"):
            raise TypeError("LightNav processor expects a LightNavRequest.")
        if not isinstance(request.instruction, str) or not request.instruction.strip():
            raise ValueError("LightNav instruction must be a non-empty string.")
        if request.task not in _LIGHTNAV_TASKS:
            raise ValueError(f"Unsupported LightNav task {request.task!r}.")
        if not request.video_segments:
            raise ValueError(
                "LightNav request must contain at least one video segment."
            )
        if request.video_fps <= 0:
            raise ValueError("LightNav request video_fps must be positive.")
        if abs(float(request.video_fps) - self.video_fps) > 1e-6:
            raise ValueError(
                f"LightNav request video_fps={request.video_fps} does not match "
                f"checkpoint video_fps={self.video_fps}."
            )
        if request.total_frames <= 0:
            raise ValueError("LightNav request total_frames must be positive.")
        if not 0 <= request.current_frame_index < request.total_frames:
            raise ValueError(
                "LightNav current_frame_index must be within total_frames, got "
                f"{request.current_frame_index} for {request.total_frames}."
            )

        previous_last: int | None = None
        contains_current = False
        for index, segment in enumerate(request.video_segments):
            if segment.tier not in _LIGHTNAV_TIERS:
                raise ValueError(
                    f"LightNav segment {index} has unsupported tier {segment.tier!r}."
                )
            frames = segment.frames
            frame_indices = segment.frame_indices
            if not isinstance(frames, torch.Tensor):
                raise TypeError(f"LightNav segment {index} frames must be a tensor.")
            if frames.ndim != 4 or frames.shape[1] != 3:
                raise ValueError(
                    "LightNav frames must have shape (T, 3, H, W), got "
                    f"{tuple(frames.shape)} for segment {index}."
                )
            if frames.shape[0] == 0:
                raise ValueError(f"LightNav segment {index} must not be empty.")
            if frame_indices.ndim != 1 or frame_indices.shape[0] != frames.shape[0]:
                raise ValueError(
                    f"LightNav segment {index} frame_indices must match frame count."
                )
            indices = frame_indices.to(dtype=torch.int64, device="cpu")
            if bool((indices < 0).any()) or bool(
                (indices >= request.total_frames).any()
            ):
                raise ValueError(
                    f"LightNav segment {index} frame_indices must be in [0, total_frames)."
                )
            if indices.numel() > 1 and bool((indices[1:] < indices[:-1]).any()):
                raise ValueError(
                    f"LightNav segment {index} frame_indices must be non-decreasing."
                )
            first, last = int(indices[0]), int(indices[-1])
            if previous_last is not None and first < previous_last:
                raise ValueError(
                    "LightNav video_segments must be ordered chronologically."
                )
            previous_last = last
            contains_current |= bool((indices == request.current_frame_index).any())
        if not contains_current:
            raise ValueError(
                "LightNav request segments must contain current_frame_index."
            )

    def _prepare_frames(self, frames: torch.Tensor) -> torch.Tensor:
        frames = frames.detach().cpu()
        if frames.dtype == torch.uint8:
            frames = frames.float().div(255.0)
        elif frames.is_floating_point():
            frames = frames.float()
            if frames.numel() and float(frames.min()) < 0:
                frames = (frames + 1.0).div(2.0)
            frames = frames.clamp(0, 1)
        else:
            raise TypeError("LightNav frames must be uint8 or floating point.")

        target_h, target_w = self.target_size
        if tuple(frames.shape[-2:]) != (target_h, target_w):
            frames = F.interpolate(
                frames,
                size=self.target_size,
                mode="bilinear",
                align_corners=False,
            )
        return frames

    def _pool_factor(self, tier: str) -> int:
        if not self.pool_enable:
            return 1
        return int(self.tier_pool_spatial.get(tier, self.pool_spatial))

    def _pool_mode(self, tier: str) -> str:
        mode = str(self.tier_pool_modes.get(tier, self.pool_mode))
        if mode not in _LIGHTNAV_POOL_MODES:
            raise ValueError(
                f"Unsupported LightNav pool_mode {mode!r} for tier {tier!r}."
            )
        return mode

    def _build_messages(
        self, request: Any, videos: list[torch.Tensor]
    ) -> list[dict[str, Any]]:
        if self.prompt_style != "unified_traj":
            raise ValueError(
                "LightNav processor currently supports prompt_style='unified_traj' only."
            )
        video_placeholders = " ".join("<video>" for _ in videos)
        prompt = _LIGHTNAV_PROMPT.format(
            videos=video_placeholders,
            task=request.instruction,
        )
        content: list[dict[str, Any]] = []
        parts = prompt.split("<video>")
        for index, part in enumerate(parts):
            if part.strip():
                content.append({"type": "text", "text": part.strip()})
            if index + 1 < len(parts):
                content.append({"type": "video", "video": videos[index]})
        return [{"role": "user", "content": content}]

    def _to_transformers_metadata(
        self,
        metadata: LightNavVideoMetadata,
        current_frame_index: int,
        window_timestamps: bool = False,
        window_reference: int = 0,
    ) -> Any:
        from transformers.video_utils import VideoMetadata

        indices = metadata.frame_indices.tolist()
        if window_timestamps:
            indices = list(range(len(indices)))
            if self.timestamp_relative:
                indices = [window_reference - index for index in indices]
        elif self.timestamp_relative:
            indices = [current_frame_index - index for index in indices]
        return VideoMetadata(
            total_num_frames=metadata.total_frames,
            fps=metadata.video_fps,
            frames_indices=indices,
        )

    @staticmethod
    def _ensure_batch(value: torch.Tensor, name: str) -> torch.Tensor:
        if value.ndim == 1:
            return value.unsqueeze(0)
        if value.ndim != 2 or value.shape[0] != 1:
            raise ValueError(
                f"LightNav processor expected {name} shape (S,) or (1, S), "
                f"got {tuple(value.shape)}."
            )
        return value


def compute_pooled_grid_per_video(
    video_grid_thw: torch.Tensor,
    pool_factors: torch.Tensor,
    merge_size: int,
) -> torch.Tensor:
    """Compute post-ViT pooled grids while retaining pre-pool geometry separately."""

    if video_grid_thw.shape[0] != pool_factors.shape[0]:
        raise ValueError("pool_factors length must equal the number of videos.")
    pooled: list[list[int]] = []
    for row, factor in zip(video_grid_thw.tolist(), pool_factors.tolist()):
        t, h, w = (int(value) for value in row)
        factor = int(factor)
        if factor <= 1:
            pooled.append([t, h, w])
            continue
        merged_h = h // merge_size
        merged_w = w // merge_size
        pooled.append(
            [
                t,
                math.ceil(merged_h / factor) * merge_size,
                math.ceil(merged_w / factor) * merge_size,
            ]
        )
    return torch.tensor(
        pooled, dtype=video_grid_thw.dtype, device=video_grid_thw.device
    )


def pool_video_tokens(
    pixel_values_videos: torch.Tensor,
    video_grid_thw: torch.Tensor,
    pool_factors: torch.Tensor,
    pool_modes: list[str],
    merge_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply pre-ViT spatial pooling to Qwen3-VL patch vectors."""

    if pixel_values_videos.ndim != 2:
        raise ValueError("pixel_values_videos must have shape (patches, patch_dim).")
    split_sizes = [int(torch.prod(row)) for row in video_grid_thw]
    if sum(split_sizes) != pixel_values_videos.shape[0]:
        raise ValueError(
            "pixel_values_videos and video_grid_thw have inconsistent sizes."
        )

    blocks: list[torch.Tensor] = []
    grids: list[list[int]] = []
    offset = 0
    for index, row in enumerate(video_grid_thw.tolist()):
        t, h, w = (int(value) for value in row)
        block = pixel_values_videos[offset : offset + split_sizes[index]]
        offset += split_sizes[index]
        factor = int(pool_factors[index])
        mode = pool_modes[index]
        if factor <= 1:
            blocks.append(block)
            grids.append([t, h, w])
            continue
        if mode not in _LIGHTNAV_POOL_MODES:
            raise ValueError(f"Unsupported pool mode {mode!r}.")
        merged_h, merged_w = h // merge_size, w // merge_size
        if merged_h % factor or merged_w % factor:
            raise ValueError(
                f"Video grid {(t, h, w)} is not divisible by pool factor {factor}."
            )
        patch_dim = block.shape[-1]
        values = block.view(
            t,
            merged_h,
            merged_w,
            merge_size * merge_size,
            patch_dim,
        )
        values = values.view(
            t,
            merged_h,
            merged_w,
            merge_size * merge_size * patch_dim,
        ).permute(0, 3, 1, 2)
        if mode == "avg":
            values = F.avg_pool2d(values, factor, factor)
        else:
            values = F.max_pool2d(values, factor, factor)
        pooled_h, pooled_w = merged_h // factor, merged_w // factor
        values = values.permute(0, 2, 3, 1).contiguous()
        values = values.view(t, pooled_h, pooled_w, merge_size * merge_size, patch_dim)
        blocks.append(values.reshape(t * (h // factor) * (w // factor), patch_dim))
        grids.append([t, h // factor, w // factor])
    return torch.cat(blocks, dim=0), torch.tensor(grids, dtype=video_grid_thw.dtype)


def replace_video_placeholders(
    input_ids: torch.Tensor,
    *,
    video_token_id: int,
    vision_start_token_id: int,
    vision_end_token_id: int,
    original_grid: torch.Tensor,
    target_grid: torch.Tensor,
    merge_size: int,
) -> torch.Tensor:
    """Resize each per-frame video placeholder run after spatial pooling."""

    if input_ids.ndim == 1:
        sequence = input_ids
    elif input_ids.ndim == 2 and input_ids.shape[0] == 1:
        sequence = input_ids[0]
    else:
        raise ValueError(
            "LightNav input_ids must have shape (S,) or (1, S), "
            f"got {tuple(input_ids.shape)}."
        )
    ids = sequence.tolist()
    output: list[int] = []
    video_index = 0
    frame_index = 0
    index = 0
    while index < len(ids):
        token = ids[index]
        if token != vision_start_token_id:
            output.append(token)
            index += 1
            continue
        end = index + 1
        while end < len(ids) and ids[end] != vision_end_token_id:
            end += 1
        if end >= len(ids):
            raise ValueError("Unterminated video placeholder group in input_ids.")
        body = ids[index + 1 : end]
        if not body or any(token_id != video_token_id for token_id in body):
            output.extend(ids[index : end + 1])
            index = end + 1
            continue
        if video_index >= original_grid.shape[0]:
            raise ValueError("More video placeholder groups than video grid rows.")
        original_t = int(original_grid[video_index, 0])
        target_h = int(target_grid[video_index, 1])
        target_w = int(target_grid[video_index, 2])
        target_per_frame = target_h * target_w // (merge_size * merge_size)
        original_per_frame = len(body)
        expected_per_frame = (
            int(original_grid[video_index, 1])
            * int(original_grid[video_index, 2])
            // (merge_size * merge_size)
        )
        if original_per_frame != expected_per_frame:
            raise ValueError(
                "Video placeholder group length does not match its original grid: "
                f"got {original_per_frame}, expected {expected_per_frame}."
            )
        output.append(vision_start_token_id)
        output.extend([video_token_id] * target_per_frame)
        output.append(vision_end_token_id)
        frame_index += 1
        if frame_index == original_t:
            video_index += 1
            frame_index = 0
        index = end + 1
    if video_index != original_grid.shape[0] or frame_index != 0:
        raise ValueError(
            "Video placeholder groups do not match video_grid_thw: "
            f"consumed video={video_index}, frame={frame_index}, "
            f"expected videos={original_grid.shape[0]}."
        )
    result = torch.tensor(output, dtype=sequence.dtype, device=sequence.device)
    return result.unsqueeze(0) if input_ids.ndim == 2 else result


@dataclass(frozen=True)
class LightNavPostprocessor:
    """Callable postprocessor that preserves the scheduler output contract."""

    def __call__(self, output: Any) -> Any:
        return output


class LightNavProcessor(BaseModelProcessor):
    """Prepare one stateless LightNav request for the PhyAI scheduler."""

    def __init__(
        self,
        *,
        processor: Any,
        video_size: tuple[int, int] = (256, 448),
        video_fps: float = 4.0,
        temporal_patch_size: int = 2,
        spatial_merge_size: int = 2,
        pool_enable: bool = True,
        pool_spatial: int = 2,
        pool_mode: str = "avg",
        pool_stage: str = "post_vit",
        timestamp_relative: bool = True,
        prompt_style: str = "unified_traj",
        max_seq_len: int = 8192,
        video_processor_config: Mapping[str, Any] | None = None,
        tier_pool_spatial: Mapping[str, int] | None = None,
        tier_pool_modes: Mapping[str, str] | None = None,
    ) -> None:
        if len(video_size) != 2 or any(int(size) <= 0 for size in video_size):
            raise ValueError(
                f"video_size must contain two positive values, got {video_size!r}."
            )
        if video_fps <= 0 or temporal_patch_size <= 0 or spatial_merge_size <= 0:
            raise ValueError(
                "LightNav processor geometry and video_fps must be positive."
            )
        if pool_spatial <= 0:
            raise ValueError("pool_spatial must be positive.")
        if pool_mode not in _LIGHTNAV_POOL_MODES:
            raise ValueError(f"Unsupported LightNav pool_mode {pool_mode!r}.")
        if pool_stage not in _LIGHTNAV_POOL_STAGES:
            raise ValueError(f"Unsupported LightNav pool_stage {pool_stage!r}.")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")
        self.processor = processor
        self.video_size = tuple(int(size) for size in video_size)
        self.video_fps = float(video_fps)
        self.temporal_patch_size = int(temporal_patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.pool_enable = bool(pool_enable)
        self.pool_spatial = int(pool_spatial)
        self.pool_mode = pool_mode
        self.pool_stage = pool_stage
        self.timestamp_relative = bool(timestamp_relative)
        self.prompt_style = prompt_style
        self.max_seq_len = int(max_seq_len)
        self.video_processor_config = dict(video_processor_config or {})
        self.tier_pool_spatial = dict(
            tier_pool_spatial
            or {"current": 1, "fast": 2, "mid": 2, "long": 4, "anchor": 4}
        )
        self.tier_pool_modes = dict(
            tier_pool_modes or {tier: pool_mode for tier in _LIGHTNAV_TIERS}
        )
        self._configure_video_processor()
        super().__init__()

    def _configure_video_processor(self) -> None:
        video_processor = getattr(self.processor, "video_processor", None)
        if video_processor is None:
            video_processor = build_qwen3vl_video_processor(self.video_processor_config)
            self.processor.video_processor = video_processor
        video_processor.do_sample_frames = False
        video_processor.do_resize = False
        video_processor.do_rescale = False
        video_processor.do_normalize = True
        video_processor.temporal_patch_size = self.temporal_patch_size
        video_processor.merge_size = self.spatial_merge_size

    def preprocess_episode(self, request: Any, cache: Any) -> LightNavProcessedInputs:
        if self.pool_stage != "post_vit":
            raise ValueError("Episode cache requires post_vit pooling.")
        return self.preprocessor.steps[0]({"request": request, "episode_cache": cache})[
            "processed"
        ]

    def build_preprocessor(self) -> ProcessorPipeline:
        return ProcessorPipeline(
            name="lightnav_preprocessor",
            steps=[
                LightNavPrepareStep(
                    processor=self.processor,
                    target_size=self.video_size,
                    video_fps=self.video_fps,
                    temporal_patch_size=self.temporal_patch_size,
                    spatial_merge_size=self.spatial_merge_size,
                    pool_enable=self.pool_enable,
                    pool_spatial=self.pool_spatial,
                    pool_mode=self.pool_mode,
                    pool_stage=self.pool_stage,
                    timestamp_relative=self.timestamp_relative,
                    prompt_style=self.prompt_style,
                    tier_pool_spatial=self.tier_pool_spatial,
                    max_seq_len=self.max_seq_len,
                    tier_pool_modes=self.tier_pool_modes,
                )
            ],
            to_transition=lambda request: {"request": request},
            to_output=lambda transition: transition["processed"],
        )

    def build_postprocessor(self) -> ProcessorPipeline:
        return ProcessorPipeline(
            name="lightnav_postprocessor",
            steps=[],
            to_transition=lambda output: {"output": output},
            to_output=lambda transition: LightNavPostprocessor()(transition["output"]),
        )

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        *,
        processor: Any = None,
        task: str = "vlnce",
        windowed: bool = False,
        **overrides: Any,
    ) -> "LightNavProcessor":
        """Load the LightNav checkpoint processor and eval configuration."""
        root = Path(checkpoint)
        eval_config = json.loads(
            (root / "eval_config.json").read_text(encoding="utf-8")
        )
        common = dict(eval_config.get("common", {}))
        task_config = eval_config.get("tasks", {}).get(task, {})
        processor_config = json.loads(
            (root / "processor_config.json").read_text(encoding="utf-8")
        )
        tiers = task_config.get("slowfast_tiers", [])
        tier_pool_spatial = {
            str(tier["name"]): int(tier["pool_spatial"]) for tier in tiers
        }
        tier_pool_modes = {
            str(tier["name"]): str(tier.get("pool_mode", "avg")) for tier in tiers
        }
        if processor is None:
            processor = build_qwen3vl_processor(
                root,
                video_processor_config=processor_config.get("video_processor", {}),
            )
        options: dict[str, Any] = {
            "video_size": tuple(common.get("video_size", (256, 448))),
            "video_fps": float(task_config.get("video_fps", 4.0)),
            "pool_enable": bool(common.get("pool_enable", True)),
            "pool_spatial": int(common.get("pool_spatial", 2)),
            "pool_stage": str(common.get("pool_stage", "post_vit")),
            "timestamp_relative": bool(task_config.get("timestamp_relative", True)),
            "prompt_style": str(task_config.get("prompt_style", "unified_traj")),
            "max_seq_len": int(common.get("max_seq_len", 8192)),
            "video_processor_config": dict(processor_config.get("video_processor", {})),
            "tier_pool_spatial": tier_pool_spatial,
            "tier_pool_modes": tier_pool_modes,
        }
        if windowed and not tiers:
            options["tier_pool_spatial"] = {
                "fast": options["pool_spatial"],
                "current": 1,
            }
        options.update(overrides)
        return cls(processor=processor, **options)


__all__ = [
    "LIGHTNAV_DEFAULT_PROCESSOR_NAME",
    "LightNavPostprocessor",
    "LightNavPrepareStep",
    "LightNavProcessedInputs",
    "LightNavProcessor",
    "LightNavVideoMetadata",
    "build_qwen3vl_processor",
    "build_qwen3vl_video_processor",
    "compute_pooled_grid_per_video",
    "pool_video_tokens",
    "replace_video_placeholders",
]
