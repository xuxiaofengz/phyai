"""Episode-local history, frame selection, and tubelet feature reuse."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch

from phyai.models.lightnav.modeling_lightnav import LightNavVisionOutput
from phyai.models.lightnav.requests_lightnav import (
    LightNavRequest,
    LightNavTask,
    LightNavVideoSegment,
)


TubeletKey = tuple[int, int, int, int]


@dataclass(frozen=True)
class LightNavFrameRequest:
    """Append a new RGB frame, resetting the episode first when requested."""

    frame: torch.Tensor
    instruction: str
    task: LightNavTask = "vlnce"
    reset: bool = False


@dataclass(frozen=True)
class CachedTubelet:
    video_embed: torch.Tensor
    deepstack_embeds: tuple[torch.Tensor, ...]


class LightNavTubeletCache:
    """Bounded per-episode cache of unpooled visual embeddings."""

    def __init__(self, max_entries: int) -> None:
        if max_entries <= 0:
            raise ValueError("vit_cache_entries must be positive.")
        self.max_entries = max_entries
        self._entries: OrderedDict[TubeletKey, CachedTubelet] = OrderedDict()

    def clear(self) -> None:
        self._entries.clear()

    def plan(self, keys: tuple[TubeletKey, ...]) -> LightNavTubeletPlan:
        hits: dict[TubeletKey, CachedTubelet] = {}
        misses: list[TubeletKey] = []
        for key in keys:
            entry = self._entries.get(key)
            if entry is None:
                misses.append(key)
            else:
                self._entries.move_to_end(key)
                hits[key] = entry
        return LightNavTubeletPlan(self, keys, hits, tuple(misses))

    def put(self, key: TubeletKey, entry: CachedTubelet) -> None:
        self._entries[key] = entry
        self._entries.move_to_end(key)
        if len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)


@dataclass
class LightNavTubeletPlan:
    cache: LightNavTubeletCache
    keys: tuple[TubeletKey, ...]
    hits: dict[TubeletKey, CachedTubelet]
    misses: tuple[TubeletKey, ...]

    def assemble(
        self, output: LightNavVisionOutput | None, merge_size: int
    ) -> LightNavVisionOutput:
        if self.misses:
            if output is None:
                raise ValueError("Missing ViT output for uncached tubelets.")
            sizes = [h * w // (merge_size * merge_size) for _, _, h, w in self.misses]
            if output.video_embeds.shape[0] != sum(sizes) or any(
                layer.shape[0] != sum(sizes) for layer in output.deepstack_visual_embeds
            ):
                raise ValueError("Miss embeddings do not match the tubelet grid.")
            video_parts = output.video_embeds.split(sizes, dim=0)
            deep_parts = [
                layer.split(sizes, dim=0) for layer in output.deepstack_visual_embeds
            ]
            for i, key in enumerate(self.misses):
                entry = CachedTubelet(
                    video_parts[i].detach(),
                    tuple(layer[i].detach() for layer in deep_parts),
                )
                self.hits[key] = entry
                self.cache.put(key, entry)
        if not self.keys:
            raise ValueError("An episode request must contain at least one tubelet.")
        entries = [self.hits[key] for key in self.keys]
        return LightNavVisionOutput(
            video_embeds=torch.cat([entry.video_embed for entry in entries], dim=0),
            deepstack_visual_embeds=[
                torch.cat([entry.deepstack_embeds[i] for entry in entries], dim=0)
                for i in range(len(entries[0].deepstack_embeds))
            ],
        )


class LightNavEpisode:
    """Own one local episode's frames, absolute frame IDs, and feature cache."""

    def __init__(
        self,
        *,
        task: LightNavTask,
        slowfast_tiers: tuple,
        num_history_frames: int,
        video_fps: float,
        vit_cache_entries: int,
        pool_enable: bool,
        pool_spatial: int,
    ) -> None:
        self.task = task
        self.slowfast_tiers = slowfast_tiers
        self.num_history_frames = num_history_frames
        self.video_fps = video_fps
        self.pool_enable = pool_enable
        self.pool_spatial = pool_spatial
        self.frames: list[torch.Tensor] = []
        self.next_frame_id = 0
        self.cache = LightNavTubeletCache(vit_cache_entries)

    def reset(self) -> None:
        self.frames.clear()
        self.next_frame_id = 0
        self.cache.clear()

    def observe(self, frame: torch.Tensor) -> None:
        if (
            not isinstance(frame, torch.Tensor)
            or frame.ndim != 3
            or frame.shape[0] != 3
        ):
            raise ValueError("LightNav episode frame must have shape (3, H, W).")
        if frame.dtype != torch.uint8 and not frame.is_floating_point():
            raise TypeError("LightNav episode frame must be uint8 or floating point.")
        if self.frames and frame.shape != self.frames[0].shape:
            raise ValueError("LightNav episode frames must have the same shape.")
        self.frames.append(frame.detach().to("cpu").clone())
        self.next_frame_id += 1
        if not self.slowfast_tiers and len(self.frames) > self.num_history_frames:
            self.frames.pop(0)

    def request(self, instruction: str) -> LightNavRequest:
        if not self.frames:
            raise ValueError("Cannot predict without an episode frame.")
        current = self.next_frame_id - 1
        if self.slowfast_tiers:
            selected = _slowfast_segments(current, self.slowfast_tiers)
            segments = tuple(
                LightNavVideoSegment(
                    frames=torch.stack([self.frames[i] for i in ids]),
                    frame_indices=torch.tensor(ids, dtype=torch.int64),
                    tier=name,
                )
                for name, ids in selected
            )
        else:
            ids = list(range(self.next_frame_id - len(self.frames), self.next_frame_id))
            pooled_history = self.pool_enable and self.pool_spatial > 1 and len(ids) > 2
            selected = (
                [("fast", ids[:-2]), ("current", ids[-2:])]
                if pooled_history
                else [("current", ids)]
            )
            segments = tuple(
                LightNavVideoSegment(
                    frames=torch.stack([self.frames[i - ids[0]] for i in part]),
                    frame_indices=torch.tensor(part, dtype=torch.int64),
                    tier=name,
                )
                for name, part in selected
            )
        return LightNavRequest(
            instruction=instruction,
            task=self.task,
            video_segments=segments,
            current_frame_index=current,
            total_frames=self.next_frame_id,
            video_fps=self.video_fps,
            window_timestamps=not bool(self.slowfast_tiers),
        )


def _tier_ages(tier, available: int) -> list[int]:
    lo, hi = tier.age_lo, tier.age_hi
    if tier.mode == "dense":
        return list(range(lo, min(hi, available - 1) + 1))
    if tier.mode == "burst":
        ages = []
        for start in range(lo, hi + 1, tier.pair_stride):
            if start + 1 < available:
                ages.extend((start, start + 1))
        return ages
    reachable = min(hi, available - 2)
    if reachable < lo:
        return []
    if tier.num_pairs <= 1 or reachable == lo:
        starts = [reachable]
    else:
        span = reachable - lo
        raw = sorted(
            {lo + round(i * span / (tier.num_pairs - 1)) for i in range(tier.num_pairs)}
        )
        starts = []
        for start in raw:
            if not starts or start - starts[-1] >= 2:
                starts.append(start)
    return [age for start in starts for age in (start, start + 1)]


def _slowfast_segments(current: int, tiers: tuple) -> list[tuple[str, list[int]]]:
    available = current + 1
    dense = {
        current - age
        for tier in tiers
        if tier.mode == "dense"
        for age in _tier_ages(tier, available)
    }
    anchored = {
        i
        for tier in tiers
        if tier.mode == "anchor"
        for i in range(min(current + 1, tier.num_frames))
        if i not in dense
    }
    segments = []
    for tier in tiers:
        if tier.mode == "anchor":
            ids = sorted(i for i in anchored if i < tier.num_frames)
        elif tier.mode == "dense":
            ids = sorted(current - age for age in _tier_ages(tier, available))
        else:
            ages = _tier_ages(tier, available)
            ids = []
            for start in range(0, len(ages), 2):
                first, second = current - ages[start], current - ages[start + 1]
                if first not in anchored and second not in anchored:
                    ids.extend((first, second))
            ids.sort()
        if ids:
            if len(ids) % 2:
                ids.append(ids[-1])
            segments.append((tier.name, ids))
    segments.sort(key=lambda item: item[1][0])
    return segments
