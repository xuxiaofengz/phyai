"""Request and output schemas for LightNav inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch


LightNavTask = Literal["vlnce", "trackvla"]


@dataclass(frozen=True)
class LightNavPoint:
    """Decoded one-point grounding result in normalized frame coordinates."""

    point_id: int | None
    state: str
    normalized_xy: tuple[float, float] | None


@dataclass(frozen=True)
class LightNavPointing:
    """Decoded affordance (apos) and object (opos) points."""

    apos: LightNavPoint
    opos: LightNavPoint


@dataclass(frozen=True)
class LightNavVideoSegment:
    """One client-selected, chronological LightNav video segment.

    ``frames`` contains RGB uint8 frames in ``(T, 3, H, W)`` layout. The client
    owns history selection; the segment retains absolute episode frame indices so
    the processor can reproduce LightNav's timestamp contract.
    """

    frames: torch.Tensor
    frame_indices: torch.Tensor
    tier: str


@dataclass(frozen=True)
class LightNavRequest:
    """One self-contained, request-level stateless LightNav inference request."""

    instruction: str
    task: LightNavTask
    video_segments: tuple[LightNavVideoSegment, ...]
    current_frame_index: int
    total_frames: int
    video_fps: float = 4.0
    window_timestamps: bool = False


@dataclass(frozen=True)
class LightNavOutput:
    """Decoded LightNav trajectory output for one request."""

    waypoints: torch.Tensor
    stop: bool
    action_codes: tuple[int, ...]
    raw_text: str
    pointing: LightNavPointing


__all__ = [
    "LightNavOutput",
    "LightNavPoint",
    "LightNavPointing",
    "LightNavRequest",
    "LightNavTask",
    "LightNavVideoSegment",
]
