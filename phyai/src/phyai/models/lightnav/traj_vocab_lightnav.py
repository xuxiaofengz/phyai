"""LightNav-0 RVQ action-token decoder."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


_ACTION_TOKEN_PATTERN = re.compile(r"<act_l(\d+)_(\d+)>")


@dataclass(frozen=True)
class LightNavDecodedAction:
    """Decoded LightNav action chunk and its source RVQ codes."""

    waypoints: torch.Tensor
    action_codes: tuple[int, ...]
    stop: bool


class LightNavRVQDecoder:
    """Decode LightNav-0 coarse-to-fine RVQ action tokens."""

    def __init__(
        self,
        *,
        bundle_path: str | Path,
        levels: tuple[int, ...],
        horizon: int,
        representation: str,
        codebooks: tuple[np.ndarray, ...],
        jacobian_weights: np.ndarray,
        stop_level_zero: int | None,
    ) -> None:
        if not levels:
            raise ValueError("LightNav RVQ levels must not be empty.")
        if horizon <= 0:
            raise ValueError("LightNav RVQ horizon must be positive.")
        if representation not in {"se2_diff", "ego_abs"}:
            raise ValueError(
                "LightNav RVQ representation must be 'se2_diff' or 'ego_abs', "
                f"got {representation!r}."
            )
        if len(codebooks) != len(levels):
            raise ValueError("LightNav codebook count must match RVQ levels.")
        feature_dim = horizon * 3
        if jacobian_weights.shape != (feature_dim,):
            raise ValueError(
                "LightNav jacobian_weights must have shape "
                f"({feature_dim},), got {jacobian_weights.shape}."
            )
        if not np.all(np.isfinite(jacobian_weights)) or np.any(
            jacobian_weights == 0
        ):
            raise ValueError("LightNav jacobian_weights must be finite and non-zero.")
        for index, (level, codebook) in enumerate(zip(levels, codebooks)):
            if codebook.shape != (level, feature_dim):
                raise ValueError(
                    f"LightNav codebook {index} must have shape "
                    f"({level}, {feature_dim}), got {codebook.shape}."
                )
        self.bundle_path = Path(bundle_path)
        self.levels = tuple(int(level) for level in levels)
        self.horizon = int(horizon)
        self.representation = representation
        self.codebooks = tuple(codebooks)
        self.jacobian_weights = jacobian_weights
        self.stop_level_zero = stop_level_zero

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path) -> "LightNavRVQDecoder":
        """Load the action-tokenizer bundle shipped with a LightNav checkpoint."""
        bundle_path = Path(checkpoint) / "action_tokenizer"
        manifest_path = bundle_path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"LightNav RVQ manifest not found: {manifest_path}")
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("method") != "rvq":
            raise ValueError(
                f"LightNav action tokenizer must use method='rvq', got {manifest.get('method')!r}."
            )
        levels = tuple(int(level) for level in manifest["levels"])
        horizon = int(manifest["horizon"])
        codebooks = tuple(
            np.load(bundle_path / filename).astype(np.float32, copy=False)
            for filename in manifest["codebook_files"]
        )
        jacobian_weights = np.load(
            bundle_path / manifest["jacobian_weights_file"]
        ).astype(np.float32, copy=False)
        stop = manifest.get("stop") or {}
        stop_level_zero = stop.get("l0")
        return cls(
            bundle_path=bundle_path,
            levels=levels,
            horizon=horizon,
            representation=str(manifest["representation"]),
            codebooks=codebooks,
            jacobian_weights=jacobian_weights,
            stop_level_zero=(
                int(stop_level_zero) if stop_level_zero is not None else None
            ),
        )

    def parse_action_codes(self, text: str) -> tuple[int, ...]:
        """Parse one code for every RVQ level from generated text."""
        by_level: dict[int, int] = {}
        for match in _ACTION_TOKEN_PATTERN.finditer(text):
            level = int(match.group(1))
            code = int(match.group(2))
            if level in by_level and by_level[level] != code:
                raise ValueError(f"LightNav RVQ level {level} appears more than once.")
            by_level[level] = code
        expected_levels = tuple(range(len(self.levels)))
        if tuple(sorted(by_level)) != expected_levels:
            raise ValueError(
                "LightNav output must contain exactly one action token for every "
                f"level {expected_levels}, got {sorted(by_level)} from {text!r}."
            )
        codes = tuple(by_level[level] for level in expected_levels)
        for level, code, size in zip(expected_levels, codes, self.levels):
            if not 0 <= code < size:
                raise ValueError(
                    f"LightNav RVQ code {code} at level {level} is outside [0, {size})."
                )
        return codes

    def decode(self, text: str) -> LightNavDecodedAction:
        """Decode generated action tokens into ``(horizon, 3)`` waypoints."""
        codes = self.parse_action_codes(text)
        if self.stop_level_zero is not None and codes[0] == self.stop_level_zero:
            return LightNavDecodedAction(
                waypoints=torch.zeros((self.horizon, 3), dtype=torch.float32),
                action_codes=codes,
                stop=True,
            )
        reconstruction = np.zeros(self.horizon * 3, dtype=np.float32)
        for level, code in enumerate(codes):
            reconstruction += self.codebooks[level][code]
        features = (reconstruction / self.jacobian_weights).reshape(self.horizon, 3)
        if self.representation == "se2_diff":
            waypoints = _compose_se2(features)
        else:
            waypoints = features.astype(np.float32, copy=False)
        return LightNavDecodedAction(
            waypoints=torch.from_numpy(np.ascontiguousarray(waypoints)),
            action_codes=codes,
            stop=False,
        )


def _compose_se2(deltas: np.ndarray) -> np.ndarray:
    """Compose per-step local SE(2) deltas into absolute waypoints."""
    deltas = np.asarray(deltas, dtype=np.float64)
    if deltas.ndim != 2 or deltas.shape[1] != 3:
        raise ValueError(f"expected LightNav deltas with shape (H, 3), got {deltas.shape}.")
    output = np.empty_like(deltas)
    x = 0.0
    y = 0.0
    theta = 0.0
    for index, (dx, dy, dtheta) in enumerate(deltas):
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        x += cos_theta * dx - sin_theta * dy
        y += sin_theta * dx + cos_theta * dy
        theta = (theta + dtheta + np.pi) % (2 * np.pi) - np.pi
        output[index] = (x, y, theta)
    return output.astype(np.float32)


__all__ = ["LightNavDecodedAction", "LightNavRVQDecoder"]
