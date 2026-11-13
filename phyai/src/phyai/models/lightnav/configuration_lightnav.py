"""Configuration for LightNav-0 inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

from phyai.models.configuration import PretrainedConfig
from phyai.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)


LIGHTNAV_MODES = ("vlnce", "trackvla")
LIGHTNAV_TIER_MODES = ("dense", "burst", "span", "anchor")
LIGHTNAV_POOL_MODES = ("avg", "max")
LIGHTNAV_POOL_STAGES = ("pre_vit", "post_vit")


def _default_lightnav_qwen3vl_config() -> Qwen3VLConfig:
    """Return the Qwen3-VL configuration used by the LightNav-0 checkpoint."""
    return Qwen3VLConfig(
        vision=Qwen3VLVisionConfig(
            depth=24,
            hidden_size=1024,
            hidden_act="gelu_pytorch_tanh",
            intermediate_size=4096,
            num_heads=16,
            in_channels=3,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=2560,
            num_position_embeddings=2304,
            deepstack_visual_indexes=(5, 11, 17),
            initializer_range=0.02,
        ),
        text=Qwen3VLTextConfig(
            vocab_size=156048,
            hidden_size=2560,
            intermediate_size=9728,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            rope_theta=5000000.0,
            mrope_section=(24, 20, 20),
            max_position_embeddings=262144,
            attention_bias=False,
            tie_word_embeddings=True,
        ),
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
        tie_word_embeddings=True,
    )


def _default_slowfast_tiers() -> tuple["LightNavSlowFastTierConfig", ...]:
    return (
        LightNavSlowFastTierConfig(
            name="current",
            age_lo=0,
            age_hi=1,
            mode="dense",
            pool_spatial=1,
        ),
        LightNavSlowFastTierConfig(
            name="fast",
            age_lo=2,
            age_hi=33,
            mode="dense",
            pool_spatial=2,
        ),
        LightNavSlowFastTierConfig(
            name="mid",
            age_lo=34,
            age_hi=89,
            mode="burst",
            pool_spatial=2,
            pair_stride=6,
        ),
        LightNavSlowFastTierConfig(
            name="long",
            age_lo=90,
            age_hi=1_000_000,
            mode="span",
            pool_spatial=4,
            num_pairs=14,
        ),
        LightNavSlowFastTierConfig(
            name="anchor",
            age_lo=0,
            age_hi=0,
            mode="anchor",
            pool_spatial=4,
            num_frames=2,
        ),
    )


@dataclass(frozen=True)
class LightNavSlowFastTierConfig(PretrainedConfig):
    """One LightNav history-sampling tier."""

    name: str = "current"
    age_lo: int = 0
    age_hi: int = 1
    mode: str = "dense"
    pool_spatial: int = 1
    pool_mode: str = "avg"
    pair_stride: int | None = None
    num_pairs: int | None = None
    num_frames: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LightNavSlowFastTierConfig":
        return cls(**{key: value for key, value in data.items() if key in cls.field_names()})

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("LightNav SlowFast tier name must be non-empty.")
        if self.mode not in LIGHTNAV_TIER_MODES:
            raise ValueError(
                f"LightNav SlowFast tier mode must be one of {LIGHTNAV_TIER_MODES}, "
                f"got {self.mode!r}."
            )
        if self.pool_spatial <= 0:
            raise ValueError("LightNav SlowFast tier pool_spatial must be positive.")
        if self.pool_mode not in LIGHTNAV_POOL_MODES:
            raise ValueError(
                f"LightNav SlowFast tier pool_mode must be one of {LIGHTNAV_POOL_MODES}, "
                f"got {self.pool_mode!r}."
            )
        if self.mode == "anchor":
            if self.num_frames is None or self.num_frames <= 0:
                raise ValueError("Anchor tiers require a positive num_frames.")
            return
        if self.age_lo < 0 or self.age_hi < self.age_lo:
            raise ValueError(
                "LightNav SlowFast tier requires 0 <= age_lo <= age_hi, "
                f"got [{self.age_lo}, {self.age_hi}]."
            )
        if self.mode == "burst" and (
            self.pair_stride is None or self.pair_stride < 2
        ):
            raise ValueError("Burst tiers require pair_stride >= 2.")
        if self.mode == "span" and (self.num_pairs is None or self.num_pairs <= 0):
            raise ValueError("Span tiers require a positive num_pairs.")


@dataclass(frozen=True)
class LightNavConfig(PretrainedConfig):
    """LightNav-0 runtime configuration and its Qwen3-VL backbone config."""

    nested_sources: ClassVar[dict[str, str]] = {}

    model_type: str = "qwen3_vl"
    qwen3vl: Qwen3VLConfig = field(default_factory=_default_lightnav_qwen3vl_config)
    video_size: tuple[int, int] = (256, 448)
    video_fps: float = 4.0
    num_history_frames: int = 64
    pool_enable: bool = True
    pool_spatial: int = 2
    pool_mode: str = "avg"
    pool_stage: str = "post_vit"
    slowfast_tiers: tuple[LightNavSlowFastTierConfig, ...] = field(
        default_factory=_default_slowfast_tiers
    )
    prompt_style: str = "unified_traj"
    timestamp_relative: bool = True
    predict_horizon: int = 10
    action_tokenizer_method: str = "rvq"
    action_tokenizer_levels: tuple[int, ...] = (256, 256, 256)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LightNavConfig":
        """Load LightNav fields and the nested Qwen3-VL checkpoint config."""
        raw = dict(data)
        payload = raw.get("lightnav", raw)
        qwen_payload = payload.get("qwen3vl", raw)
        qwen3vl = (
            qwen_payload
            if isinstance(qwen_payload, Qwen3VLConfig)
            else Qwen3VLConfig.from_dict(qwen_payload)
        )

        values: dict[str, Any] = {"qwen3vl": qwen3vl}
        for key in cls.field_names() - {"qwen3vl", "slowfast_tiers"}:
            if key in payload:
                values[key] = payload[key]

        tiers = payload.get("slowfast_tiers")
        if tiers is not None:
            values["slowfast_tiers"] = tuple(
                tier
                if isinstance(tier, LightNavSlowFastTierConfig)
                else LightNavSlowFastTierConfig.from_dict(tier)
                for tier in tiers
            )

        if "video_size" in values:
            values["video_size"] = tuple(values["video_size"])
        if "action_tokenizer_levels" in values:
            values["action_tokenizer_levels"] = tuple(
                int(level) for level in values["action_tokenizer_levels"]
            )
        return cls(**values)

    def __post_init__(self) -> None:
        if self.model_type != "qwen3_vl":
            raise ValueError(
                f"LightNav expects model_type='qwen3_vl', got {self.model_type!r}."
            )
        if len(self.video_size) != 2 or any(size <= 0 for size in self.video_size):
            raise ValueError(
                f"video_size must contain two positive dimensions, got {self.video_size!r}."
            )
        if self.video_fps <= 0:
            raise ValueError("video_fps must be positive.")
        if self.num_history_frames <= 0:
            raise ValueError("num_history_frames must be positive.")
        if self.pool_spatial <= 0:
            raise ValueError("pool_spatial must be positive.")
        if self.pool_mode not in LIGHTNAV_POOL_MODES:
            raise ValueError(
                f"pool_mode must be one of {LIGHTNAV_POOL_MODES}, got {self.pool_mode!r}."
            )
        if self.pool_stage not in LIGHTNAV_POOL_STAGES:
            raise ValueError(
                f"pool_stage must be one of {LIGHTNAV_POOL_STAGES}, got {self.pool_stage!r}."
            )
        if not self.slowfast_tiers:
            raise ValueError("slowfast_tiers must not be empty.")
        if self.predict_horizon <= 0:
            raise ValueError("predict_horizon must be positive.")
        if self.action_tokenizer_method != "rvq":
            raise ValueError(
                "LightNav-0 expects action_tokenizer_method='rvq', "
                f"got {self.action_tokenizer_method!r}."
            )
        if not self.action_tokenizer_levels or any(
            level <= 0 for level in self.action_tokenizer_levels
        ):
            raise ValueError("action_tokenizer_levels must contain positive sizes.")


__all__ = [
    "LIGHTNAV_MODES",
    "LIGHTNAV_POOL_MODES",
    "LIGHTNAV_POOL_STAGES",
    "LIGHTNAV_TIER_MODES",
    "LightNavConfig",
    "LightNavSlowFastTierConfig",
]
