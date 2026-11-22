"""LightNav-0 single-request scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from phyai.models.lightnav.modeling_lightnav import LightNavModel
from phyai.models.lightnav.model_runner_lightnav import (
    LightNavLanguageForwardBatch,
    LightNavLanguageRunner,
    LightNavVisionForwardBatch,
    LightNavVisionRunner,
)
from phyai.models.lightnav.traj_vocab_lightnav import LightNavDecodedAction, LightNavRVQDecoder
from phyai.runtime.schedule import Scheduler


@dataclass(frozen=True)
class LightNavSchedulerRequest:
    """One request containing processor-ready LightNav inputs."""

    processed_inputs: Any


class LightNavScheduler(Scheduler):
    """Orchestrate one LightNav vision/language/decode request."""

    def __init__(
        self,
        model: LightNavModel,
        *,
        checkpoint_dir: str | Path,
        max_new_tokens: int = 5,
        max_cache_tokens: int = 8192,
        device: torch.device | str | None = None,
        use_cuda_graph: bool = False,
    ) -> None:
        self.model = model.eval()
        self.device = torch.device(device) if device is not None else _model_device(model)
        checkpoint_dir = Path(checkpoint_dir)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, padding_side="left")
        self.action_decoder = LightNavRVQDecoder.from_checkpoint(checkpoint_dir)
        if len(self.action_decoder.levels) != 3:
            raise ValueError(
                "This LightNav deployment expects exactly three RVQ action levels."
            )
        if int(max_new_tokens) != 5:
            raise ValueError(
                "This LightNav deployment requires max_new_tokens=5 "
                "for up to two optional pointing tokens and three RVQ action tokens."
            )
        self.max_new_tokens = 5
        self.vision_runner = LightNavVisionRunner(
            model.vision_model,
            device=self.device,
            params_dtype=next(model.parameters()).dtype,
        )
        self.language_runner = LightNavLanguageRunner(
            model.language_model,
            tokenizer=tokenizer,
            max_new_tokens=self.max_new_tokens,
            max_cache_tokens=max_cache_tokens,
            device=self.device,
            use_cuda_graph=use_cuda_graph,
        )

    def setup(self) -> None:
        self.vision_runner.setup()
        self.language_runner.setup()

    @torch.no_grad()
    def step(self, request: LightNavSchedulerRequest) -> LightNavDecodedAction:
        processed = request.processed_inputs
        vision_output = self.vision_runner.forward(
            LightNavVisionForwardBatch(
                pixel_values_videos=processed.pixel_values_videos,
                original_video_grid_thw=processed.original_video_grid_thw,
                post_vit_pool_factors=processed.post_vit_pool_factors,
            )
        )
        result = self.language_runner.generate(
            LightNavLanguageForwardBatch(
                input_ids=processed.input_ids,
                attention_mask=processed.attention_mask,
                video_grid_thw=processed.video_grid_thw,
                vision_output=vision_output,
            )
        )
        return self.action_decoder.decode(result.text, token_ids=result.token_ids)

    @torch.no_grad()
    def step_episode(self, processed) -> LightNavDecodedAction:
        vision_output = self.vision_runner.forward_episode(processed)
        result = self.language_runner.generate(
            LightNavLanguageForwardBatch(
                input_ids=processed.input_ids,
                attention_mask=processed.attention_mask,
                video_grid_thw=processed.video_grid_thw,
                vision_output=vision_output,
            )
        )
        return self.action_decoder.decode(result.text, token_ids=result.token_ids)

    def close(self) -> None:
        self.language_runner.close()
        self.vision_runner.close()


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


__all__ = ["LightNavSchedulerRequest", "LightNavScheduler"]
