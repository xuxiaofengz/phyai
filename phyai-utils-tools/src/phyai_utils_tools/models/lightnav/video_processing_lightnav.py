"""LightNav video patch packing for pre-resized CPU RGB frames."""

from __future__ import annotations

import torch

from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import PILImageResampling, SizeDict
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
from transformers.utils import TensorType


class LightNavVideoProcessor(Qwen3VLVideoProcessor):
    """Avoid repeated shape grouping for LightNav's prepared video segments."""

    def _preprocess(
        self,
        videos: list[torch.Tensor],
        do_convert_rgb: bool = True,
        do_resize: bool = True,
        size: SizeDict | None = None,
        resample: PILImageResampling | int | None = PILImageResampling.BICUBIC,
        do_rescale: bool = True,
        rescale_factor: float = 1 / 255.0,
        do_normalize: bool = True,
        image_mean: float | list[float] | None = None,
        image_std: float | list[float] | None = None,
        patch_size: int | None = None,
        temporal_patch_size: int | None = None,
        merge_size: int | None = None,
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchFeature:
        common = {
            "do_convert_rgb": do_convert_rgb,
            "do_resize": do_resize,
            "size": size,
            "resample": resample,
            "do_rescale": do_rescale,
            "rescale_factor": rescale_factor,
            "do_normalize": do_normalize,
            "image_mean": image_mean,
            "image_std": image_std,
            "patch_size": patch_size,
            "temporal_patch_size": temporal_patch_size,
            "merge_size": merge_size,
            "return_tensors": return_tensors,
            **kwargs,
        }
        if (
            do_resize
            or do_rescale
            or not do_normalize
            or not videos
            or not isinstance(patch_size, int)
            or not isinstance(temporal_patch_size, int)
            or not isinstance(merge_size, int)
            or min(patch_size, temporal_patch_size, merge_size) <= 0
            or not all(
                isinstance(video, torch.Tensor)
                and video.ndim == 4
                and video.shape[0] > 0
                and video.shape[1] == 3
                and video.device.type == "cpu"
                and video.dtype == torch.float32
                and video.is_contiguous()
                and video.shape[-2] % (patch_size * merge_size) == 0
                and video.shape[-1] % (patch_size * merge_size) == 0
                for video in videos
            )
        ):
            return super()._preprocess(videos, **common)

        flattened: list[torch.Tensor] = []
        grids: list[list[int]] = []
        for video in videos:
            frames, channels, height, width = video.shape
            patches = self.rescale_and_normalize(
                video.unsqueeze(0),
                do_rescale,
                rescale_factor,
                do_normalize,
                image_mean,
                image_std,
            )
            if pad := -frames % temporal_patch_size:
                patches = torch.cat(
                    (patches, patches[:, -1:].expand(-1, pad, -1, -1, -1)),
                    dim=1,
                )
            grid_t = patches.shape[1] // temporal_patch_size
            grid_h = height // patch_size
            grid_w = width // patch_size
            patches = patches.view(
                1,
                grid_t,
                temporal_patch_size,
                channels,
                grid_h // merge_size,
                merge_size,
                patch_size,
                grid_w // merge_size,
                merge_size,
                patch_size,
            )
            patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
            flattened.append(
                patches.reshape(
                    grid_t * grid_h * grid_w,
                    channels * temporal_patch_size * patch_size * patch_size,
                )
            )
            grids.append([grid_t, grid_h, grid_w])

        return BatchFeature(
            data={
                "pixel_values_videos": torch.cat(flattened, dim=0),
                "video_grid_thw": torch.tensor(grids),
            },
            tensor_type=return_tensors,
        )


__all__ = ["LightNavVideoProcessor"]
