"""Run sequential LightNav-0 frame requests through one PhyAI episode.

Each step submits only the newest frame. LightNav keeps the episode history and
reuses post-ViT tubelet features when selected frames appear in later steps.

Usage::

    CUDA_VISIBLE_DEVICES=5 python examples/lightnav/run_lightnav_episode.py \
        --checkpoint /data/xuxiaofeng/go2/LightNav-0/checkpoints/LightNav-0 --n-frames 128
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from phyai.engine import Engine, EngineArgs
from phyai.engine_config import DeviceConfig, EngineConfig, RuntimeConfig
from phyai.models.lightnav import LightNavArgs, LightNavFrameRequest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", default='/data/xuxiaofeng/go2/LightNav-0/checkpoints/LightNav-0')
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--task", choices=("vlnce", "trackvla"), default="vlnce")
    parser.add_argument("--n-frames", type=int, default=8)
    parser.add_argument("--n-warmup", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=5)
    parser.add_argument("--vit-cache-entries", type=int, default=256)
    args = parser.parse_args()

    if args.n_frames <= 0:
        parser.error("--n-frames must be positive.")
    if args.n_warmup < 0:
        parser.error("--n-warmup must be non-negative.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu only for non-performance debugging.")

    engine = Engine(
        EngineArgs(
            plugin="lightnav",
            plugin_args=LightNavArgs(
                checkpoint_dir=args.checkpoint,
                max_new_tokens=args.max_new_tokens,
                inference_mode="episode",
                episode_task=args.task,
                vit_cache_entries=args.vit_cache_entries,
            ),
            config=EngineConfig(
                device=DeviceConfig(
                    target=args.device,
                    params_dtype=torch.bfloat16,
                ),
                runtime=RuntimeConfig(use_cuda_graph=True),
            ),
        )
    )
    try:
        for frame_index in range(args.n_warmup):
            frame = torch.full(
                (3, 256, 448), frame_index % 256, dtype=torch.uint8
            )
            engine.step(
                LightNavFrameRequest(
                    frame=frame,
                    instruction="walk to the red chair",
                    task=args.task,
                    reset=frame_index == 0,
                )
            )
        if args.device.startswith('cuda') and args.n_warmup:
            torch.cuda.synchronize()

        times_ms: list[float] = []
        for frame_index in range(args.n_frames):
            frame = torch.full(
                (3, 256, 448), frame_index % 256, dtype=torch.uint8
            )
            request = LightNavFrameRequest(
                frame=frame,
                instruction="walk to the red chair",
                task=args.task,
                reset=frame_index == 0,
            )
            started = time.perf_counter()
            output = engine.step(request)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            times_ms.append(elapsed_ms)
            print(
                f"frame {frame_index:3d} : {elapsed_ms:.2f} ms  "
                f"waypoints={tuple(output.waypoints.shape)}  "
                f"stop={output.stop}  action codes={output.action_codes}"
            )
            print(f"first waypoint : {output.waypoints[0].float().tolist()}")

        print(
            f"step latency  : mean={statistics.fmean(times_ms):.2f} ms  "
            f"median={statistics.median(times_ms):.2f} ms  "
            f"min={min(times_ms):.2f} ms  max={max(times_ms):.2f} ms  "
            f"(n_frames={args.n_frames})"
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
