"""Benchmark one LightNav-0 request through the PhyAI Engine.

The example creates one deterministic, self-contained multi-segment request. It
runs warmup steps, measures repeated ``engine.step`` calls, and prints the decoded
RVQ waypoint output together with latency statistics. The request does not retain
history across calls and the language runner owns a request-local KV cache and optional fixed-profile CUDA Graph decode.

Usage::

    CUDA_VISIBLE_DEVICES=4 python examples/lightnav/run_lightnav.py \
        --checkpoint /data/xuxiaofeng/go2/LightNav-0/checkpoints/LightNav-0
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch

from phyai.engine import Engine, EngineArgs
from phyai.engine_config import DeviceConfig, EngineConfig, RuntimeConfig
from phyai.models.lightnav import LightNavArgs, LightNavRequest, LightNavVideoSegment


def make_synthetic_request(
    *,
    video_size: tuple[int, int],
    video_fps: float,
    total_frames: int,
    current_frame_index: int,
) -> LightNavRequest:
    """Build a deterministic multi-tier request for the benchmark."""

    height, width = video_size
    current_frames = torch.zeros(4, 3, height, width, dtype=torch.uint8)
    fast_frames = torch.full((4, 3, height, width), 127, dtype=torch.uint8)
    return LightNavRequest(
        instruction="walk to the red chair",
        task="vlnce",
        video_segments=(
            LightNavVideoSegment(
                frames=fast_frames,
                frame_indices=torch.tensor(
                    [
                        current_frame_index - 6,
                        current_frame_index - 5,
                        current_frame_index - 4,
                        current_frame_index - 3,
                    ]
                ),
                tier="fast",
            ),
            LightNavVideoSegment(
                frames=current_frames,
                frame_indices=torch.tensor(
                    [
                        current_frame_index - 2,
                        current_frame_index - 1,
                        current_frame_index,
                        current_frame_index,
                    ]
                ),
                tier="current",
            ),
        ),
        current_frame_index=current_frame_index,
        total_frames=total_frames,
        video_fps=video_fps,
    )


def benchmark(
    engine: Engine,
    request: LightNavRequest,
    *,
    n_warmup: int,
    n_timed: int,
) -> tuple[object, dict[str, float]]:
    """Warm up and time repeated ``engine.step`` calls."""

    if n_warmup < 0:
        raise ValueError("n_warmup must be non-negative.")
    if n_timed <= 0:
        raise ValueError("n_timed must be positive.")

    output = None
    for _ in range(n_warmup):
        output = engine.step(request)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(n_timed):
        started = time.perf_counter()
        output = engine.step(request)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - started) * 1000.0)

    if output is None:
        raise RuntimeError("benchmark produced no output.")
    return output, {
        "mean": statistics.fmean(times_ms),
        "median": statistics.median(times_ms),
        "stdev": statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0,
        "min": min(times_ms),
        "max": max(times_ms),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", default="/data/xuxiaofeng/go2/LightNav-0/checkpoints/LightNav-0"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--current-frame", type=int, default=7)
    parser.add_argument("--total-frames", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--n-warmup", type=int, default=5)
    parser.add_argument("--n-timed", type=int, default=50)
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error(
            "CUDA is unavailable; use --device cpu only for non-performance debugging."
        )

    engine = Engine(
        EngineArgs(
            plugin="lightnav",
            plugin_args=LightNavArgs(
                checkpoint_dir=args.checkpoint,
                max_new_tokens=args.max_new_tokens,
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
        request = make_synthetic_request(
            video_size=(256, 448),
            video_fps=4.0,
            total_frames=args.total_frames,
            current_frame_index=args.current_frame,
        )
        output, stats = benchmark(
            engine,
            request,
            n_warmup=args.n_warmup,
            n_timed=args.n_timed,
        )
        print(f"waypoints shape : {tuple(output.waypoints.shape)}")
        print(f"stop            : {output.stop}")
        print(f"action codes    : {output.action_codes}")
        print(
            f"step latency    : mean={stats['mean']:.2f} ms  "
            f"median={stats['median']:.2f} ms  "
            f"std={stats['stdev']:.2f} ms  "
            f"min={stats['min']:.2f} ms  max={stats['max']:.2f} ms  "
            f"(n_warmup={args.n_warmup}, n_timed={args.n_timed})"
        )
        print(f"first waypoint  : {output.waypoints[0].float().tolist()}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
