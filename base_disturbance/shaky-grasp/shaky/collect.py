"""Collect expert demonstrations from a disturbed base, in the *original* format.

The point of this file is what it does **not** change.  Episodes are written by
``mj_env.demonstrations.StagingDataset`` through the same
``SynchronizedEpisodeRecorder`` and the same ``LeRobotSO101Adapter`` the
undisturbed collector uses, so a downstream consumer cannot tell the two
datasets apart:

    state:     float32[T, 6]     normalized motor coordinates
    actions:   float32[T, 6]     normalized motor coordinates
    timestamp: float64[T]
    image:     uint8[T, H, W, 3]
    wrist_image: uint8[T, H, W, 3]
    task:      str

The base pose is deliberately **not** part of the observation.  It is sampled
per episode, recorded in the manifest as side-channel metadata for analysis,
and nothing else.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mj_env import objects
from mj_env.adapters import LeRobotSO101Adapter
from mj_env.demonstrations import StagingDataset, SynchronizedEpisodeRecorder

from .env import make_env
from .motion import MODES, BaseMotion, Circle, Heave, Push, Still, Sway
from .expert import BaseAwareSolver, run_episode

#: Same gate as the undisturbed collector: reject the rare alternate IK branch.
MAX_WRIST_ROLL_EXCESS_DEGREES = 90.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", choices=objects.NAMES, required=True)
    parser.add_argument("--episodes", type=int, default=10, help="attempts")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    # -- disturbance mode ---------------------------------------------------
    parser.add_argument("--motion", choices=sorted(MODES), default="still",
                        help="which base disturbance to replay")
    # still: one pose per episode, sampled inside this envelope.
    parser.add_argument("--xy-mm", type=float, default=0.0)
    parser.add_argument("--tilt-deg", type=float, default=0.0)
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    # sway: sinusoidal.
    parser.add_argument("--sway-mm", type=float, default=0.0)
    parser.add_argument("--sway-hz", type=float, default=0.5)
    parser.add_argument("--sway-tilt-deg", type=float, default=0.0)
    # heave: vertical up-down.
    parser.add_argument("--heave-mm", type=float, default=15.0)
    parser.add_argument("--heave-hz", type=float, default=0.5)
    # push: short shove every period.
    parser.add_argument("--push-mm", type=float, default=0.0)
    parser.add_argument("--push-deg", type=float, default=0.0)
    parser.add_argument("--push-period-s", type=float, default=2.5)
    parser.add_argument("--push-duration-s", type=float, default=0.25)
    # circle: uniform circular motion.
    parser.add_argument("--circle-radius-mm", type=float, default=20.0)
    parser.add_argument("--circle-period-s", type=float, default=4.0)
    parser.add_argument("--circle-tilt-deg", type=float, default=0.0)
    parser.add_argument("--circle-yaw-follow", action="store_true",
                        help="turn the base with the tangent, like a vehicle")
    args = parser.parse_args()

    if args.motion == "none":
        motion = BaseMotion()
    elif args.motion == "still":
        motion = Still(xy=args.xy_mm / 1000.0, tilt_deg=args.tilt_deg,
                       yaw_deg=args.yaw_deg)
    elif args.motion == "sway":
        motion = Sway(amplitude_mm=args.sway_mm, hz=args.sway_hz,
                      tilt_deg=args.sway_tilt_deg)
    elif args.motion == "heave":
        motion = Heave(amplitude_mm=args.heave_mm, hz=args.heave_hz)
    elif args.motion == "push":
        motion = Push(mm=args.push_mm, tilt_deg=args.push_deg,
                      period_s=args.push_period_s,
                      duration_s=args.push_duration_s)
    else:
        motion = Circle(radius_mm=args.circle_radius_mm,
                        period_s=args.circle_period_s,
                        tilt_deg=args.circle_tilt_deg,
                        yaw_follow=args.circle_yaw_follow)

    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.root.exists():
        parser.error(f"dataset root already exists: {args.root}")

    env = make_env(motion=motion, image_size=(args.height, args.width))
    fps = round(env.control_hz)
    if abs(env.control_hz - fps) > 1e-9:
        raise ValueError(f"LeRobot requires integer fps, got {env.control_hz}")

    dataset = StagingDataset(root=args.root, fps=fps)
    solver = BaseAwareSolver(env.model, env)
    adapter = LeRobotSO101Adapter(env)
    task = objects.BY_NAME[args.object].prompt

    results_path = args.root / "collection_results.jsonl"
    saved = attempted = 0
    try:
        for offset in range(args.episodes):
            seed = args.seed + offset
            recorder = SynchronizedEpisodeRecorder(
                dataset=dataset, adapter=adapter, fps=fps, task=task
            )
            result = run_episode(
                env, solver, seed=seed, target=args.object, on_frame=recorder.on_frame
            )
            attempted += 1
            excess = recorder.wrist_roll_excess_degrees
            save = bool(result["success"] and excess <= MAX_WRIST_ROLL_EXCESS_DEGREES)
            # Side channel only: what the base was doing during this episode.
            base_pose = {
                "position": env.data.qpos[0:3].tolist(),
                "quaternion": env.data.qpos[3:7].tolist(),
            }
            record = {
                **result,
                "seed": seed,
                "frames": recorder.frame_index,
                "fps": fps,
                "wrist_roll_excess_degrees": excess,
                "saved": save,
                "base_pose": base_pose,
                "disturbance": {
                    "mode": motion.name,
                    **motion.params(),
                },
            }
            if save:
                dataset.save_episode(metadata=record)
                saved += 1
            else:
                # A rejected episode must not leak its frames into the next
                # one: the buffer is shared across attempts.
                dataset.clear_episode_buffer()
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{offset + 1}/{args.episodes}] seed={seed} {result['outcome']:8s} "
                  f"saved={save} frames={recorder.frame_index}")
    finally:
        env.close()

    print(f"\n{saved}/{attempted} episodes saved to {args.root}")
    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())
