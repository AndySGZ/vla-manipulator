"""Collect place-task demonstrations in the same staging format as the pick task.

Nothing about the record schema changes: ``state``/``actions`` stay 6-dimensional
normalised motor coordinates, the two cameras keep their names, and the mat is
just part of the scene.  A consumer cannot tell which task produced an episode
except by its ``task`` string.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mj_env import objects
from mj_env.adapters import LeRobotSO101Adapter
from mj_env.demonstrations import StagingDataset, SynchronizedEpisodeRecorder
from mj_env.scripts.scripted_pick import GraspSolver

from .env import make_env
from .expert import run_episode

TASK_PROMPT = "pick up the red cube and place it on the black mat"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--jitter-mm", type=float, default=8.0,
                        help="cube start jitter around the nominal spot")
    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.root.exists():
        parser.error(f"dataset root already exists: {args.root}")

    env = make_env(image_size=(args.height, args.width))
    fps = round(env.control_hz)
    dataset = StagingDataset(root=args.root, fps=fps)
    solver = GraspSolver(env.model)
    adapter = LeRobotSO101Adapter(env)

    results_path = args.root / "collection_results.jsonl"
    saved = 0
    try:
        for offset in range(args.episodes):
            seed = args.seed + offset
            rng = env.np_random
            jitter = rng.uniform(-args.jitter_mm, args.jitter_mm, size=2) / 1000.0
            from .env import CUBE_START
            cube_xy = CUBE_START + jitter
            recorder = SynchronizedEpisodeRecorder(
                dataset=dataset, adapter=adapter, fps=fps, task=TASK_PROMPT
            )
            result = run_episode(env, solver, seed=seed, on_frame=recorder.on_frame,
                                 cube_xy=cube_xy)
            save = bool(result["success"])
            record = {**result, "seed": seed, "frames": recorder.frame_index,
                      "cube_start": cube_xy.tolist(), "saved": save}
            if save:
                dataset.save_episode(metadata=record)
                saved += 1
            else:
                dataset.clear_episode_buffer()
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{offset + 1}/{args.episodes}] seed={seed} "
                  f"{result['outcome']:10s} saved={save} "
                  f"frames={recorder.frame_index}")
    finally:
        env.close()

    print(f"\n{saved}/{args.episodes} episodes saved to {args.root}")
    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())
