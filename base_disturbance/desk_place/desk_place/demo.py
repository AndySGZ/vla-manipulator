"""Record the desk pick-and-place task, framed like the real dataset."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mj_env.scripts.scripted_pick import GraspSolver

from .env import make_env
from .expert import run_episode

W, H = 480, 360
OUT = Path(__file__).resolve().parents[1] / "out" / "desk_place.gif"


def _font(size):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    env = make_env()
    env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, W)
    env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, H)
    solver = GraspSolver(env.model)
    renderer = mujoco.Renderer(env.model, H, W)

    title, body = _font(20), _font(15)
    frames: list[Image.Image] = []

    def on_frame(action, observation, info):
        renderer.update_scene(env.data, camera="global_camera")
        left = Image.fromarray(np.asarray(renderer.render()).copy())
        renderer.update_scene(env.data, camera="wrist_camera")
        right = Image.fromarray(np.asarray(renderer.render()).copy())
        canvas = Image.new("RGB", (W * 2, H + 44), (10, 16, 22))
        canvas.paste(left, (0, 44))
        canvas.paste(right, (W, 44))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 6), "pick the red cube and place it on the black mat",
                  font=title, fill=(235, 240, 245))
        draw.text((12, 25), f"t={info['simulation_time_s']:5.2f}s   "
                            f"grasped={info['grasped']}   "
                            f"tcp-target {info['tcp_target_distance']*1000:4.0f} mm",
                  font=body, fill=(140, 195, 255))
        draw.text((W + 12, 25), "wrist camera", font=body, fill=(140, 195, 255))
        frames.append(canvas)

    result = run_episode(env, solver, seed=0, on_frame=on_frame)
    renderer.close()
    env.close()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUT, save_all=True, append_images=frames[1:],
                   duration=50, loop=0, optimize=True)
    print(f"{result['outcome']}  frames={len(frames)}  "
          f"{OUT.stat().st_size / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
