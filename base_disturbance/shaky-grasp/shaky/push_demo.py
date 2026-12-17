"""Record a pick while the bench is shoved every few seconds."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .env import make_env
from .motion import Push
from .expert import BaseAwareSolver, run_episode

PANEL = 480
OUT = Path(__file__).resolve().parents[1] / "out" / "push_demo.gif"
PUSH = Push(mm=0.020, tilt_deg=2.5, period_s=2.5, duration_s=0.25)


def _font(size):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    env = make_env(motion=PUSH)
    env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, PANEL)
    env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, PANEL)
    solver = BaseAwareSolver(env.model, env)
    renderer = mujoco.Renderer(env.model, PANEL, PANEL)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat = np.array([0.22, 0.0, 0.12])
    camera.azimuth, camera.elevation, camera.distance = 128, -22, 0.95

    title, body, small = _font(21), _font(16), _font(15)
    frames: list[Image.Image] = []
    peaks = {"value": 0.0}

    def on_frame(action, observation, info):
        offset = float(np.linalg.norm(env.data.qpos[:3] - env._nominal)) * 1000.0
        peaks["value"] = max(peaks["value"], offset)
        offset_vector, _ = env.motion.pose(float(env.data.time))
        pushing = float(np.linalg.norm(offset_vector)) > 1e-4
        renderer.update_scene(env.data, camera=camera)
        image = Image.fromarray(np.asarray(renderer.render()).copy())
        canvas = Image.new("RGB", (PANEL, PANEL + 52), (10, 16, 22))
        canvas.paste(image, (0, 52))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 5), "pick while the bench is shoved", font=title,
                  fill=(235, 240, 245))
        draw.text((12, 28), f"t={env.data.time:5.2f}s   base offset {offset:4.1f} mm"
                            f"   peak {peaks['value']:4.1f} mm", font=body,
                  fill=(140, 195, 255))
        if pushing:
            draw.rectangle([PANEL - 96, 6, PANEL - 12, 34], fill=(200, 60, 50))
            draw.text((PANEL - 88, 10), "PUSH", font=body, fill=(255, 245, 240))
        draw.text((12, PANEL + 30),
                  f"push {PUSH.mm*1000:.0f} mm / {PUSH.tilt_deg:.1f} deg every "
                  f"{PUSH.period_s:.1f} s   IK re-solved every step",
                  font=small, fill=(220, 200, 150))
        frames.append(canvas)

    result = run_episode(env, solver, seed=0, target="cube_red", on_frame=on_frame)
    renderer.close()
    env.close()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUT, save_all=True, append_images=frames[1:],
                   duration=50, loop=0, optimize=True)
    print(f"{result['outcome']}  peak {peaks['value']:.1f} mm  frames={len(frames)}  "
          f"{OUT.stat().st_size / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
