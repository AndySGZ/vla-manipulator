"""Record a pick while the base sways under the arm."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .env import make_env
from .motion import Sway
from .expert import BaseAwareSolver, run_episode

PANEL = 480
OUT = Path(__file__).resolve().parents[1] / "out" / "shaky_demo.gif"
SWAY = 0.012
SWAY_HZ = 0.5
SWAY_TILT = 2.0


def _font(size):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    env = make_env(motion=Sway(amplitude_mm=SWAY * 1000.0, hz=SWAY_HZ,
                               tilt_deg=SWAY_TILT))
    env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, PANEL)
    env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, PANEL)
    solver = BaseAwareSolver(env.model, env)
    renderer = mujoco.Renderer(env.model, PANEL, PANEL)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat = np.array([0.22, 0.0, 0.12])
    camera.azimuth, camera.elevation, camera.distance = 132, -22, 0.95

    title, body, small = _font(21), _font(16), _font(15)
    frames: list[Image.Image] = []
    nominal = np.asarray(env._nominal, dtype=float)

    def on_frame(action, observation, info):
        renderer.update_scene(env.data, camera=camera)
        image = Image.fromarray(np.asarray(renderer.render()).copy())
        canvas = Image.new("RGB", (PANEL, PANEL + 52), (10, 16, 22))
        canvas.paste(image, (0, 52))
        draw = ImageDraw.Draw(canvas)
        offset = float(np.linalg.norm(env.data.qpos[:3] - nominal)) * 1000.0
        tilt = float(np.degrees(np.arccos(np.clip(
            env.data.xmat[env._base_id].reshape(3, 3)[2, 2], -1.0, 1.0))))
        draw.text((12, 5), "pick while the base sways", font=title,
                  fill=(235, 240, 245))
        draw.text((12, 28), f"t={env.data.time:5.2f}s   base offset {offset:4.1f} mm"
                            f"   tilt {tilt:4.2f} deg", font=body,
                  fill=(140, 195, 255))
        draw.text((12, PANEL + 30),
                  f"sway {SWAY*1000:.0f} mm @ {SWAY_HZ:.1f} Hz, "
                  f"tilt {SWAY_TILT:.1f} deg   IK re-solved every step",
                  font=small, fill=(220, 200, 150))
        frames.append(canvas)

    result = run_episode(env, solver, seed=1, target="cube_red", on_frame=on_frame)
    renderer.close()
    env.close()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUT, save_all=True, append_images=frames[1:],
                   duration=50, loop=0, optimize=True)
    print(f"{result['outcome']}  frames={len(frames)}  "
          f"{OUT.stat().st_size / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
