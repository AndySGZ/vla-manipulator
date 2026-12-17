"""Six-panel GIF of the desk pick-and-place expert under each disturbance mode."""

from __future__ import annotations

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

from .base_aware import BaseAwareSolver

from .env import make_env
from .expert import run_episode_dynamic
from .motion import BaseMotion, Circle, Heave, Push, Still, Sway

W, H = 360, 270
COLS = 3
DURATION_MS = 50
OUT = "out/desk_modes_demo.gif"

MODES = (
    ("none", BaseMotion()),
    ("still  20 mm / 4 deg", Still(xy=0.02, tilt_deg=4.0, yaw_deg=6.0)),
    ("sway  12 mm @ 0.5 Hz", Sway(amplitude_mm=12.0, hz=0.5, tilt_deg=2.0)),
    ("push  20 mm every 3.5 s", Push(mm=20.0, tilt_deg=2.5,
                                    period_s=3.5, duration_s=0.25)),
    ("circle  r=20 mm, T=4 s", Circle(radius_mm=20.0, period_s=4.0)),
    ("heave 15 mm @ 0.5 Hz", Heave(amplitude_mm=15.0, hz=0.5)),
)


def _font(size):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    font, small = _font(16), _font(13)
    rows = (len(MODES) + COLS - 1) // COLS
    header, label_h = 54, 24
    canvas_w = COLS * W
    canvas_h = header + rows * (H + label_h * 2)

    per_mode = []
    for label, motion in MODES:
        env = make_env(motion=motion)
        env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, W)
        env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, H)
        solver = BaseAwareSolver(env.model, env)
        renderer = mujoco.Renderer(env.model, H, W)
        frames = []

        def on_frame(action, observation, info, env=env, renderer=renderer, frames=frames):
            renderer.update_scene(env.data, camera="global_camera")
            image = Image.fromarray(np.asarray(renderer.render()).copy())
            offset = float(np.linalg.norm(env.data.qpos[:3] - env._nominal)) * 1000.0
            tilt = float(np.degrees(np.arccos(np.clip(
                env.data.xmat[env._base_id].reshape(3, 3)[2, 2], -1.0, 1.0))))
            frames.append((image, offset, tilt))

        result = run_episode_dynamic(env, solver, seed=0, target="cube_red",
                             on_frame=on_frame)
        renderer.close()
        env.close()
        per_mode.append({"label": label, "result": result, "frames": frames})
        print(f"{label:28s} {result['outcome']:10s} frames={len(frames)}")

    frame_count = max(len(entry["frames"]) for entry in per_mode)
    output = []
    for index in range(frame_count):
        canvas = Image.new("RGB", (canvas_w, canvas_h), (10, 16, 22))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 6), "SO101 pick-and-place expert under different base disturbances",
                  font=font, fill=(235, 240, 245))
        draw.text((12, 28), "same seed / same task / only the base motion differs",
                  font=small, fill=(140, 195, 255))
        for col, entry in enumerate(per_mode):
            row, cx = divmod(col, COLS)
            x = cx * W
            y = header + row * (H + label_h * 2)
            frames = entry["frames"]
            image, offset, tilt = frames[min(index, len(frames) - 1)]
            draw.rectangle([x, y, x + W, y + label_h], fill=(24, 32, 42))
            canvas.paste(image, (x, y + label_h))
            draw.text((x + 6, y + 4), entry["label"], font=small,
                      fill=(255, 235, 180))
            draw.text((x + 6, y + label_h + H + 3),
                      f"offset {offset:4.1f} mm   tilt {tilt:4.2f} deg   "
                      f"{entry['result']['outcome']}",
                      font=small, fill=(160, 220, 160))
        output.append(canvas)

    output[0].save(OUT, save_all=True, append_images=output[1:],
                   duration=DURATION_MS, loop=0, optimize=True)
    print(f"wrote {OUT} ({len(output)} frames)")


if __name__ == "__main__":
    main()
