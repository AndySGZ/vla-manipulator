"""Render any disturbance mode while the expert performs the pick."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .env import make_env
from .expert import BaseAwareSolver, run_episode
from .motion import BaseMotion, Circle, Heave, Push, Still, Sway

PANEL = 480


def _font(size):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_motion(args) -> BaseMotion:
    common = {"xy": args.xy_mm / 1000.0, "tilt_deg": args.tilt_deg,
              "yaw_deg": args.yaw_deg}
    if args.motion == "still":
        return Still(**common)
    if args.motion == "sway":
        return Sway(amplitude_mm=args.sway_mm, hz=args.sway_hz,
                    tilt_deg=args.tilt_deg)
    if args.motion == "heave":
        return Heave(amplitude_mm=args.heave_mm, hz=args.heave_hz)
    if args.motion == "push":
        return Push(mm=args.push_mm, tilt_deg=args.tilt_deg,
                    period_s=args.push_period_s,
                    duration_s=args.push_duration_s)
    return Circle(radius_mm=args.circle_radius_mm,
                  period_s=args.circle_period_s,
                  tilt_deg=args.tilt_deg,
                  yaw_follow=args.circle_yaw_follow)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", choices=["still", "sway", "push", "circle", "heave"],
                        default="circle")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--xy-mm", type=float, default=0.0)
    parser.add_argument("--tilt-deg", type=float, default=0.0)
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    parser.add_argument("--sway-mm", type=float, default=12.0)
    parser.add_argument("--sway-hz", type=float, default=0.5)
    parser.add_argument("--heave-mm", type=float, default=15.0)
    parser.add_argument("--heave-hz", type=float, default=0.5)
    parser.add_argument("--push-mm", type=float, default=20.0)
    parser.add_argument("--push-period-s", type=float, default=2.5)
    parser.add_argument("--push-duration-s", type=float, default=0.25)
    parser.add_argument("--circle-radius-mm", type=float, default=20.0)
    parser.add_argument("--circle-period-s", type=float, default=4.0)
    parser.add_argument("--circle-yaw-follow", action="store_true")
    args = parser.parse_args()

    motion = build_motion(args)
    out = args.out or Path(__file__).resolve().parents[1] / "out" / f"{args.motion}_demo.gif"

    env = make_env(motion=motion)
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
        renderer.update_scene(env.data, camera=camera)
        image = Image.fromarray(np.asarray(renderer.render()).copy())
        canvas = Image.new("RGB", (PANEL, PANEL + 52), (10, 16, 22))
        canvas.paste(image, (0, 52))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 5), f"pick under base motion: {motion.name}", font=title,
                  fill=(235, 240, 245))
        draw.text((12, 28), f"t={env.data.time:5.2f}s   base offset {offset:4.1f} mm"
                            f"   peak {peaks['value']:4.1f} mm", font=body,
                  fill=(140, 195, 255))
        draw.text((12, PANEL + 30), motion.describe() + "   IK re-solved every step",
                  font=small, fill=(220, 200, 150))
        frames.append(canvas)

    result = run_episode(env, solver, seed=args.seed, target="cube_red",
                         on_frame=on_frame)
    renderer.close()
    env.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=50, loop=0, optimize=True)
    print(f"{result['outcome']}  peak {peaks['value']:.1f} mm  frames={len(frames)}  "
          f"{out.stat().st_size / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
