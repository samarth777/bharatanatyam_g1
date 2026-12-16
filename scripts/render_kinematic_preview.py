#!/usr/bin/env python3
"""Headless offscreen EGL MuJoCo renderer for kinematic reference (or policy rollout) trajectories."""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np


def render_qpos_video(
    xml_path: str,
    qpos_seq: np.ndarray,
    out_mp4: str,
    fps: float = 50.0,
    width: int = 960,
    height: int = 1080,
    azimuth: float = 155.0,
    elevation: float = -12.0,
    distance: float = 2.75,
    lookat_z: float = 0.78,
):
    m = mujoco.MjModel.from_xml_path(xml_path)
    # Ensure offscreen framebuffer is large enough for 1080p
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    d = mujoco.MjData(m)

    renderer = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance

    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)

    # Smooth tracking camera anchored gently to pelvis XY
    pelvis_xy = qpos_seq[:, :2]
    cam_xy_mean = np.median(pelvis_xy, axis=0)

    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        out_mp4,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=16,
        ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "18"],
    )

    for i, q in enumerate(qpos_seq):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        # Gentle 30% follow on XY around median center so dance stays framed cleanly like a static studio camera
        target_xy = 0.7 * cam_xy_mean + 0.3 * q[:2]
        cam.lookat[:] = [target_xy[0], target_xy[1], lookat_z]
        renderer.update_scene(d, camera=cam, scene_option=opt)
        rgb = renderer.render()
        writer.append_data(rgb)
        if (i + 1) % 250 == 0 or (i + 1) == len(qpos_seq):
            print(f"[Render] {i + 1}/{len(qpos_seq)} frames -> {out_mp4}")

    writer.close()
    renderer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=str, required=True)
    parser.add_argument("--xml", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--azimuth", type=float, default=160.0)
    parser.add_argument("--elevation", type=float, default=-10.0)
    parser.add_argument("--distance", type=float, default=2.7)
    args = parser.parse_args()

    z = np.load(args.npz)
    qpos = z["qpos"]
    fps = float(z["fps"])
    render_qpos_video(
        xml_path=args.xml,
        qpos_seq=qpos,
        out_mp4=args.out,
        fps=fps,
        width=args.width,
        height=args.height,
        azimuth=args.azimuth,
        elevation=args.elevation,
        distance=args.distance,
    )


if __name__ == "__main__":
    main()
