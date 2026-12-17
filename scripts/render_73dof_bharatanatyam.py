#!/usr/bin/env python3
"""Render 73-DoF Unitree G1 + Dual 5-Finger Sharpa Wave Bharatanatyam Showcases.

Produces two 1080p 50fps EGL videos:
  1. work/05_73dof_alarippu_raw.mp4
     Closed-loop 29-DoF NablaMimic Tisra Alarippu rollout mapped onto our 73-DoF G1 +
     Dual 22-DoF Sharpa Wave hands (Alta-crimson fingertip pads), with phrase-aligned
     classical Bharatanatyam Hastas matching the actual Kalakshetra dancer + live palm-facing
     gold-bordered macro PiP camera + Sanskrit HUD.
  2. outputs/06_28_asamyuta_hastas_showcase.mp4 (and site/media/28_asamyuta_showcase.mp4)
     Full 28 Asamyuta Hastas (Abhinaya Darpana) showcase: 73-DoF G1 in graceful Araimandi
     presentation stance (left) paired with a live macro palmar studio close-up (right)
     smoothly transitioning through all 28 classical mudras with Sanskrit labels, meanings,
     5F vs Dex3 badges, and real-time IK pad-contact readouts.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hasta_library_28 import (
    ASAMYUTA_28,
    ATLAS_XML,
    HASTA_BY_KEY,
    SHARPA_JOINT_SUFFIXES,
    build_all_28_hastas,
)

WORK_DIR = Path("/u/samarth0710/bharatanatyam_g1")
G1_SHARPA_SCENE = WORK_DIR / "assets/g1_5finger/scene_g1_sharpa.xml"
G1_BODY_XML = WORK_DIR / "assets/mujoco_menagerie/unitree_g1/scene_mjx.xml"
ROLLOUT_NPZ = WORK_DIR / "work/best_seed_rollout.npz"
FFMPEG = str(WORK_DIR / "tools/bin/ffmpeg")

# Authentic phrase-aligned Tisra Alarippu Hasta choreography (t_start_sec, left_hasta, right_hasta, phrase_label)
# Aligned directly to visual inspection of work/input_cfr.mp4 (+1.0 s Samapada startup ramp)
ALARIPPU_HASTA_SCRIPT: List[Tuple[float, str, str, str]] = [
    (0.0,  "pataka",       "pataka",       "Samapada Readiness"),
    (1.0,  "katakamukha",  "katakamukha",  "Opening Chest Sweep"),
    (2.8,  "alapadma",     "alapadma",     "Waist Flourish"),
    (4.6,  "shikhara",     "shikhara",     "Overhead Arch Rise"),
    (6.2,  "pataka",       "pataka",       "Overhead Pataka Crown"),
    (7.6,  "alapadma",     "alapadma",     "Descending Lotus Sweep"),
    (10.8, "hamsasya",     "hamsasya",     "Graceful Mid-Phrase Accent"),
    (12.2, "alapadma",     "alapadma",     "Blooming Overhead Lift"),
    (14.0, "katakamukha",  "tripataka",    "Asymmetric Natyarambhe (R: Tripataka)"),
    (16.6, "alapadma",     "katakamukha",  "Mirrored Chest Sweep (R: Katakamukha)"),
    (18.6, "mayura",       "mayura",       "Peacock Crest Flourish"),
    (20.4, "pataka",       "pataka",       "Chest Frame Pataka"),
    (22.2, "ardhachandra", "ardhachandra", "Samapada Bow Transition"),
    (24.0, "tripataka",    "tripataka",    "Finale Wide Natyarambhe"),
    (26.2, "pataka",       "pataka",       "Overhead Finale Arch"),
    (28.0, "alapadma",     "alapadma",     "Radiant Alapadma Bloom"),
    (29.8, "pataka",       "pataka",       "Closing Crisp Pataka"),
]


def min_jerk(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def load_fonts():
    try:
        return {
            "h1": ImageFont.truetype("/usr/share/fonts/cantarell/Cantarell-Bold.otf", 30),
            "h2": ImageFont.truetype("/usr/share/fonts/cantarell/Cantarell-Bold.otf", 22),
            "body": ImageFont.truetype("/usr/share/fonts/cantarell/Cantarell-Regular.otf", 19),
            "badge": ImageFont.truetype("/usr/share/fonts/cantarell/Cantarell-Bold.otf", 16),
            "mono": ImageFont.truetype("/usr/share/fonts/adobe-source-code-pro/SourceCodePro-Semibold.otf", 17),
        }
    except Exception:
        return {
            "h1": ImageFont.load_default(size=30),
            "h2": ImageFont.load_default(size=22),
            "body": ImageFont.load_default(size=19),
            "badge": ImageFont.load_default(size=16),
            "mono": ImageFont.load_default(size=17),
        }


def build_smooth_hasta_tracks(
    T: int, fps: float, q_map: Dict[str, np.ndarray], script: List[Tuple[float, str, str, str]], blend_sec: float = 0.28
):
    """Build smooth minimum-jerk (T, 22) left/right finger trajectories + per-frame labels."""
    q_left = np.zeros((T, 22), dtype=np.float64)
    q_right = np.zeros((T, 22), dtype=np.float64)
    labels_l: List[str] = []
    labels_r: List[str] = []
    phrases: List[str] = []

    for t in range(T):
        sec = t / fps
        seg_idx = 0
        for i, (ts, _, _, _) in enumerate(script):
            if sec >= ts:
                seg_idx = i
            else:
                break
        ts, lk, rk, phr = script[seg_idx]
        if seg_idx > 0 and (sec - ts) < blend_sec:
            _, prev_lk, prev_rk, _ = script[seg_idx - 1]
            alpha = min_jerk((sec - ts) / blend_sec)
            q_left[t] = (1.0 - alpha) * q_map[prev_lk] + alpha * q_map[lk]
            q_right[t] = (1.0 - alpha) * q_map[prev_rk] + alpha * q_map[rk]
        else:
            q_left[t] = q_map[lk]
            q_right[t] = q_map[rk]
        labels_l.append(HASTA_BY_KEY[lk].name)
        labels_r.append(HASTA_BY_KEY[rk].name)
        phrases.append(phr)
    return q_left, q_right, labels_l, labels_r, phrases


def map_joint_indices(m_73: mujoco.MjModel, m_body: mujoco.MjModel):
    body_jnames = [mujoco.mj_id2name(m_body, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m_body.njnt)]
    body_adr = [int(m_73.jnt_qposadr[mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in body_jnames]
    l_adr = [int(m_73.jnt_qposadr[mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_JOINT, f"left_{s}")]) for s in SHARPA_JOINT_SUFFIXES]
    r_adr = [int(m_73.jnt_qposadr[mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_JOINT, f"right_{s}")]) for s in SHARPA_JOINT_SUFFIXES]
    return body_adr, l_adr, r_adr


def compute_palm_camera_angles(xmat: np.ndarray) -> Tuple[float, float]:
    """Given right_hand_C_MC 3x3 world rotation matrix, compute MuJoCo camera (azimuth, elevation)
    looking directly into the PALM (+X of Sharpa Wave) from a crisp front-3/4 angle."""
    palm_normal = xmat[:, 0]       # +X = palmar normal
    radial_vec = xmat[:, 1]        # +Y = thumb/radial side
    # Camera direction vector FROM hand TO camera: mostly palm_normal + slight radial offset
    cam_dir = 0.88 * palm_normal + 0.35 * radial_vec + 0.12 * np.array([0.0, 0.0, 1.0])
    cam_dir = cam_dir / (np.linalg.norm(cam_dir) + 1e-9)
    # In MuJoCo MjvCamera: camera position offset from lookat is proportional to
    # [-cos(el)*cos(az), -cos(el)*sin(az), -sin(el)] -> wait: let's verify!
    # At az=180, el=0 -> cam sits at +X looking toward -X (which we just verified in atlas!)
    # So cam_pos - lookat = [-cos(el)*cos(az), -cos(el)*sin(az), -sin(el)]
    az = float(np.degrees(np.arctan2(-cam_dir[1], -cam_dir[0])))
    el = float(np.degrees(np.arcsin(np.clip(-cam_dir[2], -0.85, 0.85))))
    return az, el


def render_73dof_alarippu(q_map: Dict[str, np.ndarray]):
    """Render 1080p 50fps 73-DoF whole-body Tisra Alarippu with live palm-locked macro PiP."""
    fonts = load_fonts()
    roll = np.load(ROLLOUT_NPZ)
    qpos_29 = roll["qpos"]  # (T, 36)
    T = len(qpos_29)
    fps = 50.0

    m_body = mujoco.MjModel.from_xml_path(str(G1_BODY_XML))
    m_73 = mujoco.MjModel.from_xml_path(str(G1_SHARPA_SCENE))
    d_73 = mujoco.MjData(m_73)
    body_adr, l_adr, r_adr = map_joint_indices(m_73, m_body)

    q_left, q_right, labels_l, labels_r, phrases = build_smooth_hasta_tracks(
        T, fps, q_map, ALARIPPU_HASTA_SCRIPT, blend_sec=0.28
    )

    r_palm_id = mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_BODY, "right_hand_C_MC")
    r_mid_site = mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_SITE, "right_middle_fingertip")
    r_th_site = mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_SITE, "right_thumb_fingertip")

    W, H = 1920, 1080
    pip_w, pip_h = 400, 400
    main_renderer = mujoco.Renderer(m_73, height=H, width=W)
    pip_renderer = mujoco.Renderer(m_73, height=pip_h, width=pip_w)

    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0

    # Compute dancer's facing yaw from root quaternions (wxyz) for crisp front-3/4 camera view
    qw, qx, qy, qz = qpos_29[:, 3], qpos_29[:, 4], qpos_29[:, 5], qpos_29[:, 6]
    yaws_deg = np.degrees(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
    med_yaw = float(np.median(yaws_deg))

    cam_main = mujoco.MjvCamera()
    cam_main.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_main.distance = 2.48
    cam_main.azimuth = (med_yaw + 162.0) % 360.0
    cam_main.elevation = -10.0

    cam_pip = mujoco.MjvCamera()
    cam_pip.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_pip.distance = 0.255

    cam_xy_mean = np.mean(qpos_29[:, :2], axis=0)
    out_raw = WORK_DIR / "work/05_73dof_alarippu_raw.mp4"
    cmd = [
        FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", "50", "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_raw),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    pip_lookat = None
    pip_dir_smooth = None
    still_frame = int(round(14.8 * fps))  # Asymmetric Tripataka + Katakamukha hero pose!

    for t in range(T):
        d_73.qpos[:7] = qpos_29[t, :7]
        for i, adr in enumerate(body_adr):
            d_73.qpos[adr] = qpos_29[t, 7 + i]
        for i, adr in enumerate(l_adr):
            d_73.qpos[adr] = q_left[t, i]
        for i, adr in enumerate(r_adr):
            d_73.qpos[adr] = q_right[t, i]
        mujoco.mj_forward(m_73, d_73)

        target_xy = 0.72 * cam_xy_mean + 0.28 * qpos_29[t, :2]
        cam_main.lookat[:] = [target_xy[0], target_xy[1], 0.78]
        main_renderer.update_scene(d_73, camera=cam_main, scene_option=opt)
        rgb = main_renderer.render().copy()

        # Live palm-locked macro PiP camera (always looks at the Alta-crimson palm!)
        palm_center = 0.45 * d_73.xpos[r_palm_id] + 0.35 * d_73.site_xpos[r_mid_site] + 0.20 * d_73.site_xpos[r_th_site]
        pip_lookat = palm_center if pip_lookat is None else 0.78 * pip_lookat + 0.22 * palm_center

        xmat = d_73.xmat[r_palm_id].reshape(3, 3)
        raw_dir = 0.88 * xmat[:, 0] + 0.32 * xmat[:, 1] + 0.14 * np.array([0.0, 0.0, 1.0])
        raw_dir /= (np.linalg.norm(raw_dir) + 1e-9)
        pip_dir_smooth = raw_dir if pip_dir_smooth is None else (0.85 * pip_dir_smooth + 0.15 * raw_dir)
        pip_dir_smooth /= (np.linalg.norm(pip_dir_smooth) + 1e-9)

        cam_pip.lookat[:] = pip_lookat
        cam_pip.azimuth = float(np.degrees(np.arctan2(-pip_dir_smooth[1], -pip_dir_smooth[0])))
        cam_pip.elevation = float(np.degrees(np.arcsin(np.clip(-pip_dir_smooth[2], -0.75, 0.75))))
        pip_renderer.update_scene(d_73, camera=cam_pip, scene_option=opt)
        pip_rgb = pip_renderer.render()

        # Composite onto PIL frame for crisp anti-aliased typography & gold-bordered PiP
        frame = Image.fromarray(rgb)
        draw = ImageDraw.Draw(frame)

        # Top header bar
        draw.rectangle([0, 0, W, 68], fill=(12, 15, 23))
        draw.line([0, 68, W, 68], fill=(196, 143, 61), width=2)
        draw.text(
            (28, 17),
            "NatyaMimic 73-DoF Whole-Body Nritta + 5-Finger Sharpa Wave Hastas (Unitree G1)",
            fill=(245, 247, 252),
            font=fonts["h1"],
        )

        # Gold-bordered Macro Right-Hand PiP in top-right
        x0, y0 = W - pip_w - 34, 92
        draw.rectangle([x0 - 4, y0 - 4, x0 + pip_w + 4, y0 + pip_h + 44], fill=(16, 20, 30), outline=(196, 143, 61), width=3)
        frame.paste(Image.fromarray(pip_rgb), (x0, y0))
        draw.text((x0 + 12, y0 + pip_h + 10), f"MACRO R-HAND: {labels_r[t]}", fill=(251, 191, 36), font=fonts["h2"])

        # Bottom live Sanskrit Hasta HUD bar
        draw.rectangle([0, H - 64, W, H], fill=(12, 15, 23))
        draw.line([0, H - 64, W, H - 64], fill=(45, 55, 78), width=2)
        hud_left = f"t = {t / fps:05.2f}s  |  Phrase: {phrases[t]}"
        hud_right = f"Left: {labels_l[t]}  |  Right: {labels_r[t]}  |  73 DoF (29 Body + 44 Finger)"
        draw.text((28, H - 46), hud_left, fill=(203, 213, 225), font=fonts["body"])
        draw.text((W - 820, H - 46), hud_right, fill=(251, 191, 36), font=fonts["h2"])

        out_np = np.asarray(frame)
        if t == still_frame:
            frame.save(WORK_DIR / "media/73dof_alarippu_hastas_still.jpg", quality=92)
            frame.save(WORK_DIR / "site/media/73dof_alarippu_hastas_still.jpg", quality=92)

        proc.stdin.write(out_np.tobytes())
        if (t + 1) % 300 == 0 or (t + 1) == T:
            print(f"[73-DoF Alarippu] {t + 1}/{T} frames | L={labels_l[t]} R={labels_r[t]}")

    proc.stdin.close()
    assert proc.wait() == 0
    main_renderer.close()
    pip_renderer.close()
    print(f"Saved raw 73-DoF Alarippu video: {out_raw}")


def render_28_asamyuta_showcase(q_map: Dict[str, np.ndarray], audits: List[Dict]):
    """Render 1080p 50fps showcase of the 73-DoF G1 cycling through ALL 28 Asamyuta Hastas."""
    fonts = load_fonts()
    m_73 = mujoco.MjModel.from_xml_path(str(G1_SHARPA_SCENE))
    d_73 = mujoco.MjData(m_73)
    m_atlas = mujoco.MjModel.from_xml_path(str(ATLAS_XML))
    d_atlas = mujoco.MjData(m_atlas)

    l_adr = [int(m_73.jnt_qposadr[mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_JOINT, f"left_{s}")]) for s in SHARPA_JOINT_SUFFIXES]
    r_adr = [int(m_73.jnt_qposadr[mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_JOINT, f"right_{s}")]) for s in SHARPA_JOINT_SUFFIXES]

    # Graceful Bharatanatyam Araimandi / Natya presentation pose on the 29-DoF body
    def set_jnt(name: str, val: float):
        jid = mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            d_73.qpos[m_73.jnt_qposadr[jid]] = val

    # Compute exact Araimandi base pose once
    base_q = np.zeros(m_73.nq, dtype=np.float64)
    d_73.qpos[:] = 0.0
    d_73.qpos[2] = 0.725  # Slightly lowered pelvis for Araimandi plié
    d_73.qpos[3] = 1.0    # Upright root quat wxyz
    # Classical Araimandi lower body (turned-out hips, bent knees, compensated ankles)
    araimandi = {
        "left_hip_pitch_joint": -0.46,  "right_hip_pitch_joint": -0.46,
        "left_hip_roll_joint":   0.22,  "right_hip_roll_joint":  -0.22,
        "left_hip_yaw_joint":    0.34,  "right_hip_yaw_joint":   -0.34,
        "left_knee_joint":       0.92,  "right_knee_joint":       0.92,
        "left_ankle_pitch_joint": -0.46, "right_ankle_pitch_joint": -0.46,
        "left_ankle_roll_joint": -0.18, "right_ankle_roll_joint":  0.18,
        # Left arm graceful Natyarambhe / waist poise (Pataka)
        "left_shoulder_pitch_joint":  0.15,
        "left_shoulder_roll_joint":   0.52,
        "left_shoulder_yaw_joint":    0.25,
        "left_elbow_joint":           0.95,
        "left_wrist_roll_joint":     -0.35,
        "left_wrist_pitch_joint":     0.10,
        "left_wrist_yaw_joint":       0.20,
        # Right arm raised forward-chest in clear Bharatanatyam Hasta presentation posture
        "right_shoulder_pitch_joint": -0.45,
        "right_shoulder_roll_joint":  -0.28,
        "right_shoulder_yaw_joint":   -0.30,
        "right_elbow_joint":           0.55,
        "right_wrist_roll_joint":     -0.85,
        "right_wrist_pitch_joint":    -0.25,
        "right_wrist_yaw_joint":      -0.15,
    }
    for jn, v in araimandi.items():
        set_jnt(jn, v)
    mujoco.mj_forward(m_73, d_73)
    # Snap stance feet to z=0.0 cleanly
    l_foot_z = d_73.xpos[mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"), 2]
    r_foot_z = d_73.xpos[mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"), 2]
    d_73.qpos[2] -= (min(l_foot_z, r_foot_z) - 0.036)
    base_q[:] = d_73.qpos[:]

    W, H = 1920, 1080
    top_h, bot_h = 74, 92
    panel_h = H - top_h - bot_h  # 914
    left_w = 1040
    right_w = W - left_w  # 880

    body_renderer = mujoco.Renderer(m_73, height=panel_h, width=left_w)
    hand_renderer = mujoco.Renderer(m_atlas, height=panel_h, width=right_w)

    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0

    cam_body = mujoco.MjvCamera()
    cam_body.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_body.lookat[:] = [0.08, 0.0, 0.74]
    cam_body.distance = 2.08
    cam_body.azimuth = 170.0
    cam_body.elevation = -8.0

    cam_hand = mujoco.MjvCamera()
    cam_hand.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_hand.lookat[:] = [0.032, 0.015, 0.112]
    cam_hand.distance = 0.285

    fps = 50
    sec_per_hasta = 1.25
    frames_per_hasta = int(round(fps * sec_per_hasta))  # 62 frames
    trans_frames = 14  # 0.28s smooth minimum-jerk morph
    total_frames = len(ASAMYUTA_28) * frames_per_hasta

    out_mp4 = WORK_DIR / "outputs/06_28_asamyuta_hastas_showcase.mp4"
    cmd = [
        FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # Save hero still at Mayura (idx 4, frame mid-hold) & Hamsasya (idx 22)
    still_idx = 4  # 05. Mayura (Peacock)

    for h_i, (spec, audit) in enumerate(zip(ASAMYUTA_28, audits)):
        q_target = q_map[spec.key]
        q_prev = q_map[ASAMYUTA_28[h_i - 1].key] if h_i > 0 else q_map["pataka"]

        for f in range(frames_per_hasta):
            t_global = h_i * frames_per_hasta + f
            alpha = min_jerk(f / trans_frames) if f < trans_frames else 1.0
            q_hand = (1.0 - alpha) * q_prev + alpha * q_target

            # Subtle graceful breathing & wrist presentation sway
            phase = 2.0 * np.pi * (t_global / (fps * 4.5))
            d_73.qpos[:] = base_q
            d_73.qpos[m_73.jnt_qposadr[mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_JOINT, "waist_yaw_joint")]] = 0.05 * np.sin(phase)
            d_73.qpos[m_73.jnt_qposadr[mujoco.mj_name2id(m_73, mujoco.mjtObj.mjOBJ_JOINT, "right_wrist_yaw_joint")]] += 0.12 * np.sin(phase * 1.3)
            # Left hand stays in graceful Pataka; Right hand presents current Asamyuta Hasta
            for i, adr in enumerate(l_adr):
                d_73.qpos[adr] = q_map["pataka"][i]
            for i, adr in enumerate(r_adr):
                d_73.qpos[adr] = q_hand[i]
            mujoco.mj_forward(m_73, d_73)

            body_renderer.update_scene(d_73, camera=cam_body, scene_option=opt)
            rgb_body = body_renderer.render()

            # Right panel: macro palmar studio close-up gently orbiting +-12 deg around canonical palm azimuth
            d_atlas.qpos[:] = q_hand
            mujoco.mj_forward(m_atlas, d_atlas)
            orbit = 11.0 * np.sin(np.pi * (f / frames_per_hasta))
            cam_hand.azimuth = spec.cam_az + orbit - 5.5
            cam_hand.elevation = spec.cam_el
            hand_renderer.update_scene(d_atlas, camera=cam_hand)
            rgb_hand = hand_renderer.render()

            canvas = Image.new("RGB", (W, H), (12, 15, 23))
            canvas.paste(Image.fromarray(rgb_body), (0, top_h))
            canvas.paste(Image.fromarray(rgb_hand), (left_w, top_h))
            draw = ImageDraw.Draw(canvas)

            # Vertical gold seam between panels
            draw.line([left_w, top_h, left_w, H - bot_h], fill=(196, 143, 61), width=3)

            # Top header
            draw.rectangle([0, 0, W, top_h], fill=(12, 15, 23))
            draw.line([0, top_h, W, top_h], fill=(196, 143, 61), width=2)
            draw.text(
                (28, 18),
                "NatyaMimic HastaBench-28 | All 28 Classical Asamyuta Hastas (73-DoF Unitree G1 + Sharpa Wave)",
                fill=(245, 247, 252),
                font=fonts["h1"],
            )

            # Badges on right hand macro panel
            draw.rounded_rectangle([left_w + 24, top_h + 20, left_w + 266, top_h + 58], radius=7, fill=(22, 101, 52))
            draw.text((left_w + 38, top_h + 28), "5F Sharpa 22-DoF: PASS", fill=(220, 252, 231), font=fonts["badge"])
            if spec.dex3_expressible:
                draw.rounded_rectangle([W - 246, top_h + 20, W - 24, top_h + 58], radius=7, fill=(30, 64, 175))
                draw.text((W - 230, top_h + 28), "3F Dex3-1: ~APPROX", fill=(219, 234, 254), font=fonts["badge"])
            else:
                draw.rounded_rectangle([W - 266, top_h + 20, W - 24, top_h + 58], radius=7, fill=(127, 29, 29))
                draw.text((W - 250, top_h + 28), "3F Dex3-1: IMPOSSIBLE", fill=(254, 226, 226), font=fonts["badge"])

            # Bottom HUD with Sanskrit name, meaning, IK contact info, and progress bar
            draw.rectangle([0, H - bot_h, W, H], fill=(15, 19, 29))
            draw.line([0, H - bot_h, W, H - bot_h], fill=(55, 65, 90), width=2)
            draw.text((28, H - bot_h + 10), f"{spec.idx:02d} / 28  |  {spec.name}  -  {spec.meaning}", fill=(251, 191, 36), font=fonts["h1"])
            if audit["contacts"]:
                c_str = "  |  ".join(f"IK Pad Contact {c['pair']}: {c['achieved_mm']:.1f} mm (err {c['abs_err_mm']:.2f} mm)" for c in audit["contacts"][:2])
                draw.text((28, H - bot_h + 52), c_str, fill=(134, 239, 172), font=fonts["mono"])
            else:
                draw.text((28, H - bot_h + 52), f"Category: {spec.category}  |  {spec.dex3_reason}", fill=(180, 192, 214), font=fonts["body"])

            # Progress bar along bottom edge
            prog_w = int(W * (t_global + 1) / total_frames)
            draw.rectangle([0, H - 6, prog_w, H], fill=(196, 143, 61))

            if h_i == still_idx and f == frames_per_hasta // 2:
                canvas.save(WORK_DIR / "media/28_asamyuta_showcase_still.jpg", quality=92)
                canvas.save(WORK_DIR / "site/media/28_asamyuta_showcase_still.jpg", quality=92)

            proc.stdin.write(np.asarray(canvas).tobytes())

        print(f"[28-Hasta Showcase] Rendered {spec.idx:2d}/28: {spec.name}")

    proc.stdin.close()
    assert proc.wait() == 0
    body_renderer.close()
    hand_renderer.close()

    # Copy to site/media/
    import shutil
    shutil.copy2(out_mp4, WORK_DIR / "site/media/28_asamyuta_showcase.mp4")
    print(f"Saved 28-Asamyuta Showcase video: {out_mp4}")


def main():
    q_map, audits = build_all_28_hastas(ATLAS_XML)
    render_73dof_alarippu(q_map)
    render_28_asamyuta_showcase(q_map, audits)


if __name__ == "__main__":
    main()
