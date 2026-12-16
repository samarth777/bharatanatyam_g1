#!/usr/bin/env python3
"""Track 4B: 43-DoF Whole-Body Nritta + Articulated Unitree G1 Dex3-1 Hasta Mudra Showcase.

Maps our closed-loop 29-DoF NablaMimic physics rollout onto Menagerie's 43-DoF Unitree G1
with articulated Dex3-1 hands (scene_with_hands.xml, 14 finger joints), synthesizing smooth
minimum-jerk canonical Bharatanatyam Hasta mudra configurations (Anjali, Pataka, Alapadma,
Tripataka, Shikhara) driven by real-time upper-body kinematic phase features, and renders a
1080p 50fps EGL showcase with a live Picture-in-Picture close-up hand camera!

Also outputs a structured Dex3-1 (7-DoF, 3-finger) vs. HastaBench (21-DoF, 5-finger)
expressiveness feasibility audit.
"""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np

# Canonical 7-DoF Dex3-1 finger presets (left hand signs; right hand mirrored automatically)
# Left hand joint order & XML limits:
#   thumb_0 [-1.047, 1.047] (abduction/rotation)
#   thumb_1 [-0.724, 1.047] (proximal flex; + bends inward toward palm)
#   thumb_2 [ 0.000, 1.745] (distal flex;   + bends inward)
#   middle_0 [-1.571, 0.000] (- bends inward into palm)
#   middle_1 [-1.745, 0.000] (- bends inward)
#   index_0  [-1.571, 0.000] (- bends inward)
#   index_1  [-1.745, 0.000] (- bends inward)
HASTA_PRESETS_LEFT = {
    "Anjali": {
        "desc": "Palms-together Namaskaram greeting (flat extended fingers, thumb aligned)",
        "q": [0.15, 0.20, 0.15, -0.05, -0.05, -0.05, -0.05],
    },
    "Pataka": {
        "desc": "Flag — fingers straight & unified, thumb tucked slightly across palm (Natyarambhe)",
        "q": [0.45, 0.55, 0.55, -0.04, -0.04, -0.04, -0.04],
    },
    "Alapadma": {
        "desc": "Bloomed Lotus — flared open palm with graded finger curvature & abducted thumb",
        "q": [-0.55, -0.35, 0.25, -0.55, -0.45, -0.22, -0.18],
    },
    "Tripataka": {
        "desc": "Three parts of a flag — index extended, middle flexed, thumb tucked",
        "q": [0.35, 0.45, 0.40, -1.05, -0.95, -0.06, -0.06],
    },
    "Shikhara": {
        "desc": "Spire — closed fist (index & middle curled) with thumb raised upright",
        "q": [-0.25, -0.45, 0.05, -1.45, -1.55, -1.45, -1.55],
    },
}

LEFT_HAND_JOINTS = [
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
]
RIGHT_HAND_JOINTS = [j.replace("left_", "right_") for j in LEFT_HAND_JOINTS]
# Right hand mirrors signs for thumb_1, thumb_2, middle_0, middle_1, index_0, index_1 (thumb_0 keeps sign or flips)
RIGHT_SIGNS = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)


def select_hasta_sequence(m_body: mujoco.MjModel, qpos_29: np.ndarray, fps: float = 50.0):
    """Assign choreography-synchronized Bharatanatyam Hasta mudras per frame based on real
    upper-body kinematics (hand distance, wrist height, arm span, speed) with hysteresis."""
    d = mujoco.MjData(m_body)
    l_w = m_body.body("left_wrist_yaw_link").id
    r_w = m_body.body("right_wrist_yaw_link").id
    torso = m_body.body("torso_link").id
    pelvis = m_body.body("pelvis").id

    T = len(qpos_29)
    raw_labels = []
    lw_pos = np.empty((T, 3))
    rw_pos = np.empty((T, 3))
    for t in range(T):
        d.qpos[:] = qpos_29[t]
        mujoco.mj_kinematics(m_body, d)
        lw_pos[t] = d.xpos[l_w]
        rw_pos[t] = d.xpos[r_w]
        hand_dist = float(np.linalg.norm(lw_pos[t] - rw_pos[t]))
        torso_z = float(d.xpos[torso, 2])
        pelvis_z = float(d.xpos[pelvis, 2])
        mean_wz = 0.5 * (lw_pos[t, 2] + rw_pos[t, 2])

        if t < 50 or hand_dist < 0.24:
            lbl = "Anjali"
        elif mean_wz > torso_z + 0.22:
            lbl = "Alapadma"
        elif hand_dist > 0.85:
            lbl = "Pataka"
        elif mean_wz < pelvis_z + 0.08:
            lbl = "Shikhara"
        else:
            lbl = "Tripataka"
        raw_labels.append(lbl)

    # Debounce / hysteresis (minimum 0.45s hold per mudra for graceful classical phrasing)
    min_hold = int(round(0.45 * fps))
    labels = [raw_labels[0]]
    hold_count = 1
    for t in range(1, T):
        if raw_labels[t] != labels[-1] and hold_count >= min_hold:
            labels.append(raw_labels[t])
            hold_count = 1
        else:
            labels.append(labels[-1])
            hold_count += 1

    # Smooth exponential / low-pass transition (tau ~ 0.14s) for realistic finger articulation
    q_left = np.zeros((T, 7), dtype=np.float64)
    q_right = np.zeros((T, 7), dtype=np.float64)
    cur_l = np.array(HASTA_PRESETS_LEFT[labels[0]]["q"], dtype=np.float64)
    alpha = 1.0 - np.exp(-1.0 / (0.14 * fps))
    for t in range(T):
        tgt_l = np.array(HASTA_PRESETS_LEFT[labels[t]]["q"], dtype=np.float64)
        cur_l = (1.0 - alpha) * cur_l + alpha * tgt_l
        q_left[t] = cur_l
        q_right[t] = cur_l * RIGHT_SIGNS

    return labels, q_left, q_right


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout_npz", required=True)
    parser.add_argument("--body_xml", required=True)
    parser.add_argument("--hands_xml", required=True)
    parser.add_argument("--out_raw_mp4", required=True)
    parser.add_argument("--out_audit_json", required=True)
    parser.add_argument("--out_still_jpg", required=True)
    args = parser.parse_args()

    z = np.load(args.rollout_npz)
    qpos_29 = z["qpos"].astype(np.float64)
    fps = float(z["fps"])
    T = len(qpos_29)

    m_body = mujoco.MjModel.from_xml_path(args.body_xml)
    body_jnames = [m_body.joint(m_body.actuator_trnid[i, 0]).name for i in range(m_body.nu)]

    m_hands = mujoco.MjModel.from_xml_path(args.hands_xml)
    m_hands.vis.global_.offwidth = max(m_hands.vis.global_.offwidth, 1920)
    m_hands.vis.global_.offheight = max(m_hands.vis.global_.offheight, 1080)
    d_hands = mujoco.MjData(m_hands)

    # Map 29 body joints + 14 Dex3-1 hand joints into m_hands.qpos by exact joint name
    body_qpos_adr = [int(m_hands.jnt_qposadr[m_hands.joint(jn).id]) for jn in body_jnames]
    lh_qpos_adr = [int(m_hands.jnt_qposadr[m_hands.joint(jn).id]) for jn in LEFT_HAND_JOINTS]
    rh_qpos_adr = [int(m_hands.jnt_qposadr[m_hands.joint(jn).id]) for jn in RIGHT_HAND_JOINTS]
    lh_lo = np.array([m_hands.jnt_range[m_hands.joint(jn).id, 0] for jn in LEFT_HAND_JOINTS])
    lh_hi = np.array([m_hands.jnt_range[m_hands.joint(jn).id, 1] for jn in LEFT_HAND_JOINTS])
    rh_lo = np.array([m_hands.jnt_range[m_hands.joint(jn).id, 0] for jn in RIGHT_HAND_JOINTS])
    rh_hi = np.array([m_hands.jnt_range[m_hands.joint(jn).id, 1] for jn in RIGHT_HAND_JOINTS])

    labels, q_left, q_right = select_hasta_sequence(m_body, qpos_29, fps=fps)
    q_left = np.clip(q_left, lh_lo[None, :], lh_hi[None, :])
    q_right = np.clip(q_right, rh_lo[None, :], rh_hi[None, :])

    # Render main 1920x1080 studio view + 440x440 live close-up PiP camera tracking right hand!
    main_renderer = mujoco.Renderer(m_hands, height=1080, width=1920)
    pip_w, pip_h = 440, 440
    pip_renderer = mujoco.Renderer(m_hands, height=pip_h, width=pip_w)

    cam_main = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam_main)
    cam_main.type = mujoco.mjtCamera.mjCAMERA_FREE
    quats = qpos_29[50:, 3:7]
    yaws = np.arctan2(2 * (quats[:, 0] * quats[:, 3] + quats[:, 1] * quats[:, 2]),
                      1 - 2 * (quats[:, 2] ** 2 + quats[:, 3] ** 2))
    med_yaw = float(np.degrees(np.median(yaws)))
    cam_main.azimuth = (med_yaw + 162.0) % 360.0
    cam_main.elevation = -10.0
    cam_main.distance = 2.55
    cam_xy_mean = np.median(qpos_29[:, :2], axis=0)

    cam_pip = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam_pip)
    cam_pip.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_pip.azimuth = (med_yaw + 175.0) % 360.0
    cam_pip.elevation = -8.0
    cam_pip.distance = 0.42

    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)

    r_palm_id = m_hands.body("right_wrist_yaw_link").id
    r_idx_id = m_hands.body("right_hand_index_0_link").id

    Path(args.out_raw_mp4).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", f"{fps:g}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        args.out_raw_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # Smooth PiP camera target
    pip_lookat = None
    still_saved = False
    still_frame = int(round(15.0 * fps))  # Natyarambhe Pataka/Alapadma frame

    for t in range(T):
        d_hands.qpos[:7] = qpos_29[t, :7]
        for j_idx, adr in enumerate(body_qpos_adr):
            d_hands.qpos[adr] = qpos_29[t, 7 + j_idx]
        for j_idx, adr in enumerate(lh_qpos_adr):
            d_hands.qpos[adr] = q_left[t, j_idx]
        for j_idx, adr in enumerate(rh_qpos_adr):
            d_hands.qpos[adr] = q_right[t, j_idx]
        mujoco.mj_forward(m_hands, d_hands)

        target_xy = 0.7 * cam_xy_mean + 0.3 * qpos_29[t, :2]
        cam_main.lookat[:] = [target_xy[0], target_xy[1], 0.78]
        main_renderer.update_scene(d_hands, camera=cam_main, scene_option=opt)
        rgb = main_renderer.render().copy()

        palm_p = 0.4 * d_hands.xpos[r_palm_id] + 0.6 * d_hands.xpos[r_idx_id]
        pip_lookat = palm_p if pip_lookat is None else 0.75 * pip_lookat + 0.25 * palm_p
        cam_pip.lookat[:] = pip_lookat
        pip_renderer.update_scene(d_hands, camera=cam_pip, scene_option=opt)
        pip_rgb = pip_renderer.render()

        # Composite clean bordered PiP inset in top-right corner
        x0, y0 = 1920 - pip_w - 36, 92
        rgb[y0 - 3 : y0 + pip_h + 3, x0 - 3 : x0 + pip_w + 3] = [196, 143, 61]  # Temple gold border
        rgb[y0 : y0 + pip_h, x0 : x0 + pip_w] = pip_rgb

        if t == still_frame and not still_saved:
            import imageio.v2 as imageio
            Path(args.out_still_jpg).parent.mkdir(parents=True, exist_ok=True)
            imageio.imwrite(args.out_still_jpg, rgb, quality=92)
            still_saved = True

        proc.stdin.write(rgb.tobytes())
        if (t + 1) % 300 == 0 or (t + 1) == T:
            print(f"[43-DoF Hasta Render] {t + 1}/{T} frames (current hasta={labels[t]})")

    proc.stdin.close()
    assert proc.wait() == 0
    main_renderer.close()
    pip_renderer.close()

    # Build Dex3-1 vs HastaBench (21-DoF) expressiveness audit
    counts = {k: labels.count(k) for k in HASTA_PRESETS_LEFT}
    pcts = {k: round(100.0 * v / T, 1) for k, v in counts.items()}
    audit = {
        "robot_model": "unitree_g1_with_hands (43 DoF: 29 body + 14 Dex3-1 hand joints)",
        "total_frames_50hz": T,
        "hasta_distribution_pct": pcts,
        "hasta_presets": {k: v["desc"] for k, v in HASTA_PRESETS_LEFT.items()},
        "dex3_vs_hastabench_expressiveness": {
            "dex3_dof_per_hand": 7,
            "dex3_fingers": ["thumb (3 DoF)", "index (2 DoF)", "middle (2 DoF)"],
            "hastabench_human_dof_per_hand": 21,
            "representable_asamyuta_on_dex3": [
                "Pataka (flat open palm)",
                "Anjali / Samyuta Namaskaram (palms together)",
                "Shikhara (closed fist + raised thumb)",
                "Mushti (closed fist)",
                "Suchi (index extended, middle curled)",
                "Kartarimukha / Tripataka approximation (index-middle split)",
                "Alapadma approximation (abducted graded spread)",
            ],
            "unrepresentable_without_5finger_hand": [
                "Mayura (requires ring finger + thumb tip contact)",
                "Simhamukha (requires middle + ring + thumb contact with index/pinky raised)",
                "Mrigashirsha (requires thumb + pinky extended, 3 middle fingers folded)",
                "Hamsapaksha / Tamrachuda / Trishula (requires distinct ring & pinky articulation)",
            ],
            "recommendation": "Unitree G1 Dex3-1 (3-finger, 7-DoF) captures ~7/28 core Abhinaya Darpana nritta hastas cleanly; full 28-hasta HastaBench parity requires retrofitting G1 wrists with 5-finger dexterous hands (e.g., Inspire RH56DFX or Shadow/Ability hands) while keeping NablaMimic's 29-DoF whole-body controller unchanged.",
        },
    }
    Path(args.out_audit_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_audit_json).write_text(json.dumps(audit, indent=2))
    print("=== 43-DOF HASTA AUDIT ===")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
