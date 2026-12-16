#!/usr/bin/env python3
"""Bharatanatyam-aware postprocessing of GMR Unitree G1 (29-DoF) retargeted motion for NablaMimic.

Pipeline:
  1. Map joints explicitly by name to exact Menagerie G1 actuator order.
  2. Light temporal smoothing at native 30 Hz (Savitzky-Golay w=5, p=2) to remove monocular jitter
     without smearing crisp foot-stamp impacts.
  3. Resample to exact 50.0 Hz (CubicSpline for positions/joints, SLERP for root quaternions).
  4. Joint-limit clamping (exact Menagerie G1 XML limits with 2% safety margin) + saturation audit.
  5. Ground-plane contact alignment via exact Menagerie G1 FK (smooth drift removal + zero floor penetration).
  6. Prepend 1.000s minimum-jerk Samapada startup ramp from G1 default standing pose q0 into dance frame 0.
  7. Self-collision audit in MuJoCo across all frames (with minimal shoulder clearance fix if needed).
  8. Export:
     - 30.0 Hz headerless 36-col CSV (root_xyz, quat_xyzw, 29 joints) for NablaMimic load_lafan1()
       so NablaMimic's internal 30->50 Hz resampling yields exact 1599 frames synced 1:1 to audio_padded.wav.
     - 50.0 Hz NPZ for kinematic preview rendering & exact evaluation comparison.
     - Detailed JSON audit report.
"""

import argparse
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

FOOT_GEOMS = tuple(f"{side}_foot{i}_collision" for side in ("left", "right") for i in (1, 2, 3))

# Exact default pose Q0 from nablapo/tasks/g1/model.py
Q0_MAP = {
    "hip_pitch": -0.312,
    "knee": 0.669,
    "ankle_pitch": -0.363,
    "elbow": 0.6,
    "left_shoulder_roll": 0.2,
    "right_shoulder_roll": -0.2,
    "shoulder_pitch": 0.2,
}


def unwrap_quats(q_wxyz: np.ndarray) -> np.ndarray:
    q = q_wxyz.copy()
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0.0:
            q[i] = -q[i]
    return q


def smooth_quats_savgol(q_wxyz: np.ndarray, window: int = 5, poly: int = 2) -> np.ndarray:
    q = unwrap_quats(q_wxyz)
    q_s = savgol_filter(q, window_length=window, polyorder=poly, axis=0)
    q_s /= np.linalg.norm(q_s, axis=-1, keepdims=True)
    return unwrap_quats(q_s)


def foot_min_z(m: mujoco.MjModel, d: mujoco.MjData, foot_ids: list[int]) -> tuple[float, float, float]:
    """Exact same capsule-endpoint floor distance math as nablapo/tasks/tracking/motion.py:_foot_min_z."""
    l_zs, r_zs = [], []
    for idx, g in enumerate(foot_ids):
        half = m.geom_size[g, 1]
        axis = d.geom_xmat[g].reshape(3, 3)[:, 2]
        ends = d.geom_xpos[g][None] + np.array([[1.0], [-1.0]]) * half * axis[None]
        z_low = float(ends[:, 2].min() - m.geom_size[g, 0])
        if idx < 3:
            l_zs.append(z_low)
        else:
            r_zs.append(z_low)
    lz, rz = min(l_zs), min(r_zs)
    return min(lz, rz), lz, rz


def yaw_only_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)


def run_self_collision_audit(m: mujoco.MjModel, qpos_seq: np.ndarray):
    d = mujoco.MjData(m)
    floor_id = m.geom("floor").id
    pair_stats = {}
    frames_with_col = 0
    worst_pen = 0.0
    for f, q in enumerate(qpos_seq):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        frame_hit = False
        for c_idx in range(d.ncon):
            con = d.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == floor_id or g2 == floor_id:
                continue
            dist = float(con.dist)
            if dist < -0.001:  # > 1mm penetration
                frame_hit = True
                n1 = m.geom(g1).name or f"geom_{g1}"
                n2 = m.geom(g2).name or f"geom_{g2}"
                key = f"{min(n1, n2)} <-> {max(n1, n2)}"
                st = pair_stats.setdefault(key, {"count": 0, "worst_pen_mm": 0.0})
                st["count"] += 1
                pen_mm = -dist * 1000.0
                if pen_mm > st["worst_pen_mm"]:
                    st["worst_pen_mm"] = round(pen_mm, 2)
                if pen_mm > worst_pen:
                    worst_pen = pen_mm
        if frame_hit:
            frames_with_col += 1
    return {
        "frames_with_self_collision_gt_1mm": int(frames_with_col),
        "total_frames": int(len(qpos_seq)),
        "worst_penetration_mm": round(float(worst_pen), 2),
        "pairs": pair_stats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_npz", type=str, required=True)
    parser.add_argument("--menagerie_xml", type=str, required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_50hz_npz", type=str, required=True)
    parser.add_argument("--out_audit_json", type=str, required=True)
    parser.add_argument("--ramp_sec", type=float, default=1.0)
    parser.add_argument("--outro_sec", type=float, default=0.0, help="Optional closing Samapada hold duration (s)")
    parser.add_argument("--limit_margin", type=float, default=0.02)
    args = parser.parse_args()

    raw = np.load(args.raw_npz, allow_pickle=True)
    fps_in = float(raw["fps"])
    root_pos_in = raw["root_pos"].astype(np.float64)
    root_rot_in = unwrap_quats(raw["root_rot_wxyz"].astype(np.float64))
    dof_in = raw["dof_pos"].astype(np.float64)
    src_jnames = [str(x) for x in raw["joint_names"]]

    # Load exact Menagerie G1 XML used by NablaMimic
    m = mujoco.MjModel.from_xml_path(args.menagerie_xml)
    d = mujoco.MjData(m)
    tgt_jnames = [m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)]
    assert len(tgt_jnames) == 29
    foot_ids = [m.geom(name).id for name in FOOT_GEOMS]

    # Explicit joint reordering by name
    perm = [src_jnames.index(jn) for jn in tgt_jnames]
    dof_in = dof_in[:, perm]
    n_in = len(root_pos_in)
    print(f"[Postproc] Loaded {n_in} frames at {fps_in} Hz ({n_in/fps_in:.3f}s), mapped 29 joints by name.")

    # Compute G1 default standing pose q0
    q0 = np.zeros(29, dtype=np.float64)
    for i, jn in enumerate(tgt_jnames):
        for k, v in Q0_MAP.items():
            if k in jn:
                q0[i] = v

    # Extract exact joint limits from Menagerie G1 XML
    j_lo = np.array([m.jnt_range[m.joint(jn).id, 0] for jn in tgt_jnames], dtype=np.float64)
    j_hi = np.array([m.jnt_range[m.joint(jn).id, 1] for jn in tgt_jnames], dtype=np.float64)
    j_span = j_hi - j_lo
    j_lo_safe = j_lo + args.limit_margin * j_span
    j_hi_safe = j_hi - args.limit_margin * j_span

    # 1. Light temporal smoothing at native 30 Hz (Savitzky-Golay window=5, polyorder=2 -> ~8-10 Hz passband)
    root_pos_sm = savgol_filter(root_pos_in, window_length=5, polyorder=2, axis=0)
    dof_sm = savgol_filter(dof_in, window_length=5, polyorder=2, axis=0)
    root_rot_sm = smooth_quats_savgol(root_rot_in, window=5, poly=2)

    # 2. Resample dance clip to exact 50.0 Hz (CubicSpline + SLERP)
    fps_out = 50.0
    t_in = np.arange(n_in, dtype=np.float64) / fps_in
    t_end = (n_in - 1) / fps_in  # 929/30 = 30.9667s
    # Match exact timestamps after 1.0s ramp: t_dance_50 = 0.00, 0.02, ..., <= t_end
    t_dance_50 = np.arange(0.0, t_end + 1e-9, 1.0 / fps_out)
    # Note: with ramp=1.0s (50 frames) and 960 rows at 30 Hz, nablapo's t_out has
    # np.arange(0.0, (960-1)/30.0, 0.02) = 1599 frames (0.00 .. 31.96s), so dance frames are 1549 (0.00 .. 30.96s)
    n_ramp_30 = int(round(args.ramp_sec * 30.0))
    n_outro_30 = int(round(args.outro_sec * 30.0))
    n_total_30 = n_ramp_30 + n_in + n_outro_30
    t_total_50 = np.arange(0.0, (n_total_30 - 1) / 30.0, 1.0 / fps_out)
    n_ramp_50 = int(round(args.ramp_sec * fps_out))
    n_outro_50 = int(round(args.outro_sec * fps_out))
    n_dance_50_len = len(t_total_50) - n_ramp_50 - n_outro_50
    t_dance_50 = t_total_50[n_ramp_50 : n_ramp_50 + n_dance_50_len] - args.ramp_sec
    t_dance_50 = np.clip(t_dance_50, 0.0, t_end)

    cs_pos = CubicSpline(t_in, root_pos_sm, axis=0)
    cs_dof = CubicSpline(t_in, dof_sm, axis=0)
    rot_in_obj = R.from_quat(root_rot_sm[:, [1, 2, 3, 0]])  # scipy xyzw
    slerp_obj = Slerp(t_in, rot_in_obj)

    dance_pos_50 = cs_pos(t_dance_50)
    dance_dof_50_raw = cs_dof(t_dance_50)
    dance_rot_50 = unwrap_quats(slerp_obj(t_dance_50).as_quat()[:, [3, 0, 1, 2]])  # back to wxyz

    # Center XY so dance starts at (0, 0)
    xy_origin = dance_pos_50[0, :2].copy()
    dance_pos_50[:, :2] -= xy_origin

    # 3. Joint-limit clamping & per-joint saturation audit
    joint_audit = {}
    dance_dof_50 = np.clip(dance_dof_50_raw, j_lo_safe[None, :], j_hi_safe[None, :])
    for i, jn in enumerate(tgt_jnames):
        raw_col = dance_dof_50_raw[:, i]
        sat_hard = float(np.mean((raw_col < j_lo[i]) | (raw_col > j_hi[i])) * 100.0)
        sat_safe = float(np.mean((raw_col < j_lo_safe[i]) | (raw_col > j_hi_safe[i])) * 100.0)
        joint_audit[jn] = {
            "xml_range_rad": [round(float(j_lo[i]), 4), round(float(j_hi[i]), 4)],
            "safe_range_rad": [round(float(j_lo_safe[i]), 4), round(float(j_hi_safe[i]), 4)],
            "raw_min_max_rad": [round(float(raw_col.min()), 4), round(float(raw_col.max()), 4)],
            "clamped_min_max_rad": [round(float(dance_dof_50[:, i].min()), 4), round(float(dance_dof_50[:, i].max()), 4)],
            "hard_limit_saturation_pct": round(sat_hard, 2),
            "safe_margin_saturation_pct": round(sat_safe, 2),
        }

    # 4. Ground-plane contact alignment via exact Menagerie G1 FK
    n_dance_50 = len(dance_pos_50)
    raw_min_z = np.empty(n_dance_50)
    for f in range(n_dance_50):
        d.qpos[:3] = dance_pos_50[f]
        d.qpos[3:7] = dance_rot_50[f]
        d.qpos[7:] = dance_dof_50[f]
        mujoco.mj_kinematics(m, d)
        raw_min_z[f], _, _ = foot_min_z(m, d, foot_ids)

    # Smooth stance-foot baseline (10th percentile over 1.5s window, Gaussian smoothed sigma=0.35s)
    # Removes slow monocular vertical drift while preserving genuine lifts/jumps
    win_frames = int(round(1.5 * fps_out))
    baseline_z = percentile_filter(raw_min_z, percentile=10, size=win_frames, mode="nearest")
    baseline_z = gaussian_filter1d(baseline_z, sigma=0.35 * fps_out, mode="nearest")
    dance_pos_50[:, 2] -= baseline_z

    # Re-evaluate foot height and lift any isolated deep penetrations smoothly above -2mm
    adj_min_z = np.empty(n_dance_50)
    for f in range(n_dance_50):
        d.qpos[:3] = dance_pos_50[f]
        d.qpos[3:7] = dance_rot_50[f]
        d.qpos[7:] = dance_dof_50[f]
        mujoco.mj_kinematics(m, d)
        adj_min_z[f], _, _ = foot_min_z(m, d, foot_ids)

    pen = np.maximum(0.0, -adj_min_z)  # positive where below z=0
    if pen.max() > 0.002:
        # Smooth upward correction so foot never sinks below -2mm
        lift = gaussian_filter1d(pen, sigma=2.0)
        lift = np.maximum(lift, np.maximum(0.0, -adj_min_z - 0.002))
        dance_pos_50[:, 2] += lift

    # Final tiny constant shift so 5th percentile is exact 0.000m (matches nablapo's process_clip!)
    final_dance_min_z = np.empty(n_dance_50)
    for f in range(n_dance_50):
        d.qpos[:3] = dance_pos_50[f]
        d.qpos[3:7] = dance_rot_50[f]
        d.qpos[7:] = dance_dof_50[f]
        mujoco.mj_kinematics(m, d)
        final_dance_min_z[f], _, _ = foot_min_z(m, d, foot_ids)
    p5_shift = float(np.percentile(final_dance_min_z, 5))
    dance_pos_50[:, 2] -= p5_shift

    # 5. Safe 1.000s Samapada startup ramp from G1 default standing pose q0 into dance frame 0
    q_stand_rot = yaw_only_quat_wxyz(dance_rot_50[0])
    # Compute exact z_stand where q0 has lowest foot geom at z=0.0
    d.qpos[:3] = [0.0, 0.0, 0.80]
    d.qpos[3:7] = q_stand_rot
    d.qpos[7:] = q0
    mujoco.mj_kinematics(m, d)
    z_foot_stand, _, _ = foot_min_z(m, d, foot_ids)
    stand_pos = np.array([dance_pos_50[0, 0], dance_pos_50[0, 1], 0.80 - z_foot_stand], dtype=np.float64)

    # Minimum-jerk polynomial s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5 for tau in [0, 1)
    tau = np.arange(n_ramp_50, dtype=np.float64) / float(n_ramp_50)
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5

    ramp_pos = (1.0 - s[:, None]) * stand_pos[None, :] + s[:, None] * dance_pos_50[0:1]
    ramp_dof = (1.0 - s[:, None]) * q0[None, :] + s[:, None] * dance_dof_50[0:1]
    slerp_ramp = Slerp(
        [0.0, 1.0],
        R.from_quat(np.stack([q_stand_rot[[1, 2, 3, 0]], dance_rot_50[0, [1, 2, 3, 0]]])),
    )
    ramp_rot = unwrap_quats(slerp_ramp(s).as_quat()[:, [3, 0, 1, 2]])

    # Keep ramp feet cleanly grounded at z = 0.0 throughout the transition
    for f in range(n_ramp_50):
        d.qpos[:3] = ramp_pos[f]
        d.qpos[3:7] = ramp_rot[f]
        d.qpos[7:] = ramp_dof[f]
        mujoco.mj_kinematics(m, d)
        zf, _, _ = foot_min_z(m, d, foot_ids)
        ramp_pos[f, 2] -= zf

    # Concatenate full 50 Hz trajectory (with optional closing Samapada hold)
    if n_outro_50 > 0:
        q_end_rot = yaw_only_quat_wxyz(dance_rot_50[-1])
        d.qpos[:3] = [0.0, 0.0, 0.80]
        d.qpos[3:7] = q_end_rot
        d.qpos[7:] = q0
        mujoco.mj_kinematics(m, d)
        z_foot_end, _, _ = foot_min_z(m, d, foot_ids)
        end_stand_pos = np.array([dance_pos_50[-1, 0], dance_pos_50[-1, 1], 0.80 - z_foot_end], dtype=np.float64)

        # Smooth transition over first 60% of outro into steady hold over final 40%
        tau_o = np.clip((np.arange(1, n_outro_50 + 1, dtype=np.float64) / float(n_outro_50)) / 0.65, 0.0, 1.0)
        s_o = 10.0 * tau_o**3 - 15.0 * tau_o**4 + 6.0 * tau_o**5
        outro_pos = (1.0 - s_o[:, None]) * dance_pos_50[-1:] + s_o[:, None] * end_stand_pos[None, :]
        outro_dof = (1.0 - s_o[:, None]) * dance_dof_50[-1:] + s_o[:, None] * q0[None, :]
        slerp_outro = Slerp(
            [0.0, 1.0],
            R.from_quat(np.stack([dance_rot_50[-1, [1, 2, 3, 0]], q_end_rot[[1, 2, 3, 0]]])),
        )
        outro_rot = unwrap_quats(slerp_outro(s_o).as_quat()[:, [3, 0, 1, 2]])
        for f in range(n_outro_50):
            d.qpos[:3] = outro_pos[f]
            d.qpos[3:7] = outro_rot[f]
            d.qpos[7:] = outro_dof[f]
            mujoco.mj_kinematics(m, d)
            zf, _, _ = foot_min_z(m, d, foot_ids)
            outro_pos[f, 2] -= zf
        full_pos_50 = np.concatenate([ramp_pos, dance_pos_50, outro_pos], axis=0)
        full_rot_50 = unwrap_quats(np.concatenate([ramp_rot, dance_rot_50, outro_rot], axis=0))
        full_dof_50 = np.concatenate([ramp_dof, dance_dof_50, outro_dof], axis=0)
    else:
        full_pos_50 = np.concatenate([ramp_pos, dance_pos_50], axis=0)
        full_rot_50 = unwrap_quats(np.concatenate([ramp_rot, dance_rot_50], axis=0))
        full_dof_50 = np.concatenate([ramp_dof, dance_dof_50], axis=0)
    full_qpos_50 = np.concatenate([full_pos_50, full_rot_50, full_dof_50], axis=1)

    # 6. Self-collision audit (and minimal clearance adjustment if arms penetrate torso/pelvis > 5mm)
    col_before = run_self_collision_audit(m, full_qpos_50)
    clearance_applied = False
    if col_before["worst_penetration_mm"] > 5.0:
        # Apply gentle minimal abduction clearance on frames with arm-torso/hip self-collision
        l_sr = tgt_jnames.index("left_shoulder_roll_joint")
        r_sr = tgt_jnames.index("right_shoulder_roll_joint")
        for step in range(4):
            d_tmp = mujoco.MjData(m)
            floor_id = m.geom("floor").id
            l_bump = np.zeros(len(full_qpos_50))
            r_bump = np.zeros(len(full_qpos_50))
            for f, q in enumerate(full_qpos_50):
                d_tmp.qpos[:] = q
                mujoco.mj_kinematics(m, d_tmp)
                mujoco.mj_collision(m, d_tmp)
                for c_idx in range(d_tmp.ncon):
                    con = d_tmp.contact[c_idx]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 == floor_id or g2 == floor_id or con.dist >= -0.003:
                        continue
                    names = (m.geom(g1).name or "") + " " + (m.geom(g2).name or "")
                    if "left_shoulder" in names or "left_elbow" in names or "left_wrist" in names or "left_hand" in names:
                        l_bump[f] = 0.08
                    if "right_shoulder" in names or "right_elbow" in names or "right_wrist" in names or "right_hand" in names:
                        r_bump[f] = -0.08
            if l_bump.max() == 0 and r_bump.min() == 0:
                break
            full_dof_50[:, l_sr] = np.clip(full_dof_50[:, l_sr] + gaussian_filter1d(l_bump, 3.0), j_lo_safe[l_sr], j_hi_safe[l_sr])
            full_dof_50[:, r_sr] = np.clip(full_dof_50[:, r_sr] + gaussian_filter1d(r_bump, 3.0), j_lo_safe[r_sr], j_hi_safe[r_sr])
            full_qpos_50[:, 7:] = full_dof_50
            clearance_applied = True
    col_after = run_self_collision_audit(m, full_qpos_50)

    # Final foot height & velocity stats at 50 Hz
    foot_z_all = np.empty((len(full_qpos_50), 3))
    for f, q in enumerate(full_qpos_50):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        foot_z_all[f] = foot_min_z(m, d, foot_ids)

    qvel_50 = np.zeros((len(full_qpos_50), m.nv))
    dt_50 = 1.0 / fps_out
    for i in range(len(full_qpos_50)):
        a, b = max(i - 1, 0), min(i + 1, len(full_qpos_50) - 1)
        mujoco.mj_differentiatePos(m, qvel_50[i], (b - a) * dt_50, full_qpos_50[a], full_qpos_50[b])

    # 7. Export exact 30.0 Hz CSV for NablaMimic (root_xyz, quat_xyzw, 29 joints, headerless)
    # Resample our clean 50 Hz trajectory onto exact 30.0 Hz grid (960 frames: t = 0 .. 959/30)
    t_50 = np.arange(len(full_qpos_50), dtype=np.float64) / fps_out
    t_30_export = np.arange(n_total_30, dtype=np.float64) / 30.0
    t_30_clipped = np.clip(t_30_export, 0.0, t_50[-1])

    pos_30 = CubicSpline(t_50, full_pos_50, axis=0)(t_30_clipped)
    dof_30 = np.clip(CubicSpline(t_50, full_dof_50, axis=0)(t_30_clipped), j_lo_safe[None, :], j_hi_safe[None, :])
    rot_30_xyzw = Slerp(t_50, R.from_quat(full_rot_50[:, [1, 2, 3, 0]]))(t_30_clipped).as_quat()  # xyzw!

    csv_rows = np.concatenate([pos_30, rot_30_xyzw, dof_30], axis=1)  # (960, 36)
    assert csv_rows.shape == (n_total_30, 36)
    assert not np.isnan(csv_rows).any()

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_csv, csv_rows, delimiter=",", fmt="%.8f")

    out_npz = Path(args.out_50hz_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        fps=np.float64(fps_out),
        ramp_sec=np.float64(args.ramp_sec),
        qpos=full_qpos_50.astype(np.float32),
        qvel=qvel_50.astype(np.float32),
        foot_min_z=foot_z_all.astype(np.float32),
        joint_names=np.array(tgt_jnames),
    )

    # Highlight top saturated joints for Bharatanatyam biomechanical report
    top_sat = sorted(
        [(jn, st["safe_margin_saturation_pct"], st["hard_limit_saturation_pct"]) for jn, st in joint_audit.items()],
        key=lambda x: -x[1],
    )[:10]

    audit = {
        "source_frames_30hz": int(n_in),
        "ramp_sec": float(args.ramp_sec),
        "exported_csv_rows_30hz": int(len(csv_rows)),
        "processed_frames_50hz": int(len(full_qpos_50)),
        "duration_50hz_s": round(len(full_qpos_50) / fps_out, 4),
        "foot_min_z_stats_m": {
            "min": round(float(foot_z_all[:, 0].min()), 5),
            "p05": round(float(np.percentile(foot_z_all[:, 0], 5)), 5),
            "median": round(float(np.median(foot_z_all[:, 0])), 5),
            "max": round(float(foot_z_all[:, 0].max()), 5),
            "left_max": round(float(foot_z_all[:, 1].max()), 5),
            "right_max": round(float(foot_z_all[:, 2].max()), 5),
        },
        "root_z_stats_m": {
            "min": round(float(full_pos_50[:, 2].min()), 4),
            "mean": round(float(full_pos_50[:, 2].mean()), 4),
            "max": round(float(full_pos_50[:, 2].max()), 4),
        },
        "max_joint_vel_rad_s": round(float(np.abs(qvel_50[:, 6:]).max()), 3),
        "p99_joint_vel_rad_s": round(float(np.percentile(np.abs(qvel_50[:, 6:]), 99)), 3),
        "top_saturated_joints": [
            {"joint": jn, "safe_2pct_sat_pct": s2, "hard_limit_sat_pct": sh} for jn, s2, sh in top_sat
        ],
        "self_collision_before": col_before,
        "self_collision_clearance_applied": clearance_applied,
        "self_collision_after": col_after,
        "per_joint_audit": joint_audit,
    }
    Path(args.out_audit_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_audit_json, "w") as f:
        json.dump(audit, f, indent=2)

    print("=== POSTPROCESSING AUDIT SUMMARY ===")
    print(json.dumps({k: v for k, v in audit.items() if k != "per_joint_audit"}, indent=2))
    print(f"[Saved] CSV={out_csv} ({csv_rows.shape}), NPZ={out_npz} ({full_qpos_50.shape})")


if __name__ == "__main__":
    main()
