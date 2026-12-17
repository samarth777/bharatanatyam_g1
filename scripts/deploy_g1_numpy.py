#!/usr/bin/env python3
"""Standalone Pure-NumPy Deployment Runner for NatyaMimic on Unitree G1 (29-DoF).

Requires ZERO JAX and ZERO GPU. Runs at 50 Hz (<1 ms/step on CPU / Jetson Orin) using
only NumPy (+ MuJoCo for --mode mujoco dry-run, or unitree_sdk2py for --mode unitree_sdk2).

Usage:
  1. Sim-to-sim dry-run verification in standard CPU MuJoCo (run this FIRST on a laptop!):
       python scripts/deploy_g1_numpy.py \
         --policy_dir outputs/multi_adavu_policy \
         --clip_csv data/multi_adavu_g1/02_tattadavu.csv \
         --scene_xml assets/mujoco_menagerie/unitree_g1/scene_mjx.xml \
         --mode mujoco

  2. Real Unitree G1 29-DoF EDU (ALWAYS start on an overhead safety gantry!):
       python scripts/deploy_g1_numpy.py \
         --policy_dir outputs/multi_adavu_policy \
         --clip_csv data/multi_adavu_g1/02_tattadavu.csv \
         --mode unitree_sdk2 --iface eth0 --beat_lead_frames 2
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

# Prevent OpenBLAS/OMP multi-thread contention on batch-1 MLP inference (cuts latency ~120ms -> 1.3ms!)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

# ---------------------------------------------------------------------------
# Pure-NumPy Quaternion & Rotation Helpers (wxyz convention)
# ---------------------------------------------------------------------------

def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], axis=-1)


def quat_inv(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] *= -1.0
    return out / (np.sum(q * q, axis=-1, keepdims=True) + 1e-12)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],     axis=-1),
        np.stack([2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],     axis=-1),
        np.stack([2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)], axis=-1),
    ], axis=-2)


def rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world-frame vector v into body frame defined by quaternion q (wxyz)."""
    r = quat_to_mat(q)
    return np.einsum("...ji,...j->...i", r, v)


def yaw_of_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0*(w*z + x*y), 1.0 - 2.0*(y*y + z*z))


def yaw_quat(yaw: np.ndarray) -> np.ndarray:
    half = 0.5 * yaw
    return np.stack([np.cos(half), np.zeros_like(half), np.zeros_like(half), np.sin(half)], axis=-1)


def slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    small = theta < 1e-6
    s = np.where(small, 1.0, np.sin(theta))
    w0 = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / s)
    w1 = np.where(small, t, np.sin(t * theta) / s)
    q = w0 * q0 + w1 * q1
    return q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)


def waist_local_quat(waist_yaw: float, waist_roll: float, waist_pitch: float) -> np.ndarray:
    """Unitree G1 29-DoF pelvis -> torso_link rotation (Z yaw -> X roll -> Y pitch)."""
    cy, sy = np.cos(0.5 * waist_yaw), np.sin(0.5 * waist_yaw)
    cr, sr = np.cos(0.5 * waist_roll), np.sin(0.5 * waist_roll)
    cp, sp = np.cos(0.5 * waist_pitch), np.sin(0.5 * waist_pitch)
    qz = np.array([cy, 0.0, 0.0, sy])
    qx = np.array([cr, sr, 0.0, 0.0])
    qy = np.array([cp, 0.0, sp, 0.0])
    return quat_mul(quat_mul(qz, qx), qy)


# ---------------------------------------------------------------------------
# Pure-NumPy NablaMimic Policy (nablapo.policy/1)
# ---------------------------------------------------------------------------

def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))


def _norm(h: np.ndarray, g: np.ndarray, beta: np.ndarray, kind: str, eps: float = 1e-5) -> np.ndarray:
    if kind == "rms":
        return h / np.sqrt(np.square(h).mean(-1, keepdims=True) + eps) * g + beta
    mu = h.mean(-1, keepdims=True)
    if kind == "ln1p":
        var = np.maximum(np.square(h).mean(-1, keepdims=True) - np.square(mu), 0.0)
    else:
        var = np.square(h - mu).mean(-1, keepdims=True)
    return (h - mu) / np.sqrt(var + eps) * g + beta


def _mlp(layers, x: np.ndarray, act, norm: str) -> np.ndarray:
    for layer in layers[:-1]:
        h = x @ layer[0] + layer[1]
        if len(layer) == 4:
            h = _norm(h, layer[2], layer[3], norm)
        x = act(h)
    w, b = layers[-1][:2]
    return x @ w + b


class NatyaPolicy:
    """Zero-dependency NumPy inference wrapper for actor.npz + policy_spec.json."""

    def __init__(self, policy_dir: Path):
        policy_dir = Path(policy_dir)
        self.spec = json.loads((policy_dir / "policy_spec.json").read_text())
        assert self.spec["format"] == "nablapo.policy/1", f"Unsupported format: {self.spec['format']}"
        with np.load(policy_dir / "actor.npz") as z:
            params = {k: z[k].astype(np.float32) for k in z.files}

        net = self.spec["network"]
        self.act_fn = _silu if net.get("activation", "elu") == "silu" else _elu
        self.norm_kind = net.get("norm", "none")
        self.tail = int(net.get("decoder_tail", 0))

        def load_part(prefix: str):
            n = len({k.split("/")[1] for k in params if k.startswith(prefix + "/")})
            return [
                tuple(params[f"{prefix}/{i}/{nm}"] for nm in ("w", "b", "g", "beta") if f"{prefix}/{i}/{nm}" in params)
                for i in range(n)
            ]

        self.enc = load_part("enc")
        self.dec = load_part("dec")

        rob = self.spec["robot"]
        self.joint_names = list(rob["joint_names"])
        self.nu = len(self.joint_names)
        self.kp = np.asarray(rob["kp"], dtype=np.float32)
        self.kd = np.asarray(rob["kd"], dtype=np.float32)
        self.effort_limit = np.asarray(rob["effort_limit"], dtype=np.float32)
        self.q0 = np.asarray(rob["default_pose"], dtype=np.float32)

        ctrl = self.spec["control"]
        self.dt = float(ctrl["dt"])
        self.action_mode = ctrl["action_mode"]
        self.action_scale = np.asarray(ctrl["action_scale"], dtype=np.float32)
        self.ctrl_lo = np.asarray(ctrl["control_range"][0], dtype=np.float32)
        self.ctrl_hi = np.asarray(ctrl["control_range"][1], dtype=np.float32)

    def act(self, hist_flat: np.ndarray, goal: np.ndarray) -> np.ndarray:
        h = np.asarray(hist_flat, dtype=np.float32)
        g = np.asarray(goal, dtype=np.float32)
        k = self.tail
        z = np.tanh(_mlp(self.enc, g[:-k] if k else g, self.act_fn, self.norm_kind))
        x = np.concatenate([z, h] + ([g[-k:]] if k else []), axis=-1)
        return _mlp(self.dec, x, self.act_fn, self.norm_kind)

    def targets_and_applied(self, action: np.ndarray, ref_q_next: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        base = ref_q_next.astype(np.float32) if self.action_mode == "residual" else self.q0
        q_sp = np.clip(base + self.action_scale * action, self.ctrl_lo, self.ctrl_hi)
        applied_a = (q_sp - base) / self.action_scale
        return q_sp, applied_a


# ---------------------------------------------------------------------------
# Motion CSV Precomputation (Exact match to nablapo/tasks/tracking/motion.py)
# ---------------------------------------------------------------------------

def load_motion_csv_50hz(csv_path: Path, q0: np.ndarray, fps_in: float = 30.0, fps_out: float = 50.0) -> Dict[str, np.ndarray]:
    """Resample 30 Hz headerless (N, 36) CSV -> 50 Hz ref_qpos, ref_qvel, goal_feat (68), ref_torso_quat (4)."""
    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
    n = len(raw)
    t_out = np.arange(0.0, (n - 1) / fps_in, 1.0 / fps_out)
    x = t_out * fps_in
    i0 = np.minimum(np.floor(x).astype(int), n - 2)
    w = (x - i0)[:, None]

    pos = (1.0 - w) * raw[i0, :3] + w * raw[i0 + 1, :3]
    joints = (1.0 - w) * raw[i0, 7:] + w * raw[i0 + 1, 7:]
    quat_wxyz = raw[:, [6, 3, 4, 5]]
    quat = slerp(quat_wxyz[i0], quat_wxyz[i0 + 1], w)
    qpos = np.concatenate([pos, quat, joints], axis=1)  # (F, 36)

    # Central-difference qvel (F, 35): [lin_vel(3), ang_vel_body(3), jnt_vel(29)]
    F = len(qpos)
    dt = 1.0 / fps_out
    qvel = np.zeros((F, 35), dtype=np.float64)
    qvel[1:-1, :3] = (pos[2:] - pos[:-2]) / (2.0 * dt)
    qvel[0, :3] = (pos[1] - pos[0]) / dt
    qvel[-1, :3] = (pos[-1] - pos[-2]) / dt
    qvel[1:-1, 6:] = (joints[2:] - joints[:-2]) / (2.0 * dt)
    qvel[0, 6:] = (joints[1] - joints[0]) / dt
    qvel[-1, 6:] = (joints[-1] - joints[-2]) / dt

    # Body-frame angular velocity from quaternion central difference
    for t in range(F):
        t0, t1 = max(t - 1, 0), min(t + 1, F - 1)
        span = (t1 - t0) * dt
        dq = quat_mul(quat_inv(quat[t0]), quat[t1])
        if dq[0] < 0.0:
            dq = -dq
        vn = np.linalg.norm(dq[1:])
        ang = 2.0 * np.arctan2(vn, dq[0])
        qvel[t, 3:6] = (dq[1:] / (vn + 1e-12)) * (ang / span)

    # Reference torso_link orientation = pelvis_quat * waist_local_quat (joints 12,13,14 = waist yaw,roll,pitch)
    ref_torso_quat = np.zeros((F, 4), dtype=np.float64)
    for t in range(F):
        wq = waist_local_quat(joints[t, 12], joints[t, 13], joints[t, 14])
        ref_torso_quat[t] = quat_mul(quat[t], wq)

    # Exact 68-dim goal features per frame
    grav = rotate_inv(quat, np.array([0.0, 0.0, -1.0]))
    qy = yaw_quat(yaw_of_quat(quat))
    lin_h = rotate_inv(qy, qvel[:, :3])
    goal_feat = np.concatenate([
        joints - q0[None, :],
        qvel[:, 6:] * 0.2,
        grav,
        qvel[:, 3:6] * 0.5,
        lin_h,
        qpos[:, 2:3],
    ], axis=1).astype(np.float32)

    return {
        "qpos": qpos.astype(np.float32),
        "qvel": qvel.astype(np.float32),
        "goal_feat": goal_feat,
        "ref_torso_quat": ref_torso_quat.astype(np.float32),
    }


def build_goal_vec(motion: Dict[str, np.ndarray], frame: int, robot_torso_quat: np.ndarray, yaw_align_q: np.ndarray) -> np.ndarray:
    """Build exact 686-dim goal vector: 10 future frames (680) + anchor_ori (6)."""
    last = len(motion["qpos"]) - 1
    idx = np.minimum(frame + np.arange(10), last)
    ref_frames = motion["goal_feat"][idx].reshape(-1)  # 680

    # Align reference torso orientation to robot's initial facing yaw
    ref_tq = quat_mul(yaw_align_q, motion["ref_torso_quat"][min(frame, last)])
    rot = quat_to_mat(quat_mul(quat_inv(robot_torso_quat), ref_tq))
    anchor_ori = np.concatenate([rot[:, 0], rot[:, 1]]).astype(np.float32)  # 6
    return np.concatenate([ref_frames, anchor_ori], axis=0)


# ---------------------------------------------------------------------------
# Mode 1: Standard CPU MuJoCo Sim-to-Sim Dry Run (Laptop Verification)
# ---------------------------------------------------------------------------

def run_mujoco_dryrun(policy: NatyaPolicy, motion: Dict[str, np.ndarray], scene_xml: Path, beat_lead_frames: int = 0):
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    # Apply exact trained PD gains & actuator ctrlrange from policy_spec.json
    m.opt.timestep = 0.005  # 4 x 5 ms substeps = 50 Hz control
    for i in range(policy.nu):
        m.actuator_gainprm[i, 0] = policy.kp[i]
        m.actuator_biasprm[i, 1] = -policy.kp[i]
        m.actuator_biasprm[i, 2] = -policy.kd[i]
        m.actuator_ctrlrange[i, 0] = policy.ctrl_lo[i]
        m.actuator_ctrlrange[i, 1] = policy.ctrl_hi[i]

    d = mujoco.MjData(m)
    d.qpos[:] = motion["qpos"][0]
    d.qvel[:] = motion["qvel"][0]
    mujoco.mj_forward(m, d)

    # Align floor z using the 5th percentile of stance foot z (matches motion.py)
    foot_geoms = [m.geom(f"{s}_foot{k}_collision").id for s in ("left", "right") for k in (1, 2, 3)]
    d_tmp = mujoco.MjData(m)
    min_zs = []
    for q in motion["qpos"]:
        d_tmp.qpos[:] = q
        mujoco.mj_kinematics(m, d_tmp)
        zs = []
        for g in foot_geoms:
            half = m.geom_size[g, 1]
            axis = d_tmp.geom_xmat[g].reshape(3, 3)[:, 2]
            ends = d_tmp.geom_xpos[g][None] + np.array([[1.0], [-1.0]]) * half * axis[None]
            zs.append(ends[:, 2].min() - m.geom_size[g, 0])
        min_zs.append(min(zs))
    z_shift = float(np.percentile(min_zs, 5))
    motion["qpos"][:, 2] -= z_shift
    motion["goal_feat"][:, -1] -= z_shift
    d.qpos[:] = motion["qpos"][0]
    mujoco.mj_forward(m, d)

    torso_id = m.body("torso_link").id
    yaw_align_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def make_proprio(prev_a: np.ndarray) -> np.ndarray:
        return np.concatenate([
            d.qpos[7:] - policy.q0,
            d.qvel[6:] * 0.2,
            d.qvel[3:6] * 0.5,
            rotate_inv(d.qpos[3:7], np.array([0.0, 0.0, -1.0])),
            prev_a,
        ]).astype(np.float32)

    prev_a = np.zeros(policy.nu, dtype=np.float32)
    p0 = make_proprio(prev_a)
    hist = np.tile(p0, (10, 1))

    F = len(motion["qpos"])
    jnt_errs = []
    root_errs = []
    step_ms = []
    fell = False

    for t in range(F):
        f_ref = min(t + beat_lead_frames, F - 1)
        f_next = min(f_ref + 1, F - 1)
        t0 = time.perf_counter()
        goal = build_goal_vec(motion, f_ref, d.xquat[torso_id].astype(np.float32), yaw_align_q)
        raw_a = policy.act(hist.reshape(-1), goal)
        q_sp, applied_a = policy.targets_and_applied(raw_a, motion["qpos"][f_next, 7:])
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        d.ctrl[:] = q_sp
        for _ in range(4):
            mujoco.mj_step(m, d)

        prev_a = applied_a
        hist = np.vstack([hist[1:], make_proprio(prev_a)])

        jnt_errs.append(np.mean(np.abs(d.qpos[7:] - motion["qpos"][min(t + 1, F - 1), 7:])))
        root_errs.append(np.linalg.norm(d.qpos[:3] - motion["qpos"][min(t + 1, F - 1), :3]))
        if d.qpos[2] < 0.35 or abs(d.qpos[2] - motion["qpos"][t, 2]) > 0.35:
            fell = True
            print(f"[FAIL] Robot fell at step {t}/{F} (t={t*0.02:.2f}s, z={d.qpos[2]:.3f}m)")
            break

    print(
        f"[CPU MuJoCo Sim-to-Sim Dry-Run] completed={not fell} ({t+1}/{F} steps = {(t+1)*0.02:.2f}s) | "
        f"mean_jnt_err={np.mean(jnt_errs):.4f} rad | mean_root_err={np.mean(root_errs)*100:.2f} cm | "
        f"inference={np.mean(step_ms):.2f} ms/step (max {np.max(step_ms):.2f} ms)"
    )


# ---------------------------------------------------------------------------
# Mode 2: Real Unitree G1 29-DoF EDU via unitree_sdk2py (50 Hz Low-Level)
# ---------------------------------------------------------------------------

def run_unitree_sdk2(
    policy: NatyaPolicy,
    motion: Dict[str, np.ndarray],
    iface: str,
    beat_lead_frames: int = 0,
    max_tilt_deg: float = 35.0,
    ramp_sec: float = 3.0,
    imu_on_torso: bool = False,
):
    """Safety-guarded 50 Hz low-level deployment loop for a physical Unitree G1 29-DoF EDU."""
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
    except ImportError as exc:
        raise SystemExit(
            "unitree_sdk2py is not installed. Install from https://github.com/unitreerobotics/unitree_sdk2_python "
            "or run with --mode mujoco for offline laptop verification."
        ) from exc

    ChannelFactoryInitialize(0, iface)
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    crc = CRC()

    latest_state: Dict[str, Optional[LowState_]] = {"msg": None}

    def on_state(msg: LowState_):
        latest_state["msg"] = msg

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)

    stop_flag = {"stop": False}

    def handle_sig(_s, _f):
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    print(f"[G1 Real] Waiting for rt/lowstate on interface {iface} ...")
    while latest_state["msg"] is None and not stop_flag["stop"]:
        time.sleep(0.02)
    if stop_flag["stop"]:
        return

    def read_robot():
        st = latest_state["msg"]
        q = np.array([st.motor_state[i].q for i in range(29)], dtype=np.float32)
        dq = np.array([st.motor_state[i].dq for i in range(29)], dtype=np.float32)
        quat = np.array(st.imu_state.quaternion, dtype=np.float32)  # wxyz
        quat /= (np.linalg.norm(quat) + 1e-12)
        gyro = np.array(st.imu_state.gyroscope, dtype=np.float32)
        return q, dq, quat, gyro

    def send_cmd(q_des: np.ndarray, kp: np.ndarray, kd: np.ndarray):
        cmd = unitree_hg_msg_dds__LowCmd_()
        cmd.mode_pr = 0
        cmd.mode_machine = latest_state["msg"].mode_machine
        for i in range(29):
            cmd.motor_cmd[i].mode = 1
            cmd.motor_cmd[i].q = float(q_des[i])
            cmd.motor_cmd[i].dq = 0.0
            cmd.motor_cmd[i].tau = 0.0
            cmd.motor_cmd[i].kp = float(kp[i])
            cmd.motor_cmd[i].kd = float(kd[i])
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)

    # Stage 1: Smooth ramp from current robot pose -> default_pose (q0) over ramp_sec
    q_init, _, _, _ = read_robot()
    print(f"[G1 Real] Ramping smoothly to default_pose (q0) over {ramp_sec:.1f}s ... (Ctrl+C to damp & stop)")
    n_ramp = int(round(ramp_sec / policy.dt))
    for k in range(n_ramp):
        if stop_flag["stop"]:
            break
        t_loop = time.perf_counter()
        alpha = min(1.0, (k + 1) / max(n_ramp, 1))
        alpha_s = alpha * alpha * (3.0 - 2.0 * alpha)
        q_des = (1.0 - alpha_s) * q_init + alpha_s * policy.q0
        send_cmd(q_des, policy.kp * 0.7, policy.kd)
        rem = policy.dt - (time.perf_counter() - t_loop)
        if rem > 0:
            time.sleep(rem)

    # Stage 2: Align reference clip initial yaw to robot's current facing yaw
    q_now, dq_now, imu_q, gyro = read_robot()
    torso_q0 = imu_q if imu_on_torso else quat_mul(imu_q, waist_local_quat(q_now[12], q_now[13], q_now[14]))
    yaw_offset = float(yaw_of_quat(torso_q0) - yaw_of_quat(motion["ref_torso_quat"][0]))
    yaw_align_q = yaw_quat(np.array(yaw_offset, dtype=np.float32))

    prev_a = np.zeros(29, dtype=np.float32)

    def make_proprio(q, dq, pelvis_q, ang_vel, pa):
        return np.concatenate([
            q - policy.q0,
            dq * 0.2,
            ang_vel * 0.5,
            rotate_inv(pelvis_q, np.array([0.0, 0.0, -1.0], dtype=np.float32)),
            pa,
        ]).astype(np.float32)

    hist = np.tile(make_proprio(q_now, dq_now, imu_q, gyro, prev_a), (10, 1))
    F = len(motion["qpos"])
    print(f"[G1 Real] Starting 50 Hz NatyaMimic playback ({F} frames = {F*0.02:.1f}s, beat_lead={beat_lead_frames*20}ms)...")

    cos_max_tilt = np.cos(np.radians(max_tilt_deg))
    for t in range(F):
        if stop_flag["stop"]:
            break
        t_loop = time.perf_counter()
        q_now, dq_now, imu_q, gyro = read_robot()

        # Software tilt safety watchdog
        grav_b = rotate_inv(imu_q, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        if -grav_b[2] < cos_max_tilt:
            print(f"[E-STOP WATCHDOG] Tilt exceeded {max_tilt_deg} deg (grav_z={grav_b[2]:.3f}) — switching to passive damping!")
            break

        torso_q = imu_q if imu_on_torso else quat_mul(imu_q, waist_local_quat(q_now[12], q_now[13], q_now[14]))
        hist = np.vstack([hist[1:], make_proprio(q_now, dq_now, imu_q, gyro, prev_a)])

        f_ref = min(t + beat_lead_frames, F - 1)
        f_next = min(f_ref + 1, F - 1)
        goal = build_goal_vec(motion, f_ref, torso_q, yaw_align_q)
        raw_a = policy.act(hist.reshape(-1), goal)
        q_sp, applied_a = policy.targets_and_applied(raw_a, motion["qpos"][f_next, 7:])

        # Extra software clamp on step-to-step target jump for hardware safety
        q_sp = np.clip(q_sp, q_now - 0.8, q_now + 0.8)
        send_cmd(q_sp, policy.kp, policy.kd)
        prev_a = applied_a

        rem = policy.dt - (time.perf_counter() - t_loop)
        if rem > 0:
            time.sleep(rem)

    # Stage 3: Safe passive damping shutdown
    print("[G1 Real] Playback finished / stopped — engaging soft passive damping (kp=0, kd=4.0) for 1.0s.")
    q_end, _, _, _ = read_robot()
    for _ in range(50):
        send_cmd(q_end, np.zeros(29, dtype=np.float32), np.full(29, 4.0, dtype=np.float32))
        time.sleep(policy.dt)


def main():
    ap = argparse.ArgumentParser(description="Standalone pure-NumPy NatyaMimic deployment runner for Unitree G1 (29-DoF)")
    ap.add_argument("--policy_dir", type=Path, required=True, help="Directory with actor.npz and policy_spec.json")
    ap.add_argument("--clip_csv", type=Path, required=True, help="30 Hz retargeted Bharatanatyam motion CSV")
    ap.add_argument("--mode", choices=("mujoco", "unitree_sdk2"), default="mujoco")
    ap.add_argument("--scene_xml", type=Path, default=Path("assets/mujoco_menagerie/unitree_g1/scene_mjx.xml"))
    ap.add_argument("--iface", type=str, default="eth0", help="Network interface connected to Unitree G1 DDS")
    ap.add_argument("--beat_lead_frames", type=int, default=0, help="Predictive Beat-Lock lead in 20ms frames (2 = 40ms optimal)")
    ap.add_argument("--max_tilt_deg", type=float, default=35.0, help="Software watchdog tilt cutoff (degrees)")
    ap.add_argument("--imu_on_torso", action="store_true", help="Set if rt/lowstate IMU is torso-mounted instead of pelvis")
    args = ap.parse_args()

    policy = NatyaPolicy(args.policy_dir)
    motion = load_motion_csv_50hz(args.clip_csv, policy.q0)
    if args.mode == "mujoco":
        run_mujoco_dryrun(policy, motion, args.scene_xml, beat_lead_frames=args.beat_lead_frames)
    else:
        run_unitree_sdk2(
            policy, motion, args.iface,
            beat_lead_frames=args.beat_lead_frames,
            max_tilt_deg=args.max_tilt_deg,
            imu_on_torso=args.imu_on_torso,
        )


if __name__ == "__main__":
    main()
