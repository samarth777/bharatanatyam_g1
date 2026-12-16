#!/usr/bin/env python3
"""Track 4A: Beat-Locked Predictive Phase-Lead Study (Real Closed-Loop MuJoCo Warp Rollouts).

Tests predictive rhythm-phase lead compensation (dt_lead in {0, 20, 30, 40, 60} ms) applied to
the reference goal trajectory during closed-loop deterministic MuJoCo Warp rollouts of the trained
NablaMimic policy, measuring the exact Pareto tradeoff between:
  - Beat-to-stamp latency (median signed & absolute ms vs librosa HPSS mridangam/nattuvangam beats)
  - Balance stability (fall_count, alive_frac)
  - Whole-body tracking accuracy (normalized_return, mean_joint_error_rad, body MPJPE)
"""

import argparse
import dataclasses
import json
import os
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from nablapo.config import resolve
from nablapo.core import checkpoint
from nablapo.core.trainer import actor_spec_for, jax_setup
from nablapo.eval.runner import light_checkpoints, load_protocol
from nablapo.nets import actor as actor_net
from nablapo.tasks import registry
from nablapo.tasks.tracking import motion
from nablapo.tasks.tracking.env import BODIES, DT
from nablapo.tasks.tracking.evaluate import summarize
from nablapo.tasks.tracking.task import scene_path

# Reuse our exact detailed rollout helper
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_and_render_policy import make_detailed_rollout


def make_phase_lead_csv(src_csv: Path, dst_csv: Path, lead_ms: float):
    """Create a 30.0 Hz CSV shifted forward by lead_ms (so the controller anticipates each beat
    by lead_ms, compensating for physical PD + contact settling lag)."""
    raw = np.loadtxt(src_csv, delimiter=",")  # (N, 36): pos(3), quat_xyzw(4), dof(29)
    n = len(raw)
    t_orig = np.arange(n, dtype=np.float64) / 30.0
    t_query = np.clip(t_orig + lead_ms / 1000.0, 0.0, t_orig[-1])

    pos_new = CubicSpline(t_orig, raw[:, :3], axis=0)(t_query)
    dof_new = CubicSpline(t_orig, raw[:, 7:], axis=0)(t_query)
    q_orig = raw[:, 3:7].copy()
    q_orig /= np.linalg.norm(q_orig, axis=-1, keepdims=True)
    for i in range(1, n):
        if np.dot(q_orig[i], q_orig[i - 1]) < 0:
            q_orig[i] = -q_orig[i]
    q_new = Slerp(t_orig, R.from_quat(q_orig))(t_query).as_quat()

    out = np.concatenate([pos_new, q_new, dof_new], axis=1)
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(dst_csv, out, delimiter=",", fmt="%.8f")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--src_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--leads_ms", type=float, nargs="+", default=[0.0, 20.0, 30.0, 40.0, 60.0])
    args = parser.parse_args()

    jax_setup()
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = resolve(run_dir / "config.resolved.toml").config
    proto = load_protocol("lafan1_nominal_origin")
    cks = dict(light_checkpoints(run_dir))
    best_u = max(cks)
    arrays, meta = checkpoint.read(cks[best_u])

    # Load unshifted reference (lead=0) as ground-truth time-aligned audio reference
    ref_m = mujoco.MjModel.from_xml_path(str(scene_path()))
    src_csv = Path(args.src_csv)
    lib0 = motion.load_lafan1(src_csv.parent, [src_csv.stem], ref_m, BODIES, fps_out=50.0)
    gt_ref_qpos = np.asarray(lib0.qpos)
    gt_ref_bp = np.asarray(lib0.body_pos)

    d_fk = mujoco.MjData(ref_m)
    l_body = ref_m.body("left_ankle_roll_link").id
    r_body = ref_m.body("right_ankle_roll_link").id

    results = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as tmpd:
        for lead_ms in args.leads_ms:
            lead_dir = Path(tmpd) / f"lead_{int(lead_ms)}ms"
            lead_csv = lead_dir / f"{src_csv.stem}.csv"
            make_phase_lead_csv(src_csv, lead_csv, lead_ms)

            # Build evaluation env on shifted reference (policy tracks lead-shifted reference!)
            task_cfg = dataclasses.replace(
                cfg.task,
                data_dir=str(lead_dir),
                solver_iterations=int(proto["solver_iterations"]),
                physics=proto["physics"],
                ref_vel_point=proto["ref_vel_point"],
            )
            task = registry.get(task_cfg.family)(task_cfg)
            lib_lead = task.library()
            env = task.make_env(lib_lead, eval_mode=True)
            task.attach_physics(env, (len(env.starts),), train=False)

            spec = dataclasses.replace(actor_spec_for(env, cfg), precision="fp32")
            act_apply = actor_net.make(spec)[0]
            template = actor_net.init(jax.random.PRNGKey(0), spec)
            actor = checkpoint.restore(arrays, "actor", template)

            steps = int(env.lengths.max() - 1)
            rollout_fn = make_detailed_rollout(env, steps, act_apply)
            starts = jnp.asarray(env.starts.astype(np.int32))
            eval_key = jax.random.PRNGKey(1)

            with jax.default_matmul_precision("highest"):
                res_j, qpos_j, xpos_j, _ = rollout_fn(actor, starts, eval_key, env.tables())
            res = jax.device_get(res_j)
            summ = summarize(res, env, env.lib_names)
            qpos_sim = np.asarray(jax.device_get(qpos_j))
            xpos_sim = np.asarray(jax.device_get(xpos_j))

            T = min(len(qpos_sim), len(gt_ref_qpos))
            qpos_sim = qpos_sim[:T]
            xpos_sim = xpos_sim[:T]
            body_ids_np = np.asarray(env.body_ids)

            # Extract foot heights for librosa rhythm audit
            lz = np.empty(T, dtype=np.float32)
            rz = np.empty(T, dtype=np.float32)
            for t in range(T):
                d_fk.qpos[:] = qpos_sim[t]
                mujoco.mj_kinematics(ref_m, d_fk)
                lz[t] = float(d_fk.xpos[l_body, 2])
                rz[t] = float(d_fk.xpos[r_body, 2])

            npz_path = out_dir / f"lead_{int(lead_ms)}ms_rollout.npz"
            np.savez(npz_path, fps=np.float64(50.0), qpos=qpos_sim.astype(np.float32),
                     left_foot_z_m=lz, right_foot_z_m=rz)

            # Compare against BOTH shifted target (normalized_return) and unshifted ground-truth audio time!
            gt_jerr = float(np.abs(qpos_sim[:, 7:] - gt_ref_qpos[:T, 7:]).mean())
            gt_mpjpe_cm = float(np.linalg.norm(xpos_sim[:, body_ids_np, :] - gt_ref_bp[:T], axis=-1).mean() * 100.0)
            gt_root_drift_cm = float(np.linalg.norm(qpos_sim[-1, :3] - gt_ref_qpos[T - 1, :3]) * 100.0)

            rec = {
                "lead_ms": float(lead_ms),
                "fall_count": int(summ["failed_clips"]),
                "alive_frac": round(float(summ["alive_frac"]), 4),
                "normalized_return_vs_cmd": round(float(summ["full_norm_return"]), 5),
                "mean_joint_err_vs_gt_rad": round(gt_jerr, 4),
                "mean_body_mpjpe_vs_gt_cm": round(gt_mpjpe_cm, 2),
                "final_root_drift_vs_gt_cm": round(gt_root_drift_cm, 2),
                "rollout_npz": str(npz_path),
            }
            print(f"[Beat-Lock lead={lead_ms:4.0f}ms] {rec}")
            results.append(rec)

    out_json = out_dir / "beat_lock_study.json"
    out_json.write_text(json.dumps({
        "run_dir": str(run_dir),
        "checkpoint_update": int(best_u),
        "sweep": results,
    }, indent=2))
    print(f"[Saved] {out_json}")


if __name__ == "__main__":
    main()
