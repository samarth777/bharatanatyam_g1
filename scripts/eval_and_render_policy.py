#!/usr/bin/env python3
"""Phase 4: Deterministic evaluation of all 3 seeds on MuJoCo Warp (lafan1_nominal_origin),
full-trajectory biomechanical error metrics, CPU MuJoCo foot-contact force extraction,
winning-seed selection, and 1080p 50fps offscreen EGL rendering."""

import argparse
import dataclasses
import json
import os
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from nablapo.config import resolve
from nablapo.core import checkpoint
from nablapo.core.trainer import actor_spec_for, jax_setup
from nablapo.core.windows import batched
from nablapo.eval.runner import light_checkpoints, load_protocol
from nablapo.nets import actor as actor_net
from nablapo.tasks import registry
from nablapo.tasks.g1 import model as g1
from nablapo.tasks.tracking.env import BODIES, DT, TRACK_TERMS, gravity_b
from nablapo.tasks.tracking.evaluate import BIN, TERMS, summarize
from nablapo.tasks.tracking.task import scene_path


def make_detailed_rollout(env, steps, act_apply):
    """Exact match to nablapo.tasks.tracking.evaluate.make_rollout, also recording qpos, xpos, actions."""
    nb = steps // BIN + 1

    @jax.jit
    def run(actor, frames, key, tables):
        f = batched(env, tables)
        e = f["env"]
        n = frames.shape[0]
        k0, k1 = jax.random.split(key)
        state = f["reset"](jax.random.split(k0, n), frames)
        qpos0 = state.dx.qpos[0]
        xpos0 = state.dx.xpos[0]

        def body(c, xs):
            t, k = xs
            state, alive, fall_t, cause, tsum, tbin, cbin, jerr, jabs = c
            hist, goal = f["policy_obs"](state, jax.random.split(k, n))
            a = act_apply(actor, hist, goal)
            s2 = f["step"](state, a)
            _, terms = f["reward"](state, s2, a)
            tv = jnp.stack([terms[nm] for nm in TERMS], -1)
            rq = e.ref_qpos[s2.index]
            q = s2.dx.qpos
            dz = jnp.abs(q[:, 2] - rq[:, 2])
            dg = jnp.abs(jax.vmap(gravity_b)(q[:, 3:7])[:, 2] - jax.vmap(gravity_b)(rq[:, 3:7])[:, 2])
            term = f["terminated"](s2)
            am = alive[:, None]
            tsum = tsum + jnp.where(am, tv, 0.0)
            b = t // BIN
            tbin = tbin.at[:, b].add(jnp.where(am, tv, 0.0))
            cbin = cbin.at[:, b].add(alive)
            dj = q[:, 7:] - rq[:, 7:]
            jerr = jerr + jnp.where(am, dj, 0.0)
            jabs = jabs + jnp.where(am, jnp.abs(dj), 0.0)
            newfall = alive & term
            fall_t = jnp.where(newfall, t + 1, fall_t)
            cause = jnp.where(newfall, (dz > e.cfg.term_height) * 1 + (dg > e.cfg.term_tilt) * 2, cause)
            alive = alive & ~term & ~f["truncated"](s2)
            rec = (s2.dx.qpos[0], s2.dx.xpos[0], a[0])
            return (s2, alive, fall_t, cause, tsum, tbin, cbin, jerr, jabs), rec

        z = jnp.zeros
        init = (
            state,
            jnp.ones(n, bool),
            jnp.full(n, -1),
            jnp.zeros(n, jnp.int32),
            z((n, len(TERMS))),
            z((n, nb, len(TERMS))),
            z((n, nb)),
            z((n, env.nu)),
            z((n, env.nu)),
        )
        (_, _, fall_t, cause, tsum, tbin, cbin, jerr, jabs), (qpos_seq, xpos_seq, act_seq) = jax.lax.scan(
            body, init, (jnp.arange(steps), jax.random.split(k1, steps))
        )
        full_qpos = jnp.concatenate([qpos0[None], qpos_seq], axis=0)
        full_xpos = jnp.concatenate([xpos0[None], xpos_seq], axis=0)
        return (
            dict(fall_t=fall_t, cause=cause, tsum=tsum, tbin=tbin, cbin=cbin, jerr=jerr, jabs=jabs),
            full_qpos,
            full_xpos,
            act_seq,
        )

    return run


def compute_foot_contact_forces(m: mujoco.MjModel, qpos_seq: np.ndarray, act_seq: np.ndarray, env) -> dict:
    """Compute simulated foot-floor normal contact forces (left/right, in Newtons) and foot vertical
    impact velocities across the trajectory."""
    d = mujoco.MjData(m)
    floor_id = m.geom("floor").id
    l_geoms = {m.geom(f"left_foot{i}_collision").id for i in (1, 2, 3)}
    r_geoms = {m.geom(f"right_foot{i}_collision").id for i in (1, 2, 3)}
    l_body = m.body("left_ankle_roll_link").id
    r_body = m.body("right_ankle_roll_link").id

    T = len(qpos_seq)
    l_force_n = np.zeros(T, dtype=np.float32)
    r_force_n = np.zeros(T, dtype=np.float32)
    l_foot_z = np.zeros(T, dtype=np.float32)
    r_foot_z = np.zeros(T, dtype=np.float32)

    # Set initial state from frame 0 and step with exact same PD setpoints (4 x 5ms substeps)
    # Also compute Warp-aligned foot heights & downward impact impulses directly from qpos_seq
    ref_qpos = np.asarray(env.ref_qpos)
    action_scale = np.asarray(env.action_scale)
    ctrl_lo = np.asarray(env.ctrl_lo)
    ctrl_hi = np.asarray(env.ctrl_hi)
    residual = bool(env.cfg.residual_action)
    q0 = np.asarray(env.q0)

    d.qpos[:] = qpos_seq[0]
    d.qvel[:] = np.asarray(env.ref_qvel[0])
    mujoco.mj_forward(m, d)
    l_foot_z[0] = float(d.xpos[l_body, 2])
    r_foot_z[0] = float(d.xpos[r_body, 2])

    cforce = np.zeros(6, dtype=np.float64)
    cpu_qpos = np.zeros_like(qpos_seq)
    cpu_qpos[0] = d.qpos.copy()

    for t in range(len(act_seq)):
        nxt = min(t + 1, len(ref_qpos) - 1)
        base = ref_qpos[nxt, 7:] if residual else q0
        ctrl = np.clip(base + action_scale * act_seq[t], ctrl_lo, ctrl_hi)
        d.ctrl[:] = ctrl
        lf_max, rf_max = 0.0, 0.0
        for _ in range(g1.SUBSTEPS):
            mujoco.mj_step(m, d)
            lf_sub, rf_sub = 0.0, 0.0
            for ci in range(d.ncon):
                con = d.contact[ci]
                g1_id, g2_id = int(con.geom1), int(con.geom2)
                if g1_id != floor_id and g2_id != floor_id:
                    continue
                other = g2_id if g1_id == floor_id else g1_id
                if other in l_geoms or other in r_geoms:
                    mujoco.mj_contactForce(m, d, ci, cforce)
                    fn = abs(float(cforce[0]))  # normal force in contact frame
                    if other in l_geoms:
                        lf_sub += fn
                    else:
                        rf_sub += fn
            if lf_sub > lf_max:
                lf_max = lf_sub
            if rf_sub > rf_max:
                rf_max = rf_sub
        l_force_n[t + 1] = lf_max
        r_force_n[t + 1] = rf_max
        cpu_qpos[t + 1] = d.qpos.copy()

    # Exact foot heights from Warp rollout qpos_seq
    d_fk = mujoco.MjData(m)
    for t in range(T):
        d_fk.qpos[:] = qpos_seq[t]
        mujoco.mj_kinematics(m, d_fk)
        l_foot_z[t] = float(d_fk.xpos[l_body, 2])
        r_foot_z[t] = float(d_fk.xpos[r_body, 2])

    # Also compute open-loop CPU-vs-Warp agreement (sanity check!)
    cpu_vs_warp_root_err_cm = float(np.linalg.norm(cpu_qpos[:, :3] - qpos_seq[:, :3], axis=-1).mean() * 100.0)
    print(f"[ContactForces] Open-loop CPU vs Warp mean root diff: {cpu_vs_warp_root_err_cm:.2f} cm, "
          f"max L/R force: {l_force_n.max():.1f}N / {r_force_n.max():.1f}N")

    return {
        "left_foot_force_n": l_force_n,
        "right_foot_force_n": r_force_n,
        "left_foot_z_m": l_foot_z,
        "right_foot_z_m": r_foot_z,
        "cpu_vs_warp_root_err_cm": round(cpu_vs_warp_root_err_cm, 3),
    }


def render_1080p_egl(xml_path: str, qpos_seq: np.ndarray, out_mp4: str, fps: float = 50.0,
                     width: int = 1920, height: int = 1080):
    """Render clean 1080p 50fps offscreen EGL studio video via ffmpeg pipe (zero macro-block resizing!)."""
    m = mujoco.MjModel.from_xml_path(xml_path)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    d = mujoco.MjData(m)

    renderer = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    # Match front-3/4 studio camera orientation from dancer median yaw
    quats = qpos_seq[50:, 3:7]
    yaws = np.arctan2(
        2.0 * (quats[:, 0] * quats[:, 3] + quats[:, 1] * quats[:, 2]),
        1.0 - 2.0 * (quats[:, 2] ** 2 + quats[:, 3] ** 2),
    )
    med_yaw_deg = float(np.degrees(np.median(yaws)))
    cam.azimuth = (med_yaw_deg + 162.0) % 360.0
    cam.elevation = -10.0
    cam.distance = 2.65
    cam_xy_mean = np.median(qpos_seq[:, :2], axis=0)

    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)

    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:g}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i, q in enumerate(qpos_seq):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        target_xy = 0.7 * cam_xy_mean + 0.3 * q[:2]
        cam.lookat[:] = [target_xy[0], target_xy[1], 0.78]
        renderer.update_scene(d, camera=cam, scene_option=opt)
        rgb = renderer.render()
        proc.stdin.write(rgb.tobytes())
        if (i + 1) % 250 == 0 or (i + 1) == len(qpos_seq):
            print(f"[EGL 1080p Render] {i + 1}/{len(qpos_seq)} frames -> {out_mp4}")

    proc.stdin.close()
    ret = proc.wait()
    renderer.close()
    assert ret == 0, f"ffmpeg failed with exit code {ret}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="Seed run dirs (e.g. runs/bharatanatyam_s0 ...)")
    parser.add_argument("--protocol", default="lafan1_nominal_origin")
    parser.add_argument("--out_metrics_json", required=True)
    parser.add_argument("--out_video_raw", required=True)
    parser.add_argument("--out_kin_video_1080p", required=True)
    parser.add_argument("--out_best_rollout_npz", required=True)
    parser.add_argument("--out_winning_policy_dir", required=True)
    args = parser.parse_args()

    jax_setup()
    proto = load_protocol(args.protocol)
    gpu_name = jax.devices()[0].device_kind

    # Build shared evaluator once from first run's config
    run0 = Path(args.runs[0])
    cfg0 = resolve(run0 / "config.resolved.toml").config
    task0 = registry.get(cfg0.task.family)(cfg0.task)
    lib = task0.library()
    etask_cfg = dataclasses.replace(
        task0.cfg,
        solver_iterations=int(proto["solver_iterations"]),
        physics=proto["physics"],
        ref_vel_point=proto.get("ref_vel_point", task0.cfg.ref_vel_point),
    )
    etask = type(task0)(etask_cfg)
    env = etask.make_env(lib, eval_mode=True)
    etask.attach_physics(env, (len(env.starts),), train=False)

    spec = dataclasses.replace(actor_spec_for(env, cfg0), precision=proto.get("precision", "fp32"))
    act_apply = actor_net.make(spec)[0]
    steps = int(env.lengths.max() - 1)
    rollout_fn = make_detailed_rollout(env, steps, act_apply)
    starts = jnp.asarray(env.starts.astype(np.int32))
    eval_key = jax.random.PRNGKey(int(proto.get("seed", 1)))
    tables = env.tables()
    template = actor_net.init(jax.random.PRNGKey(0), spec)

    jnames = g1.joint_names(env.m)
    body_ids_np = np.asarray(env.body_ids)
    ref_qpos_np = np.asarray(env.ref_qpos)       # (1599, 36)
    ref_body_pos_np = np.asarray(env.ref_body_pos)  # (1599, 14, 3)

    seed_results = []
    best_rollout_data = None
    best_sort_key = None

    for run_str in args.runs:
        run_dir = Path(run_str)
        run_cfg = resolve(run_dir / "config.resolved.toml").config
        seed_id = int(run_cfg.run.seed)
        cks = light_checkpoints(run_dir)
        assert cks, f"No checkpoints found in {run_dir}"

        # Evaluate checkpoints (every 1000 updates + final checkpoint) to find best checkpoint per seed
        eval_cks = [(u, p) for u, p in cks if u > 0 and (u % 1000 == 0 or u == cks[-1][0])]
        best_ckpt_rec = None
        best_ckpt_rollout = None
        best_ckpt_path = None
        ckpt_curve = []

        for u, ckpt_path in eval_cks:
            arrays, meta = checkpoint.read(ckpt_path)
            actor = checkpoint.restore(arrays, "actor", template)
            with jax.default_matmul_precision("highest"):
                res_j, qpos_j, xpos_j, act_j = rollout_fn(actor, starts, eval_key, tables)
            res = jax.device_get(res_j)
            summ = summarize(res, env, env.lib_names)
            rec_short = {
                "update": int(meta["update"]),
                "wall_s": round(float(meta["wall_s"]), 1),
                "full_norm_return": round(float(summ["full_norm_return"]), 5),
                "failed_clips": int(summ["failed_clips"]),
                "alive_frac": round(float(summ["alive_frac"]), 4),
            }
            ckpt_curve.append(rec_short)
            print(f"[Eval seed={seed_id}] {rec_short}")
            score_key = (int(summ["failed_clips"]) == 0, float(summ["full_norm_return"]))
            if best_ckpt_rec is None or score_key > (best_ckpt_rec["failed_clips"] == 0, best_ckpt_rec["full_norm_return"]):
                best_ckpt_rec = {**summ, "update": int(meta["update"]), "wall_s": float(meta["wall_s"])}
                best_ckpt_rollout = (
                    np.asarray(jax.device_get(qpos_j)),
                    np.asarray(jax.device_get(xpos_j)),
                    np.asarray(jax.device_get(act_j)),
                )
                best_ckpt_path = ckpt_path

        # Compute full training wall-clock from run.jsonl (final logged wall_s)
        train_wall_s = best_ckpt_rec["wall_s"]
        final_update = cks[-1][0]
        rjsonl = run_dir / "run.jsonl"
        if rjsonl.exists():
            lines = [json.loads(ln) for ln in rjsonl.read_text().splitlines() if ln.strip()]
            for ln in reversed(lines):
                if "wall_s" in ln:
                    train_wall_s = float(ln["wall_s"])
                    final_update = int(ln.get("update", final_update))
                    break

        qpos_sim, xpos_sim, act_sim = best_ckpt_rollout
        T = min(len(qpos_sim), len(ref_qpos_np))
        qpos_sim = qpos_sim[:T]
        xpos_sim = xpos_sim[:T]
        ref_q = ref_qpos_np[:T]
        ref_bp = ref_body_pos_np[:T]

        # Joint errors (rad)
        j_abs_err = np.abs(qpos_sim[:, 7:] - ref_q[:, 7:])  # (T, 29)
        mean_joint_err = float(j_abs_err.mean())
        max_joint_err = float(j_abs_err.max())
        per_joint_mean = {jnames[i]: round(float(j_abs_err[:, i].mean()), 4) for i in range(29)}
        per_joint_max = {jnames[i]: round(float(j_abs_err[:, i].max()), 4) for i in range(29)}

        # Root position errors (cm)
        root_err_m = np.linalg.norm(qpos_sim[:, :3] - ref_q[:, :3], axis=-1)
        mean_root_err_cm = float(root_err_m.mean() * 100.0)
        final_root_drift_cm = float(root_err_m[-1] * 100.0)
        final_root_xy_drift_cm = float(np.linalg.norm(qpos_sim[-1, :2] - ref_q[-1, :2]) * 100.0)

        # Body MPJPE across 14 tracked bodies (cm)
        sim_bp = xpos_sim[:, body_ids_np, :]  # (T, 14, 3)
        body_err_m = np.linalg.norm(sim_bp - ref_bp, axis=-1)  # (T, 14)
        mean_body_mpjpe_cm = float(body_err_m.mean() * 100.0)
        # Also root-relative MPJPE (isolating pose accuracy from global XY drift)
        sim_bp_rel = sim_bp - sim_bp[:, 0:1, :]
        ref_bp_rel = ref_bp - ref_bp[:, 0:1, :]
        mean_body_rel_mpjpe_cm = float(np.linalg.norm(sim_bp_rel - ref_bp_rel, axis=-1).mean() * 100.0)

        per_body_mpjpe_cm = {BODIES[k]: round(float(body_err_m[:, k].mean() * 100.0), 2) for k in range(len(BODIES))}

        # Top 5 worst pose error timestamps (in seconds, excluding ramp < 1.0s)
        frame_pose_err = j_abs_err.mean(axis=1)
        dance_err = frame_pose_err.copy()
        dance_err[:50] = -1.0
        peak_frames = []
        tmp = dance_err.copy()
        for _ in range(5):
            idx = int(np.argmax(tmp))
            if tmp[idx] <= 0:
                break
            worst_j = int(np.argmax(j_abs_err[idx]))
            peak_frames.append({
                "frame": idx,
                "time_s": round(idx * DT, 2),
                "mean_joint_err_rad": round(float(frame_pose_err[idx]), 4),
                "worst_joint": jnames[worst_j],
                "worst_joint_err_rad": round(float(j_abs_err[idx, worst_j]), 4),
                "root_z_ref_m": round(float(ref_q[idx, 2]), 3),
                "root_err_cm": round(float(root_err_m[idx] * 100.0), 2),
            })
            tmp[max(0, idx - 50): min(T, idx + 51)] = -1.0  # 1s non-max suppression

        # Extract CPU MuJoCo foot contact forces for this seed (for rhythm audit)
        m_cpu, _ = g1.build_model(scene_path(), solver_iterations=int(proto["solver_iterations"]))
        contact_info = compute_foot_contact_forces(m_cpu, qpos_sim, act_sim, env)

        # Save per-seed rollout NPZ for rhythm audit
        seed_npz = Path(args.out_best_rollout_npz).parent / f"seed_{seed_id}_rollout.npz"
        np.savez(
            seed_npz,
            fps=np.float64(50.0),
            qpos=qpos_sim.astype(np.float32),
            ref_qpos=ref_q.astype(np.float32),
            left_foot_force_n=contact_info["left_foot_force_n"],
            right_foot_force_n=contact_info["right_foot_force_n"],
            left_foot_z_m=contact_info["left_foot_z_m"],
            right_foot_z_m=contact_info["right_foot_z_m"],
        )

        entry = {
            "seed": seed_id,
            "run_dir": str(run_dir),
            "gpu_model": gpu_name,
            "train_wall_clock_s": round(train_wall_s, 1),
            "train_wall_clock_min": round(train_wall_s / 60.0, 2),
            "final_update": int(final_update),
            "best_checkpoint": str(best_ckpt_path),
            "best_checkpoint_update": int(best_ckpt_rec["update"]),
            "completed_full_clip": bool(best_ckpt_rec["failed_clips"] == 0 and best_ckpt_rec["alive_frac"] >= 0.9999),
            "fall_count": int(best_ckpt_rec["failed_clips"]),
            "alive_frac": round(float(best_ckpt_rec["alive_frac"]), 4),
            "normalized_return": round(float(best_ckpt_rec["full_norm_return"]), 5),
            "mean_joint_error_rad": round(mean_joint_err, 4),
            "max_joint_error_rad": round(max_joint_err, 4),
            "mean_root_pos_error_cm": round(mean_root_err_cm, 2),
            "final_root_drift_cm": round(final_root_drift_cm, 2),
            "final_root_xy_drift_cm": round(final_root_xy_drift_cm, 2),
            "mean_body_mpjpe_cm": round(mean_body_mpjpe_cm, 2),
            "mean_body_rel_mpjpe_cm": round(mean_body_rel_mpjpe_cm, 2),
            "cpu_vs_warp_root_err_cm": contact_info["cpu_vs_warp_root_err_cm"],
            "reward_terms_alive": {k: round(float(v), 4) for k, v in best_ckpt_rec["term_frac_alive"].items()},
            "per_body_mpjpe_cm": per_body_mpjpe_cm,
            "top_error_joints": sorted(
                [{"joint": k, "mean_err_rad": per_joint_mean[k], "max_err_rad": per_joint_max[k]} for k in jnames],
                key=lambda x: -x["mean_err_rad"],
            )[:10],
            "peak_error_timestamps": peak_frames,
            "checkpoint_curve": ckpt_curve,
            "rollout_npz": str(seed_npz),
        }
        seed_results.append(entry)

        # Selection criteria: 0 falls first, then highest normalized_return, then lowest final_root_drift_cm
        sel_key = (entry["completed_full_clip"], -entry["fall_count"], entry["normalized_return"], -entry["final_root_drift_cm"])
        if best_sort_key is None or sel_key > best_sort_key:
            best_sort_key = sel_key
            best_rollout_data = (entry, qpos_sim, ref_q, contact_info)

    best_entry, best_qpos, best_ref_qpos, best_contact = best_rollout_data
    print(f"\n=== WINNING SEED: seed={best_entry['seed']} (update={best_entry['best_checkpoint_update']}, "
          f"return={best_entry['normalized_return']}, falls={best_entry['fall_count']}, "
          f"root_drift={best_entry['final_root_drift_cm']}cm) ===")

    # Save canonical winning rollout NPZ
    np.savez(
        args.out_best_rollout_npz,
        fps=np.float64(50.0),
        seed=np.int32(best_entry["seed"]),
        qpos=best_qpos.astype(np.float32),
        ref_qpos=best_ref_qpos.astype(np.float32),
        left_foot_force_n=best_contact["left_foot_force_n"],
        right_foot_force_n=best_contact["right_foot_force_n"],
        left_foot_z_m=best_contact["left_foot_z_m"],
        right_foot_z_m=best_contact["right_foot_z_m"],
    )

    # Export winning policy release bundle (actor.npz + policy_spec.json)
    from nablapo.cli.export import export as export_policy
    export_policy(best_entry["run_dir"], args.out_winning_policy_dir, update=best_entry["best_checkpoint_update"])
    best_entry["exported_policy_dir"] = str(args.out_winning_policy_dir)

    # Save metrics JSON (rhythm_audit.py will enrich it with beat-to-stamp latency for all seeds)
    out_obj = {
        "protocol": proto["name"],
        "clip": env.lib_names[0],
        "num_frames_50hz": int(len(best_qpos)),
        "duration_s": round(len(best_qpos) * DT, 2),
        "best_seed": best_entry["seed"],
        "best_summary": best_entry,
        "seeds": seed_results,
    }
    Path(args.out_metrics_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_metrics_json, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Saved] {args.out_metrics_json}")

    # Render clean 1080p 50fps offscreen EGL videos (both Policy Sim AND matching 1080p Kinematic Ref for 3-panel!)
    xml_str = str(scene_path())
    render_1080p_egl(xml_str, best_qpos, args.out_video_raw, fps=50.0, width=1920, height=1080)
    render_1080p_egl(xml_str, best_ref_qpos, args.out_kin_video_1080p, fps=50.0, width=1920, height=1080)


if __name__ == "__main__":
    main()
