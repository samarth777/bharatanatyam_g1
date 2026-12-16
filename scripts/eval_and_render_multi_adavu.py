#!/usr/bin/env python3
"""Track 2 Evaluator & Renderer: Deterministically evaluates ONE unified NablaMimic policy across
all 7 Bharatanatyam adavu clips (lafan1_nominal_origin in MuJoCo Warp), computes per-adavu
tracking errors & rhythm sync, exports the unified policy, and renders per-clip EGL videos."""

import argparse
import dataclasses
import json
import subprocess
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
from nablapo.tasks.tracking.env import BODIES, DT, gravity_b
from nablapo.tasks.tracking.evaluate import BIN, TERMS, summarize
from nablapo.tasks.tracking.task import scene_path


def make_multi_rollout(env, steps, act_apply):
    """Multi-clip deterministic rollout returning (summary_dict, qpos_all (T, N, 36), xpos_all (T, N, nb, 3))."""
    nb = steps // BIN + 1

    @jax.jit
    def run(actor, frames, key, tables):
        f = batched(env, tables)
        e = f["env"]
        n = frames.shape[0]
        k0, k1 = jax.random.split(key)
        state = f["reset"](jax.random.split(k0, n), frames)
        qpos0 = state.dx.qpos
        xpos0 = state.dx.xpos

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
            return (s2, alive, fall_t, cause, tsum, tbin, cbin, jerr, jabs), (s2.dx.qpos, s2.dx.xpos)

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
        (_, _, fall_t, cause, tsum, tbin, cbin, jerr, jabs), (qpos_seq, xpos_seq) = jax.lax.scan(
            body, init, (jnp.arange(steps), jax.random.split(k1, steps))
        )
        full_qpos = jnp.concatenate([qpos0[None], qpos_seq], axis=0)  # (steps+1, n, 36)
        full_xpos = jnp.concatenate([xpos0[None], xpos_seq], axis=0)  # (steps+1, n, nbody, 3)
        return dict(fall_t=fall_t, cause=cause, tsum=tsum, tbin=tbin, cbin=cbin, jerr=jerr, jabs=jabs), full_qpos, full_xpos

    return run


def render_clip_egl(xml_path: str, qpos_seq: np.ndarray, out_mp4: str, fps: float = 50.0, width: int = 960, height: int = 1080):
    m = mujoco.MjModel.from_xml_path(xml_path)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=height, width=width)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    quats = qpos_seq[min(50, len(qpos_seq) - 1):, 3:7]
    yaws = np.arctan2(2 * (quats[:, 0] * quats[:, 3] + quats[:, 1] * quats[:, 2]),
                      1 - 2 * (quats[:, 2] ** 2 + quats[:, 3] ** 2))
    cam.azimuth = (float(np.degrees(np.median(yaws))) + 162.0) % 360.0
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
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for q in qpos_seq:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        target_xy = 0.7 * cam_xy_mean + 0.3 * q[:2]
        cam.lookat[:] = [target_xy[0], target_xy[1], 0.78]
        renderer.update_scene(d, camera=cam, scene_option=opt)
        proc.stdin.write(renderer.render().tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    renderer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--out_render_dir", required=True)
    parser.add_argument("--out_policy_dir", required=True)
    args = parser.parse_args()

    jax_setup()
    run_dir = Path(args.run_dir)
    cfg = resolve(run_dir / "config.resolved.toml").config
    proto = load_protocol("lafan1_nominal_origin")
    task = registry.get(cfg.task.family)(cfg.task)
    lib = task.library()

    etask_cfg = dataclasses.replace(
        task.cfg,
        solver_iterations=int(proto["solver_iterations"]),
        physics=proto["physics"],
        ref_vel_point=proto["ref_vel_point"],
    )
    etask = type(task)(etask_cfg)
    env = etask.make_env(lib, eval_mode=True)
    etask.attach_physics(env, (len(env.starts),), train=False)

    spec = dataclasses.replace(actor_spec_for(env, cfg), precision="fp32")
    act_apply = actor_net.make(spec)[0]
    template = actor_net.init(jax.random.PRNGKey(0), spec)
    steps = int(env.lengths.max() - 1)
    rollout_fn = make_multi_rollout(env, steps, act_apply)
    starts = jnp.asarray(env.starts.astype(np.int32))
    eval_key = jax.random.PRNGKey(1)
    tables = env.tables()

    cks = light_checkpoints(run_dir)
    eval_cks = [(u, p) for u, p in cks if u > 0 and (u % 2000 == 0 or u == cks[-1][0])]
    best_summ = None
    best_data = None
    best_u = None
    curve = []
    for u, p in eval_cks:
        arrays, meta = checkpoint.read(p)
        actor = checkpoint.restore(arrays, "actor", template)
        with jax.default_matmul_precision("highest"):
            res_j, qpos_j, xpos_j = rollout_fn(actor, starts, eval_key, tables)
        res = jax.device_get(res_j)
        summ = summarize(res, env, env.lib_names)
        rec = {
            "update": int(meta["update"]),
            "wall_s": round(float(meta["wall_s"]), 1),
            "full_norm_return": round(float(summ["full_norm_return"]), 5),
            "failed_clips": int(summ["failed_clips"]),
            "alive_frac": round(float(summ["alive_frac"]), 4),
        }
        curve.append(rec)
        print(f"[Multi-Adavu Eval] {rec}")
        key = (-int(summ["failed_clips"]), float(summ["full_norm_return"]))
        if best_summ is None or key > (-int(best_summ["failed_clips"]), float(best_summ["full_norm_return"])):
            best_summ = {**summ, "update": int(meta["update"]), "wall_s": float(meta["wall_s"])}
            best_data = (np.asarray(jax.device_get(qpos_j)), np.asarray(jax.device_get(xpos_j)))
            best_u = int(meta["update"])

    qpos_all, xpos_all = best_data
    ref_qpos_np = np.asarray(env.ref_qpos)
    ref_bp_np = np.asarray(env.ref_body_pos)
    body_ids_np = np.asarray(env.body_ids)
    m_fk = mujoco.MjModel.from_xml_path(str(scene_path()))
    d_fk = mujoco.MjData(m_fk)
    l_body = m_fk.body("left_ankle_roll_link").id
    r_body = m_fk.body("right_ankle_roll_link").id

    render_dir = Path(args.out_render_dir)
    render_dir.mkdir(parents=True, exist_ok=True)
    per_clip_detailed = []
    for i, clip_name in enumerate(env.lib_names):
        st = int(env.starts[i])
        clen = int(env.lengths[i])
        q_sim = qpos_all[:clen, i]
        x_sim = xpos_all[:clen, i]
        q_ref = ref_qpos_np[st : st + clen]
        bp_ref = ref_bp_np[st : st + clen]
        bp_sim = x_sim[:, body_ids_np, :]

        j_err = np.abs(q_sim[:, 7:] - q_ref[:, 7:])
        r_err = np.linalg.norm(q_sim[:, :3] - q_ref[:, :3], axis=-1) * 100.0
        mpjpe = np.linalg.norm(bp_sim - bp_ref, axis=-1).mean() * 100.0
        rel_mpjpe = np.linalg.norm((bp_sim - bp_sim[:, 0:1]) - (bp_ref - bp_ref[:, 0:1]), axis=-1).mean() * 100.0

        lz = np.empty(clen, dtype=np.float32)
        rz = np.empty(clen, dtype=np.float32)
        for t in range(clen):
            d_fk.qpos[:] = q_sim[t]
            mujoco.mj_kinematics(m_fk, d_fk)
            lz[t] = float(d_fk.xpos[l_body, 2])
            rz[t] = float(d_fk.xpos[r_body, 2])

        npz_p = render_dir / f"{clip_name}_rollout.npz"
        np.savez(npz_p, fps=np.float64(50.0), qpos=q_sim.astype(np.float32),
                 left_foot_z_m=lz, right_foot_z_m=rz)

        # Render 960x1080 50fps EGL clip for side-by-side multi-adavu montage
        mp4_p = render_dir / f"{clip_name}_sim.mp4"
        render_clip_egl(str(scene_path()), q_sim, str(mp4_p), fps=50.0, width=960, height=1080)

        pc_raw = best_summ["per_clip"][i]
        per_clip_detailed.append({
            "clip": clip_name,
            "frames_50hz": clen,
            "duration_s": round(clen * DT, 2),
            "completed": bool(pc_raw["fall_s"] is None),
            "fall_s": pc_raw["fall_s"],
            "alive_frac": pc_raw["alive_frac"],
            "normalized_return": pc_raw["return"],
            "mean_joint_error_rad": round(float(j_err.mean()), 4),
            "max_joint_error_rad": round(float(j_err.max()), 4),
            "mean_root_pos_error_cm": round(float(r_err.mean()), 2),
            "final_root_drift_cm": round(float(r_err[-1]), 2),
            "mean_body_mpjpe_cm": round(float(mpjpe), 2),
            "mean_body_rel_mpjpe_cm": round(float(rel_mpjpe), 2),
            "rollout_npz": str(npz_p),
            "sim_mp4": str(mp4_p),
        })
        print(f"[Clip {clip_name}] ret={pc_raw['return']:.4f} fall={pc_raw['fall_s']} "
              f"jerr={j_err.mean():.4f} mpjpe={mpjpe:.2f}cm rel={rel_mpjpe:.2f}cm drift={r_err[-1]:.2f}cm")

    from nablapo.cli.export import export as export_policy
    export_policy(str(run_dir), args.out_policy_dir, update=best_u)

    out_obj = {
        "protocol": proto["name"],
        "num_clips": len(env.lib_names),
        "total_frames_50hz": int(sum(int(x) for x in env.lengths)),
        "total_duration_s": round(float(sum(int(x) for x in env.lengths)) * DT, 2),
        "best_update": best_u,
        "train_wall_clock_min": round(float(best_summ["wall_s"]) / 60.0, 2),
        "mean_normalized_return": round(float(best_summ["full_norm_return"]), 5),
        "failed_clips": int(best_summ["failed_clips"]),
        "mean_alive_frac": round(float(best_summ["alive_frac"]), 4),
        "exported_policy_dir": str(args.out_policy_dir),
        "checkpoint_curve": curve,
        "per_clip": per_clip_detailed,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out_obj, indent=2))
    print(f"[Saved] {args.out_json}")


if __name__ == "__main__":
    main()
