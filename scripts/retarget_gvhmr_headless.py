#!/usr/bin/env python3
"""Headless GVHMR -> Unitree G1 (29-DoF) retargeting using GMR.
Fixes upstream GMR bugs:
  1. Removes interactive GUI viewer (RobotMotionViewer) for 100% headless LSF execution.
  2. Fixes betas shape mismatch (GVHMR outputs 10-dim betas; GMR's load_gvhmr_pred_file padded to 16
     while smplx.create defaulted to num_betas=10).
  3. Fixes off-by-one bug in GMR's gvhmr_to_robot.py that dropped frame 0.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation as R
from smplx.joint_names import JOINT_NAMES

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import IK_CONFIG_DICT, ROBOT_XML_DICT
from general_motion_retargeting.utils.lafan_vendor import utils as lafan_utils


def load_gvhmr_clean(gvhmr_pt_path: Path, smplx_root: Path, src_fps: float = 30.0):
    pred = torch.load(gvhmr_pt_path, map_location="cpu")
    sp = pred["smpl_params_global"]

    body_pose = sp["body_pose"].detach().cpu().float()         # (N, 63)
    global_orient = sp["global_orient"].detach().cpu().float() # (N, 3)
    transl = sp["transl"].detach().cpu().float()               # (N, 3)
    betas_raw = sp["betas"].detach().cpu().float()             # (N, B) or (B,)

    num_frames = body_pose.shape[0]
    if betas_raw.ndim == 2:
        betas_mean = betas_raw.mean(dim=0)
    else:
        betas_mean = betas_raw
    num_betas = int(betas_mean.shape[-1])
    print(f"[GVHMR] Loaded {num_frames} frames, betas dim={num_betas}, betas[0]={float(betas_mean[0]):.4f}")

    body_model = smplx.create(
        str(smplx_root),
        model_type="smplx",
        gender="neutral",
        use_pca=False,
        num_betas=num_betas,
    )

    # Estimate actual human height from neutral standing SMPL-X mesh (head-to-heel)
    with torch.no_grad():
        tpose_out = body_model(
            betas=betas_mean.view(1, -1),
            global_orient=torch.zeros(1, 3),
            body_pose=torch.zeros(1, 63),
            transl=torch.zeros(1, 3),
            left_hand_pose=torch.zeros(1, 45),
            right_hand_pose=torch.zeros(1, 45),
            jaw_pose=torch.zeros(1, 3),
            leye_pose=torch.zeros(1, 3),
            reye_pose=torch.zeros(1, 3),
        )
        verts_t = tpose_out.vertices[0].numpy()
        mesh_height = float(verts_t[:, 1].max() - verts_t[:, 1].min())
        formula_height = float(1.66 + 0.1 * betas_mean[0].item())
        print(f"[SMPL-X] Standing mesh height={mesh_height:.3f}m (GMR formula={formula_height:.3f}m)")
        actual_human_height = mesh_height

        smplx_output = body_model(
            betas=betas_mean.view(1, -1).expand(num_frames, -1),
            expression=torch.zeros(num_frames, body_model.num_expression_coeffs),
            global_orient=global_orient,
            body_pose=body_pose,
            transl=transl,
            left_hand_pose=torch.zeros(num_frames, 45),
            right_hand_pose=torch.zeros(num_frames, 45),
            jaw_pose=torch.zeros(num_frames, 3),
            leye_pose=torch.zeros(num_frames, 3),
            reye_pose=torch.zeros(num_frames, 3),
            return_full_pose=True,
        )

    # Build per-frame dict matching GMR's get_gvhmr_data_offline_fast (Y-up -> Z-up rotation)
    g_orient_np = smplx_output.global_orient.detach().cpu().numpy()   # (N, 3)
    full_pose_np = smplx_output.full_pose.detach().cpu().numpy().reshape(num_frames, -1, 3)
    joints_np = smplx_output.joints.detach().cpu().numpy()            # (N, J, 3)
    joint_names = JOINT_NAMES[: len(body_model.parents)]
    parents = body_model.parents

    # Same Y-up -> Z-up transform as GMR's get_gvhmr_data_offline_fast
    rot_mat = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    rot_quat = R.from_matrix(rot_mat).as_quat(scalar_first=True)  # wxyz

    frames = []
    for f in range(num_frames):
        result = {}
        j_rots = []
        for idx, jname in enumerate(joint_names):
            if idx == 0:
                rot = R.from_rotvec(g_orient_np[f])
            else:
                rot = j_rots[parents[idx]] * R.from_rotvec(full_pose_np[f, idx])
            j_rots.append(rot)
            q_wxyz = rot.as_quat(scalar_first=True)
            q_zup = lafan_utils.quat_mul(rot_quat, q_wxyz)
            p_zup = joints_np[f, idx] @ rot_mat.T
            result[jname] = (p_zup, q_zup)
        frames.append(result)

    return frames, actual_human_height, src_fps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gvhmr_pt", type=str, required=True)
    parser.add_argument("--smplx_dir", type=str, required=True, help="Parent dir containing smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--out_npz", type=str, required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--ik_config", type=str, default=None, help="Optional custom GMR IK JSON config path")
    args = parser.parse_args()

    if args.ik_config is not None:
        ik_path = Path(args.ik_config).resolve()
        assert ik_path.exists(), f"IK config not found: {ik_path}"
        IK_CONFIG_DICT["smplx"]["unitree_g1"] = ik_path
        print(f"[GMR] Overriding IK config -> {ik_path}")

    frames, human_height, fps = load_gvhmr_clean(
        Path(args.gvhmr_pt), Path(args.smplx_dir), src_fps=args.fps
    )

    # Verify GMR G1 joint names
    xml_path = ROBOT_XML_DICT["unitree_g1"]
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    joint_names = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    assert len(joint_names) == 29, f"Expected 29 DoF, got {len(joint_names)}"

    retarget = GMR(
        actual_human_height=human_height,
        src_human="smplx",
        tgt_robot="unitree_g1",
    )

    qpos_list = []
    for i, frame_data in enumerate(frames):
        qpos = retarget.retarget(frame_data)
        qpos_list.append(np.array(qpos, dtype=np.float64))
        if (i + 1) % 100 == 0 or (i + 1) == len(frames):
            print(f"[GMR] Retargeted {i + 1}/{len(frames)} frames")

    qpos_arr = np.stack(qpos_list, axis=0)  # (N, 36): root_pos(3), root_rot_wxyz(4), dof_pos(29)
    assert not np.isnan(qpos_arr).any(), "NaN in GMR retarget output!"

    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        fps=np.float64(fps),
        root_pos=qpos_arr[:, :3],
        root_rot_wxyz=qpos_arr[:, 3:7],
        dof_pos=qpos_arr[:, 7:],
        joint_names=np.array(joint_names),
        actual_human_height=np.float64(human_height),
    )
    print(f"[Saved] {out_path} shape={qpos_arr.shape} fps={fps}")


if __name__ == "__main__":
    main()
