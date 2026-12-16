#!/usr/bin/env python3
"""Headless GVHMR runner (no GUI, skips optional SMPL mesh rendering that requires SMPL_NEUTRAL.pkl)
plus numeric sanity check on extracted 3D SMPL-X trajectory."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import hydra
from hydra import initialize_config_module, compose

# Ensure GVHMR repo root is on path and CWD
GVHMR_ROOT = Path(__file__).resolve().parents[1] / "repos" / "GVHMR"
os.chdir(GVHMR_ROOT)
sys.path.insert(0, str(GVHMR_ROOT))

from hmr4d.configs import register_store_gvhmr
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hmr4d.utils.geo.hmr_cam import create_camera_sensor, estimate_K, get_bbx_xys_from_xyxy
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.utils.net_utils import detach_to_cpu
from hmr4d.utils.preproc import Extractor, Tracker, VitPoseExtractor
from hmr4d.utils.pylogger import Log
from hmr4d.utils.smplx_utils import make_smplx
from hmr4d.utils.video_io_utils import get_video_lwh, get_video_reader, get_writer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--save_pt", type=str, required=True)
    parser.add_argument("--sanity_json", type=str, required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--static_cam", action="store_true", default=True)
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    assert video_path.exists(), f"Video not found: {video_path}"
    length, width, height = get_video_lwh(video_path)
    Log.info(f"[Input] {video_path} -> L={length}, W={width}, H={height}, fps={args.fps}")
    Log.info(f"[GPU] {torch.cuda.get_device_name(0)}")

    with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
        overrides = [
            f"video_name={video_path.stem}",
            f"static_cam={args.static_cam}",
            "verbose=False",
            "use_dpvo=False",
            f"output_root={args.output_root}",
        ]
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=overrides)

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.preprocess_dir).mkdir(parents=True, exist_ok=True)
    paths = cfg.paths

    # Copy input video into cfg.video_path preserving exact frame count
    if not Path(cfg.video_path).exists() or get_video_lwh(video_path)[0] != get_video_lwh(cfg.video_path)[0]:
        shutil.copy2(video_path, cfg.video_path)
        Log.info(f"[Copy] {video_path} -> {cfg.video_path}")

    # Preprocess: YOLO bbox -> ViTPose -> HMR2 features
    with torch.no_grad():
        if not Path(paths.bbx).exists():
            Log.info("[Preprocess] Running YOLO tracker...")
            tracker = Tracker()
            bbx_xyxy = tracker.get_one_track(cfg.video_path).float()
            bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
            torch.save({"bbx_xyxy": bbx_xyxy, "bbx_xys": bbx_xys}, paths.bbx)
            del tracker
            torch.cuda.empty_cache()
        else:
            bbx_xys = torch.load(paths.bbx)["bbx_xys"]

        if not Path(paths.vitpose).exists():
            Log.info("[Preprocess] Running ViTPose...")
            vitpose_extractor = VitPoseExtractor()
            vitpose = vitpose_extractor.extract(cfg.video_path, bbx_xys)
            torch.save(vitpose, paths.vitpose)
            del vitpose_extractor
            torch.cuda.empty_cache()
        else:
            vitpose = torch.load(paths.vitpose)

        if not Path(paths.vit_features).exists():
            Log.info("[Preprocess] Running HMR2 feature extractor...")
            extractor = Extractor()
            vit_features = extractor.extract_video_features(cfg.video_path, bbx_xys)
            torch.save(vit_features, paths.vit_features)
            del extractor
            torch.cuda.empty_cache()

        # Build data dict for static camera
        L, W, H = get_video_lwh(cfg.video_path)
        R_w2c = torch.eye(3).repeat(L, 1, 1)
        K_fullimg = estimate_K(W, H).repeat(L, 1, 1)
        data = {
            "length": torch.tensor(L),
            "bbx_xys": torch.load(paths.bbx)["bbx_xys"],
            "kp2d": torch.load(paths.vitpose),
            "K_fullimg": K_fullimg,
            "cam_angvel": compute_cam_angvel(R_w2c),
            "f_imgseq": torch.load(paths.vit_features),
        }

        # Run GVHMR inference
        Log.info("[HMR4D] Running GVHMR inference (static_cam=True)...")
        model: DemoPL = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        tic = Log.sync_time()
        pred = model.predict(data, static_cam=True)
        pred = detach_to_cpu(pred)
        elapsed = Log.sync_time() - tic
        Log.info(f"[HMR4D] Done in {elapsed:.2f}s for {L} frames ({L/args.fps:.2f}s)")
        torch.save(pred, paths.hmr4d_results)

    # Save/copy to canonical path
    save_pt = Path(args.save_pt)
    save_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(paths.hmr4d_results, save_pt)
    Log.info(f"[Saved] {save_pt}")

    # Numeric sanity check
    sp = pred["smpl_params_global"]
    body_pose = sp["body_pose"].numpy()
    global_orient = sp["global_orient"].numpy()
    transl = sp["transl"].numpy()
    betas = sp["betas"].numpy()

    nan_counts = {
        k: int(np.isnan(v.numpy()).sum() + np.isinf(v.numpy()).sum())
        for k, v in sp.items()
    }
    assert sum(nan_counts.values()) == 0, f"NaNs/Infs in GVHMR output: {nan_counts}"

    # Compute joints via SmplxLite (Y-up in GVHMR global coords)
    with torch.no_grad():
        smplx_lite = make_smplx("supermotion_smpl24").cuda()
        joints = smplx_lite(
            global_orient=sp["global_orient"].cuda(),
            body_pose=sp["body_pose"].cuda(),
            betas=sp["betas"].cuda(),
            transl=sp["transl"].cuda(),
        ).cpu().numpy()  # (L, 24, 3), Y-up

    pelvis_y = joints[:, 0, 1]
    l_ankle_y = joints[:, 7, 1]
    r_ankle_y = joints[:, 8, 1]
    l_foot_y = joints[:, 10, 1]
    r_foot_y = joints[:, 11, 1]
    pelvis_vel = np.linalg.norm(np.diff(joints[:, 0], axis=0), axis=-1) * args.fps
    pose_vel = np.linalg.norm(np.diff(body_pose, axis=0), axis=-1) * args.fps

    sanity = {
        "video": str(video_path),
        "num_frames": int(L),
        "fps": float(args.fps),
        "duration_s": round(L / args.fps, 4),
        "shapes": {k: list(v.shape) for k, v in sp.items()},
        "nan_inf_counts": nan_counts,
        "pelvis_height_y_min_m": round(float(pelvis_y.min()), 4),
        "pelvis_height_y_max_m": round(float(pelvis_y.max()), 4),
        "pelvis_height_y_mean_m": round(float(pelvis_y.mean()), 4),
        "left_foot_height_std_m": round(float(l_foot_y.std()), 4),
        "right_foot_height_std_m": round(float(r_foot_y.std()), 4),
        "min_foot_height_y_m": round(float(min(l_foot_y.min(), r_foot_y.min())), 4),
        "pelvis_speed_max_m_s": round(float(pelvis_vel.max()), 4),
        "pelvis_speed_p99_m_s": round(float(np.percentile(pelvis_vel, 99)), 4),
        "body_pose_vel_max_rad_s": round(float(pose_vel.max()), 4),
        "body_pose_vel_p99_rad_s": round(float(np.percentile(pose_vel, 99)), 4),
        "betas_frame0": [round(float(x), 4) for x in (betas[0] if betas.ndim == 2 else betas)],
        "inference_time_s": round(float(elapsed), 2),
    }
    Path(args.sanity_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.sanity_json, "w") as f:
        json.dump(sanity, f, indent=2)
    print("=== GVHMR SANITY SUMMARY ===")
    print(json.dumps(sanity, indent=2))


if __name__ == "__main__":
    main()
