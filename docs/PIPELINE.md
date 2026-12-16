# Technical Pipeline Specification

This document records the exact coordinate conventions, file schemas, timestamp arithmetic, and IBM Spectrum LSF cluster engineering decisions verified directly from upstream source code (`NablaMimic`/`nablapo==0.1.0`, `NablaEngine==1.0.5`, `GMR`, `GVHMR`).

## 1. End-to-End Architecture

```mermaid
flowchart LR
    A["YouTube Video (1080p 30fps CFR)"] --> B["GVHMR (static_cam=True)"]
    B --> C["SMPL-X Global Params (930f, 30 Hz)"]
    C --> D["Headless GMR IK (unitree_g1 29-DoF)"]
    D --> E["Bharatanatyam Postproc (50 Hz + 1.0s Ramp)"]
    E --> F["30 Hz CSV (960x36, xyzw)"]
    F --> G["NablaMimic (NablaEngine sm_90, 2048 envs)"]
    G --> H["MuJoCo Warp Eval (lafan1_nominal_origin)"]
    H --> I["1080p 50fps EGL Render + Audio-Synced 3-Panel MP4"]
```

## 2. Exact Upstream Schema & Sync Contracts

### 2.1 NablaMimic Motion CSV Format (`nablapo/tasks/tracking/motion.py`)
- **Format:** Headerless comma-separated floats, shape `(N, 36)`.
- **Columns:** `[root_x, root_y, root_z, quat_x, quat_y, quat_z, quat_w, j_0, ..., j_28]`.
- **Quaternion convention:** `xyzw` in CSV (converted internally to MuJoCo `wxyz` via `raw[:, [6, 3, 4, 5]]`).
- **CRITICAL FPS Contract:** `load_lafan1()` hardcodes `fps_in = 30.0` and resamples to `fps_out = 50.0` via:
  ```python
  t_out = np.arange(0.0, (n - 1) / 30.0, 1.0 / 50.0)
  ```
  Therefore, our postprocessor exports `data/bharatanatyam_g1/bharatanatyam_alarippu.csv` at **exact 30.0 Hz** (`960` rows = `30` ramp frames + `930` dance frames), so `load_lafan1()` produces **exact 1,599 frames at 50.0 Hz (`31.98s`)** where frame `50` (`t = 1.000s`) aligns with `0.000 ms` drift to dance frame `0` and `work/audio_padded.wav` (`1.000s` leading silence + `31.00s` lossless 48 kHz PCM audio).

### 2.2 Exact 29-DoF Unitree G1 Joint Ordering
Verified identical across `GMR` (`g1_mocap_29dof.xml`) and `NablaMimic` (`mjlab_g1@menagerie-f3b6013`):

| Index | Joint Name | XML Limits (rad) | Default `q0` (rad) |
|---:|---|---|---:|
| 0–5 | `left_{hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll}_joint` | `[-2.53, 2.88]`, `[-0.52, 2.97]`, `[-2.76, 2.76]`, `[-0.09, 2.88]`, `[-0.87, 0.52]`, `[-0.26, 0.26]` | `-0.312, 0, 0, +0.669, -0.363, 0` |
| 6–11 | `right_{hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll}_joint` | symmetric (`hip_roll` `[-2.97, 0.52]`) | `-0.312, 0, 0, +0.669, -0.363, 0` |
| 12–14 | `waist_{yaw, roll, pitch}_joint` | `[-2.62, 2.62]`, `[-0.52, 0.52]`, `[-0.52, 0.52]` | `0, 0, 0` |
| 15–21 | `left_{shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw}_joint` | `[-3.09, 2.67]`, `[-1.59, 2.25]`, `[-2.62, 2.62]`, `[-1.05, 2.09]`, `[-1.97, 1.97]`, `[-1.61, 1.61]`, `[-1.61, 1.61]` | `+0.2, +0.2, 0, +0.6, 0, 0, 0` |
| 22–28 | `right_{shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw}_joint` | symmetric (`shoulder_roll` `[-2.25, 1.59]`) | `+0.2, -0.2, 0, +0.6, 0, 0, 0` |

### 2.3 Upstream Bugs Fixed in Our Headless Scripts
1. **GVHMR headless (`scripts/run_gvhmr_headless.py`):** Skips optional `render_incam` / `render_global` visualizations so only `SMPLX_NEUTRAL.npz` is required (no `SMPL_NEUTRAL.pkl` dependency).
2. **GMR headless (`scripts/retarget_gvhmr_headless.py`):**
   - Eliminates `RobotMotionViewer` GUI calls for headless LSF compute nodes.
   - Fixes `betas` / `expression` batch mismatch (`smplx.create(..., num_betas=B)` + batched zero `expression`).
   - Fixes upstream `gvhmr_to_robot.py` off-by-one loop bug (`i = 0; while True: i += 1`) that silently dropped frame 0.
   - Estimates dancer height directly from the standing neutral SMPL-X mesh (`1.628 m` vs GMR heuristic `1.557 m`).

## 3. IBM Spectrum LSF H100 Cluster Engineering

- **Queue & GPU pin:** `-q normal`, `-gpu "num=1:mode=exclusive_process:j_exclusive=yes:gmodel=NVIDIAH10080GBHBM3"`.
- **Memory units:** `LSF_UNIT_FOR_LIMITS=GB` (`rusage[mem=64]` = 64 GB).
- **Bad node exclusion:** `select[hname!='cccxc712' && hname!='cccxc709']` (`cccxc712` exhibited `CUDA_ERROR_UNKNOWN` in XLA stream executor).
- **CUDA toolkit pin:** `/opt/share/cuda-12.9` (`nvcc V12.9.86`), matching `nvidia-cuda-nvcc-cu12==12.9.86` in `NablaMimic/requirements-lock.txt`.
- **Zero `$HOME` cache pollution:** All caches (`XDG_CACHE_HOME`, `NABLAPO_DATA`, `HF_HOME`, `TORCH_HOME`, `WARP_CACHE_PATH`, `JAX_COMPILATION_CACHE_DIR`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `TMPDIR`) are redirected into `$WORK_DIR/.cache` and `$WORK_DIR/tmp` via `env/cluster_env.sh`.
- **Offscreen rendering:** `MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl` verified via `libEGL_nvidia.so.0`.
