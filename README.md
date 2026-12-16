# NatyaMimic: End-to-End Bharatanatyam Humanoid Dance on Unitree G1

**Project Website:** [https://samarth777.github.io/bharatanatyam_g1/](https://samarth777.github.io/bharatanatyam_g1/)

An end-to-end monocular-video-to-physics-policy pipeline that teaches a simulated **29-DoF Unitree G1 humanoid robot** to perform classical Indian **Bharatanatyam** (*Tisra Alarippu* pure-*nritta* finale) with exact audio-visual beat alignment using **GVHMR**, **GMR**, and **NablaMimic** (`NablaEngine` differentiable physics + MuJoCo Warp) on an **IBM Spectrum LSF NVIDIA H100 80GB** cluster.

---

## Visual Showcase (3-Panel Physics Policy vs. Kinematic Reference vs. Dancer)

| Deep *Araimandi* Half-Squat (`t = 5.0 s`) | *Natyarambhe* Arm Extension & Stance (`t = 15.0 s`) |
| :---: | :---: |
| ![3-Panel Araimandi](media/final_3panel_araimandi.jpg) | ![3-Panel Natyarambhe](media/final_3panel_natyarambhe.jpg) |

---

## Pipeline Overview

```mermaid
flowchart LR
    V["Monocular Video\n(1080p 30fps CFR + 48kHz Audio)"] --> GVHMR["Phase 1: GVHMR\n(Static-Cam 3D SMPL-X)"]
    GVHMR --> GMR["Phase 2: Headless GMR\n(29-DoF Unitree G1 IK)"]
    GMR --> PP["Bharatanatyam Postproc\n(Smooth, 2% Limit Margin,\nFK Floor Align, 1.0s Ramp)"]
    PP --> NM["Phase 3: NablaMimic\n(2048 Envs, NablaEngine sm_90,\n3-Seed Parallel H100 Sweep)"]
    NM --> EV["Phase 4: MuJoCo Warp Eval\n(lafan1_nominal_origin +\nLibrosa Rhythm Audit +\n1080p 50fps 3-Panel Render)"]
```

### Key Engineering Contributions
- **Exact 1:1 Audio-Visual Sync (`0.000 ms` drift):** Verified from `nablapo/tasks/tracking/motion.py` that `load_lafan1()` resamples input CSVs assuming `fps_in = 30.0 -> fps_out = 50.0`. Our pipeline normalizes video to exact 30.0 fps CFR, prepends a `1.000 s` minimum-jerk *Samapada* standing ramp matched to `1.000 s` leading silence in `work/audio_padded.wav`, and exports a 960-row 30.0 Hz CSV (`xyzw` root quaternion) yielding exact `1,599` frames at `50.0 Hz` (`31.98 s`).
- **Headless Upstream Fixes:** Clean headless runners for both GVHMR (`scripts/run_gvhmr_headless.py`, requiring only `SMPLX_NEUTRAL.npz`) and GMR (`scripts/retarget_gvhmr_headless.py`, fixing upstream `betas`/`expression` batch mismatch and frame-0 drop).
- **Bharatanatyam-Aware Postprocessing (`scripts/postprocess_bharatanatyam_g1.py`):** Savitzky-Golay (`w=5, p=2`) jitter removal preserving sharp *tattadavu* stamps, 2% joint-limit safety clamping + saturation audit, exact Menagerie G1 FK ground-plane alignment (`foot_min_z` p05 = `0.000 m`), and *Anjali* hand-hand self-collision clearance (`329 -> 90` frames).
- **Zero `$HOME` Cache Pollution on LSF:** Fully offline-safe cache isolation (`env/cluster_env.sh`), CUDA `12.9.86` alignment, pinned `NVIDIAH10080GBHBM3` (`sm_90`) build/train parity, and automated unhealthy-node exclusion.

---

## Results

### Phase 3B & 4: Parallel 3-Seed Evaluation (`lafan1_nominal_origin`, MuJoCo Warp, Deterministic)

All 3 seeds trained concurrently on **1x NVIDIA H100 80GB HBM3** (`2048` envs/update, `5,000` updates, ~21 min each) and completed the full **31.98 s (1,599-frame)** clip with **zero falls**:

| Seed | GPU Model | Best Ckpt / Wall Time | Falls / Alive | Norm. Return | Mean / Max Joint Err (rad) | Mean Root Err (cm) | Final Root Drift (cm) | Body MPJPE Global / Rel (cm) | Beat-to-Stamp Latency (med abs / signed ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | H100 80GB HBM3 | `3000` / `21.6 min` (`13.0m` to best) | `0` / `100%` | `0.96143` | `0.0496` / `0.6228` | `3.86` | `12.24` | `4.43` / `1.45` | `66.7` / `+13.3 ms` (`35/35`) |
| 1 | H100 80GB HBM3 | `5000` / `21.5 min` | `0` / `100%` | `0.96273` | `0.0432` / `1.8931` | `3.96` | `15.95` | `4.30` / `1.29` | `66.7` / `+32.0 ms` (`33/33`) |
| **2 (Winner)** | **H100 80GB HBM3** | **`5000` / `21.2 min`** | **`0` / `100%`** | **`0.96376`** | **`0.0449` / `0.8376`** | **`3.18`** | **`6.18`** (`4.10` XY) | **`3.67` / `1.34`** | **`82.0` / `+26.7 ms` (`32/33`)** |

- **Winning Checkpoint:** `runs/bharatanatyam_s2/ckpt/actor_005000.npz` (exported to `outputs/winning_policy/` via `nablapo-export-policy`).
- **Reward Breakdown (Seed 2):** `body_pos = 0.9917`, `body_ori = 0.9665`, `body_lin_vel = 0.9566`, `body_ang_vel = 0.9657`, `root_pos = 0.9868`, `root_ori = 0.9960`, `joint_limit = -0.0000`.
- **Rhythm Alignment:** 97–100% of closed-loop simulated foot stamps match detected *mridangam*/*nattuvangam* percussive onsets (`librosa.onset.onset_detect` on HPSS percussive track), with median signed latency of `+13.3` to `+32.0 ms` (~1 control step at 50 Hz).

### Phase 1 & 2 Verification
- **GVHMR Extraction (`results/gvhmr_sanity.json`):** `930` frames @ `30.0 fps` (`31.00 s`), `0` NaNs/Infs, `1.41 s` H100 inference, pelvis height `[0.617, 1.050] m`, min foot height `0.0038 m`.
- **Retargeting & Feasibility (`results/retarget_audit.json`):** `1,599` frames @ `50.0 Hz` (`31.98 s` incl. `1.0 s` *Samapada* ramp), `foot_min_z` p05 = `0.0000 m` (min `-0.0020 m`), `0%` hip saturation. See [docs/BIOMECHANICS.md](docs/BIOMECHANICS.md) for the full bottleneck report.

---

## Repository Structure

```text
bharatanatyam_g1/
├── configs/
│   └── bharatanatyam_tracking.toml       # NablaMimic v2+continuation config (2048 envs, origin vel)
├── data/
│   └── bharatanatyam_g1/
│       └── bharatanatyam_alarippu.csv    # 960x36 (30 Hz) postprocessed G1 reference for NablaMimic
├── docs/
│   ├── PIPELINE.md                       # Coordinate conventions, CSV schema, LSF engineering notes
│   └── BIOMECHANICS.md                   # Bharatanatyam kinematic saturation, tracking error & sim-to-real
├── env/
│   └── cluster_env.sh                    # Shared login/compute environment & cache isolation
├── jobs/                                 # Reproducible IBM Spectrum LSF H100 job scripts (Phases 0-4)
├── media/                                # Verification stills (2-panel preview & final 3-panel showcase)
├── results/
│   ├── gvhmr_sanity.json                 # Phase 1 numeric sanity report
│   ├── retarget_audit.json               # Phase 2 joint-limit, floor-contact & self-collision audit
│   ├── stage_a_eval.json                 # Phase 3A deterministic MuJoCo Warp evaluation curve
│   └── eval_metrics.json                 # Phase 4 3-seed deterministic eval & rhythm alignment metrics
├── scripts/                              # Headless GVHMR, GMR, postproc, EGL render, eval & rhythm scripts
├── CITATION.cff
├── LICENSE
└── Makefile
```

---

## Reproducing the Pipeline (IBM Spectrum LSF)

1. Place licensed `SMPLX_NEUTRAL.npz` at `assets/body_models/smplx/SMPLX_NEUTRAL.npz`.
2. Build environments on H100: `make phase0` then `make phase0-verify`.
3. Download & normalize input video on login node (`input/bharatanatyam.mp4`, `work/input_cfr.mp4`, `work/audio_padded.wav`).
4. Run Phases 1–4 via LSF:
   ```bash
   make phase1          # GVHMR 3D SMPL-X extraction
   make phase2          # Headless GMR + Bharatanatyam postproc + EGL preview
   make phase3-sanity   # Fast 8.5-min sanity diagnostic
   make phase3-sweep    # Parallel 3-seed H100 training (5,000 updates each)
   make phase4          # Deterministic Warp eval, rhythm audit & 1080p EGL render
   ```

## Acknowledgments
Built on [NablaMimic / nablapo](https://github.com/sailab-ai/NablaMimic), [GMR](https://github.com/YanjieZe/GMR), [GVHMR](https://github.com/zju3dv/GVHMR), and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`unitree_g1`).
