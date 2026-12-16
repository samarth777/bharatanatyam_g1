# NatyaMimic: End-to-End Bharatanatyam Humanoid Dance on Unitree G1

An end-to-end monocular-video-to-physics-policy pipeline that teaches a simulated **29-DoF Unitree G1 humanoid robot** to perform classical Indian **Bharatanatyam** (*Tisra Alarippu* pure-*nritta* finale) with exact audio-visual beat alignment using **GVHMR**, **GMR**, and **NablaMimic** (`NablaEngine` differentiable physics + MuJoCo Warp) on an **IBM Spectrum LSF NVIDIA H100 80GB** cluster.

---

## Visual Preview (Phase 2 Kinematic Reference)

| Deep *Araimandi* Half-Squat (`t = 5.0 s`) | *Natyarambhe* Arm Extension & Stance (`t = 15.0 s`) |
| :---: | :---: |
| ![Araimandi Preview](media/preview_araimandi.jpg) | ![Natyarambhe Preview](media/preview_natyarambhe.jpg) |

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
│   └── BIOMECHANICS.md                   # Bharatanatyam kinematic saturation & sim-to-real analysis
├── env/
│   └── cluster_env.sh                    # Shared login/compute environment & cache isolation
├── jobs/
│   ├── _bsub_template.sh                 # Reusable 1x H100 80GB HBM3 LSF template
│   ├── 00_build_nablamimic.lsf           # NablaMimic + MuJoCo Warp + NablaEngine env build
│   ├── 00_build_gvhmr_gmr.lsf            # Isolated GVHMR (py3.10) & GMR (py3.12) builds
│   ├── 00_verify_nablamimic.lsf          # JAX/Warp/EGL verification & NablaEngine sm_90 compile
│   ├── 01_run_gvhmr.lsf                  # Phase 1: 3D SMPL-X extraction on H100
│   ├── 02_retarget_and_preview.lsf       # Phase 2: Headless GMR + postproc + EGL preview
│   ├── 03a_train_sanity.lsf              # Phase 3A: Fast single-GPU diagnostic (~8.5 min)
│   ├── 03b_train_seed{0,1,2}.lsf         # Phase 3B: Parallel 3-seed H100 sweep (5,000 updates)
│   └── 04_eval_and_render.lsf            # Phase 4: Deterministic Warp eval, rhythm audit & 1080p render
├── media/                                # Verification stills from kinematic preview
├── results/
│   ├── gvhmr_sanity.json                 # Phase 1 numeric sanity report
│   ├── retarget_audit.json               # Phase 2 joint-limit, floor-contact & self-collision audit
│   └── stage_a_eval.json                 # Phase 3A deterministic MuJoCo Warp evaluation curve
├── scripts/
│   ├── run_gvhmr_headless.py             # Headless GVHMR inference + sanity audit
│   ├── retarget_gvhmr_headless.py        # Headless GMR retargeter (betas & frame-0 fixes)
│   ├── postprocess_bharatanatyam_g1.py   # Smoothing, 50Hz resample, limits, FK floor, ramp, collision
│   ├── render_kinematic_preview.py       # Offscreen EGL MuJoCo renderer
│   ├── eval_and_render_policy.py         # 3-seed Warp evaluator, contact forces, policy export & 1080p render
│   └── rhythm_audit.py                   # Librosa percussive onset vs simulated foot-stamp latency
├── CITATION.cff
├── LICENSE
└── Makefile
```

---

## Results

### Phase 1 & 2 Verification
- **GVHMR Extraction (`results/gvhmr_sanity.json`):** `930` frames @ `30.0 fps` (`31.00 s`), `0` NaNs/Infs, `1.41 s` H100 inference, pelvis height `[0.617, 1.050] m`, min foot height `0.0038 m`.
- **Retargeting & Feasibility (`results/retarget_audit.json`):** `1,599` frames @ `50.0 Hz` (`31.98 s` incl. `1.0 s` *Samapada* ramp), `foot_min_z` p05 = `0.0000 m` (min `-0.0020 m`), `0%` hip saturation; primary bottlenecks are `shoulder_roll` (*Anjali*) and `ankle_roll`/`ankle_pitch` (*Araimandi*).

### Phase 3A: Single-GPU Sanity Diagnostic (`lafan1_nominal_origin`, H100 80GB)
| Update | Wall Time (s) | Normalized Return | Falls | Alive Frac |
|---:|---:|---:|---:|---:|
| 250 | 68.6 | `0.9220` | `0` | `1.0000` |
| 500 | 137.2 | `0.9529` | `0` | `1.0000` |
| 1000 | 265.3 | `0.9606` | `0` | `1.0000` |
| 1500 | 392.9 | `0.9628` | `0` | `1.0000` |
| 1933 | 504.0 | **`0.9630`** | **`0`** | **`1.0000`** |

### Phase 3B & 4: Parallel 3-Seed Convergence Sweep & Rhythm Audit
*(Training in progress on 3x NVIDIA H100 80GB HBM3 GPUs — jobs `423868`, `423870`, `423871`. Full 3-seed comparison table and beat-to-stamp rhythm metrics will be updated upon Phase 4 completion.)*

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
