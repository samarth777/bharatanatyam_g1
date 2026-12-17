# NatyaMimic: Multi-Adavu Bharatanatyam Humanoid Dance on Unitree G1

**Live Research Website:** [https://samarth777.github.io/bharatanatyam_g1/](https://samarth777.github.io/bharatanatyam_g1/)

An end-to-end monocular-video-to-physics-policy research suite teaching the simulated **Unitree G1 humanoid robot (29-DoF body, 43-DoF Dex3-1, & 73-DoF 5-finger Sharpa Wave)** to perform classical Indian **Bharatanatyam** with **GVHMR**, **headless GMR**, and **NablaMimic** (`NablaEngine 1.0.5` + MuJoCo Warp) on an **NVIDIA H100 80GB** GPU cluster.

---

## Visual Showcases

| 73-DoF *Tisra Alarippu* vs. Human Dancer (Side-by-Side + Macro PiP) | All 28 *Asamyuta Hastas* Showcase (05. *Mayura* — `0.00 mm` IK Err) |
| :---: | :---: |
| ![73-DoF Alarippu Side-by-Side](media/73dof_alarippu_sidebyside_still.jpg) | ![28 Asamyuta Hastas Showcase](media/28_asamyuta_showcase_still.jpg) |

### 3-Tier Hand Expressiveness Scaling (`29 DoF` vs. `43 DoF` vs. `73 DoF`)
![3-Tier Wrist Comparison](media/3tier_wrist_comparison_still.jpg)

### Illustrated *HastaBench-28* Atlas — All 28 Classical *Asamyuta Hastas* (*Abhinaya Darpana*)
![HastaBench-28 Atlas](media/asamyuta_28_atlas.jpg)

| Unified 7-*Adavu* Policy (*Kuditta Mettu* Jumps) | 3-Panel *Tisra Alarippu* — Deep *Araimandi* (`t = 5.0 s`) |
| :---: | :---: |
| ![Unified 7-Adavu Policy](media/multi_adavu_reel_still.jpg) | ![3-Panel Araimandi](media/final_3panel_araimandi.jpg) |

---

## Key Results

### 1. Track 2: Unified 7-*Adavu* Bharatanatyam Foundation Policy (`results/multi_adavu_eval.json`)
**One single NablaMimic policy** trained for 10,000 updates (`42.8 min` on 1× H100 80GB) across **7 visually verified Kalakshetra studio *adavu* families** (`7,468` frames = `149.36 s` @ 50 Hz) achieves **`0 / 7` falls**, **`100%` survival**, and **`0.96512` mean normalized return** under deterministic MuJoCo Warp (`lafan1_nominal_origin`):

| Clip / *Adavu* Family | Duration | Falls | Norm. Return | Mean Joint Err (rad) | Global / Rel MPJPE (cm) | Final Drift (cm) |
|---|---:|---:|---:|---:|---:|---:|
| `01_tisra_alarippu` | 32.5 s | 0 | `0.9566` | `0.0539` | `5.12` / `1.45` | `5.15` |
| `02_tattadavu` | 17.5 s | 0 | **`0.9826`** | **`0.0445`** | **`3.37` / `1.35`** | `3.50` |
| `03_nattadavu` | 21.5 s | 0 | `0.9640` | `0.0684` | `4.70` / `2.11` | **`1.70`** |
| `04_kuditta_mettu` (jumps) | 21.5 s | 0 | `0.9689` | `0.0598` | `3.91` / `1.67` | `5.52` |
| `05_visharu_adavu` (turns) | 21.5 s | 0 | `0.9701` | `0.0572` | `4.71` / `1.68` | `6.02` |
| `06_sarukkal_adavu` (slides) | 13.5 s | 0 | `0.9519` | `0.0641` | `5.25` / `2.41` | `4.78` |
| `07_jathiswaram` (*mandi* dip) | 21.5 s | 0 | `0.9618` | `0.0579` | `6.23` / `1.90` | `4.01` |
| **Unified Mean (1 Policy, 7 Clips)** | **149.4 s** | **0 / 7** | **`0.96512`** | **`0.0580`** | **`4.76` / `1.80`** | **`4.38`** |

### 2. Single-Clip 3-Seed Sweep & Track 1 Controlled Ablation (`results/eval_metrics.json`, `results/eval_metrics_v2_ablation.json`)
| Run / Variant | Best Ckpt / Wall | Falls | Norm. Return | Mean / Max Joint Err (rad) | Root Err / Drift (cm) | MPJPE Glob / Rel (cm) | Beat Lag (Abs / Signed) |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 Seed 0 | `u3000` / 21.6 m | 0 | `0.96143` | `0.0496` / `0.6228` | `3.86` / `12.24` | `4.43` / `1.45` | `66.7` / `+13.3 ms` |
| v1 Seed 1 | `u5000` / 21.5 m | 0 | `0.96273` | `0.0432` / `1.8931` | `3.96` / `15.95` | `4.30` / `1.29` | `66.7` / `+32.0 ms` |
| **v1 Seed 2 (Winner)** | **`u5000` / 21.2 m** | **0** | **`0.96376`** | **`0.0449` / `0.8376`** | **`3.18` / `6.18`** | **`3.67` / `1.34`** | `82.0` / `+26.7 ms` |
| **v2 Ablation (Track 1)** | `u5000` / 21.5 m | 0 | `0.95800` | `0.0516` / **`0.6836`** | `4.12` / `14.29` | `4.57` / `1.45` | **`66.0` / `+18.7 ms`** |

*Track 1 Finding:* Appending a `0.5 s` closing *Samapada* hold cut peak finale knee error by **18.4%** and `left_ankle_pitch` saturation by **39%**, while globally relaxing GMR foot-orientation weight (`50 -> 10`) traded off flat-sole stance stability (`6.18 -> 14.29 cm` drift).

### 3. Track 4A: Beat-Locked Predictive Phase-Lead Control (`results/beat_lock_study.json`)
Sweeping predictive reference phase lead `Δt_lead ∈ {0, 20, 30, 40, 60} ms` on closed-loop MuJoCo Warp rollouts (zero retraining, **0 falls** everywhere):
- `0 ms` baseline: `+32.0 ms` signed lag (`81.3 ms` med abs, `0.9637` return)
- **`40 ms` lead (optimal):** **`+6.7 ms` signed lag** (**79% reduction**), `62.7 ms` med abs, **`0.9642` return**, `4.23 cm` drift
- `60 ms` lead: crosses zero to `-11.3 ms` early (`46.0 ms` med abs, `100%` match), pinpointing G1's physical *tattadavu* PD phase lag at **~46 ms**.

### 4. Track 5: 73-DoF 5-Finger Upgrade & Empirical *HastaBench-28* (`results/hastabench_28_empirical.json`)
Upgraded G1's wrists from 3-finger Dex3-1 (7 DoF/hand) to **dual 22-DoF 5-finger Sharpa Wave anthropomorphic hands** (`29 + 44 = 73 DoF`, scaled `0.82×` with traditional *Alta*-crimson fingertip pads via `scripts/build_g1_sharpa_model.py`) and solved all **28 classical *Asamyuta Hastas*** (*Abhinaya Darpana*) with box-constrained MuJoCo site-contact IK (`scripts/hasta_library_28.py`):

| Hand Model | DoF / Hand | Full G1 DoF | *HastaBench-28* Pass Rate | Mean IK Pad-Contact Error (9 Opposition Mudras) |
|---|---:|---:|---:|---:|
| Unitree Dex3-1 (3-Finger Baseline) | 7 DoF | 43 DoF | `7 / 28` (`25.0%`) | N/A (missing ring & pinky) |
| **Sharpa Wave (5-Finger Upgrade)** | **22 DoF** | **73 DoF** | **`28 / 28` (`100.0%`)** | **`0.00 mm`** (*Mayura* `14.0 mm`, *Hamsasya* `13.0 mm`, *Simhamukha* `15.0 mm`, *Trishula* `18.0 mm`) |

Companion hand benchmark: [HastaBench](https://samarth777.github.io/hastabench/).

---

## Reproducing & Real-Robot Deployment
- **Hardware Deployment Guide (Unitree G1 29-DoF EDU):** See [docs/DEPLOY_REAL_G1.md](docs/DEPLOY_REAL_G1.md) and the standalone pure-NumPy runner [scripts/deploy_g1_numpy.py](scripts/deploy_g1_numpy.py) (`1.32 ms/step` CPU inference, zero JAX, verified zero-shot sim-to-sim in CPU MuJoCo with `0` falls).
- **Cluster Training & Biomechanics:** See [docs/PIPELINE.md](docs/PIPELINE.md), [docs/BIOMECHANICS.md](docs/BIOMECHANICS.md), and `jobs/*.lsf`.
