# NatyaMimic: Multi-Adavu Bharatanatyam Humanoid Dance on Unitree G1

**Live Research Website:** [https://samarth777.github.io/bharatanatyam_g1/](https://samarth777.github.io/bharatanatyam_g1/)

An end-to-end monocular-video-to-physics-policy research suite teaching the simulated **Unitree G1 humanoid robot (29-DoF body & 43-DoF Dex3-1 hands)** to perform classical Indian **Bharatanatyam** with **GVHMR**, **headless GMR**, and **NablaMimic** (`NablaEngine 1.0.5` + MuJoCo Warp) on an **IBM Spectrum LSF NVIDIA H100 80GB** cluster.

---

## Visual Showcases

| Unified 7-*Adavu* Policy (*Kuditta Mettu* Jumps) | 43-DoF Whole-Body + PiP Dex3-1 *Hasta* Camera |
| :---: | :---: |
| ![Unified 7-Adavu Policy](media/multi_adavu_reel_still.jpg) | ![43-DoF Dex3-1 Hasta PiP](media/wholebody_hasta_pip.jpg) |

| 3-Panel *Tisra Alarippu* — Deep *Araimandi* (`t = 5.0 s`) | 3-Panel *Tisra Alarippu* — *Natyarambhe* (`t = 15.0 s`) |
| :---: | :---: |
| ![3-Panel Araimandi](media/final_3panel_araimandi.jpg) | ![3-Panel Natyarambhe](media/final_3panel_natyarambhe.jpg) |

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

### 4. Track 4B: 43-DoF Whole-Body *Nritta* + Articulated Unitree Dex3-1 *Hastas* (`results/hasta_dex3_audit.json`)
Pairs the 29-DoF NablaMimic physics rollout with Menagerie's 43-DoF `scene_with_hands.xml` (14 Dex3-1 finger joints) and a live PiP hand camera, auditing the expressiveness gap between 7-DoF 3-finger Dex3-1 (~7/28 core *nritta* hastas) and 21-DoF 5-finger [HastaBench](https://samarth777.github.io/hastabench/).

---

## Reproducing (IBM Spectrum LSF on H100)
See [docs/PIPELINE.md](docs/PIPELINE.md), [docs/BIOMECHANICS.md](docs/BIOMECHANICS.md), and `jobs/*.lsf` for the complete cluster-native workflow.
