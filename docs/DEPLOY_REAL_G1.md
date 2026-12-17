# Deploying NatyaMimic on a Physical Unitree G1 (29-DoF EDU)

This is a self-contained, safety-first guide for running our trained **NatyaMimic** Bharatanatyam policies on a real **Unitree G1 (29-DoF EDU)** humanoid robot — with **zero JAX and zero GPU required** on the robot.

> **Read First — Safety & Sim-to-Real Status**
> - **Verified Sim-to-Sim:** The standalone pure-NumPy script [`scripts/deploy_g1_numpy.py`](../scripts/deploy_g1_numpy.py) transfers zero-shot from MuJoCo Warp to standard CPU MuJoCo with **0 falls** on both `02_tattadavu.csv` (`17.5 s`, `0.047 rad` mean joint err, `4.39 cm` root err) and `01_tisra_alarippu.csv` (`32.5 s`, `40 ms` Beat-Lock), running at **`1.32 ms/step` (`p95 = 1.59 ms`)** on 1 CPU thread (well inside the `20 ms` / `50 Hz` budget).
> - **Domain Randomization Trained:** Foot friction `U[0.3, 1.2]`, joint-encoder bias `±0.01 rad`, torso CoM offset `(±2.5, ±5.0, ±5.0) cm`, proprioceptive noise, and reset noise were **ON** during training.
> - **Not Randomized During Training:** Random external pushes (`push`), PD gain scaling (`kp_scale`), and explicit 1-step communication delay (`action_delay`) were **OFF** in the default `lafan1_tracking` recipe.
> - **Mandatory Hardware Precaution:** **ALWAYS run first tests suspended on an overhead safety gantry / belay harness** with a physical E-stop in hand. Start with **`02_tattadavu.csv`** (calm flat-foot *araimandi*, `0.9826` return), NOT jumping clips (`04_kuditta_mettu`).

---

## 1. What Files You Need

Everything except the `35 MB` binary weights (`actor.npz`) is already in this GitHub repository:

| File | Location | Size | Notes |
|---|---|---:|---|
| **Deployment Runner** | `scripts/deploy_g1_numpy.py` | 15 KB | Standalone pure-NumPy (zero JAX), supports `--mode mujoco` & `--mode unitree_sdk2` |
| **Policy Spec** | `policy_spec.json` | 7 KB | Exact joint order, `kp`, `kd`, `effort_limit`, `default_pose`, `action_scale`, `control_range` |
| **Policy Weights** | `actor.npz` | 35 MB | Float32 NumPy weights (`sha256: 8b01cb78...` for unified 7-*adavu* policy; shared separately via Drive / GitHub Release) |
| **Motion Clips (7 *Adavus*)** | `data/multi_adavu_g1/*.csv` | 1.9 MB | 30 Hz headerless `(N, 36)` CSVs, resampled internally to 50 Hz |

### Packaging Command (for the Model Sender)
To bundle the unified 7-*adavu* policy + spec + clips into a single shareable `.tar.gz` (`~36 MB`) to send via Google Drive, Slack, or a GitHub Release:
```bash
cd bharatanatyam_g1
tar -czf natyamimic_g1_deploy_bundle.tar.gz \
  outputs/multi_adavu_policy/actor.npz \
  outputs/multi_adavu_policy/policy_spec.json \
  data/multi_adavu_g1/ \
  scripts/deploy_g1_numpy.py \
  docs/DEPLOY_REAL_G1.md
```
*(To send the single-clip *Tisra Alarippu* Seed 2 specialist instead, swap `outputs/multi_adavu_policy/` for `outputs/winning_policy/` and `data/bharatanatyam_g1/bharatanatyam_alarippu.csv`.)*

---

## 2. Hardware & Software Requirements

- **Robot:** **Unitree G1 29-DoF EDU** (3-DoF waist + 7-DoF arms with 3-DoF wrists).
  > *Note:* The 23-DoF G1 lacks waist roll/pitch and wrist pitch/yaw joints and is **not** directly compatible with this 29-DoF policy without retraining.
- **Robot Mode:** Switch the G1 into **Low-Level / Debug Mode** (built-in Unitree sport/balance controller disabled so `rt/lowcmd` has exclusive actuator control).
- **Compute:** Runs directly on the G1's onboard **Jetson Orin NX** or a wired control laptop (`eth0`) with Python 3.10+.
- **Dependencies:**
  ```bash
  pip install numpy
  # For Step 0 laptop dry-run only:
  pip install mujoco
  # For real G1 low-level DDS control:
  # Install unitree_sdk2_python from https://github.com/unitreerobotics/unitree_sdk2_python
  ```
- **CPU Threading Tip (Critical!):** Always keep `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` (already set automatically at the top of `scripts/deploy_g1_numpy.py`). Without this, OpenBLAS thread contention on batch-1 matvecs can inflate latency from `1.3 ms` to `>100 ms` and miss 50 Hz deadlines.

---

## 3. Exact Control & Observation Contract

If you prefer integrating `actor.npz` into your own C++ / ROS 2 / ONNX / `unitree_sdk2` controller instead of using `scripts/deploy_g1_numpy.py`, here is the **exact verified contract** from `policy_spec.json` (`nablapo.policy/1`):

### 3.1 Timing & Residual Action Formula (CRITICAL!)
- **Control Frequency:** **50 Hz (`dt = 0.02 s`)**.
- **Action Mode:** **`residual`** around the **next reference frame's joint angles** (NOT around `default_pose`!):
  $$q_{\text{target}}[t] = \operatorname{clip}\Big(q_{\text{ref}}[t + 1] + \text{action\_scale} \odot a_t,\;\text{ctrl\_lo},\;\text{ctrl\_hi}\Big)$$
  > **Warning:** Using `q0 + action_scale * a` instead of `q_ref[t+1] + action_scale * a` will send wrong targets!
- **Applied Action Feedback:** The `prev_action` stored into the proprioception history at the next step is the **clipped applied action**:
  $$a_{\text{applied}}[t] = \frac{q_{\text{target}}[t] - q_{\text{ref}}[t+1]}{\text{action\_scale}}$$

### 3.2 Exact 29-DoF Joint Order, PD Gains (`kp`, `kd`), Limits & Scales
Indices `0..28` match Unitree G1 29-DoF `LowCmd.motor_cmd[0..28]` directly:

| Idx | Joint Name | `kp` (Nm/rad) | `kd` (Nms/rad) | Effort (Nm) | `q0` (rad) | `action_scale` |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `left_hip_pitch_joint` | 40.18 | 2.56 | 88 | -0.312 | 0.548 |
| 1 | `left_hip_roll_joint` | 99.10 | 6.31 | 139 | 0.000 | 0.351 |
| 2 | `left_hip_yaw_joint` | 40.18 | 2.56 | 88 | 0.000 | 0.548 |
| 3 | `left_knee_joint` | 99.10 | 6.31 | 139 | +0.669 | 0.351 |
| 4 | `left_ankle_pitch_joint` | 28.50 | 1.81 | 50 | -0.363 | 0.439 |
| 5 | `left_ankle_roll_joint` | 28.50 | 1.81 | 50 | 0.000 | 0.439 |
| 6 | `right_hip_pitch_joint` | 40.18 | 2.56 | 88 | -0.312 | 0.548 |
| 7 | `right_hip_roll_joint` | 99.10 | 6.31 | 139 | 0.000 | 0.351 |
| 8 | `right_hip_yaw_joint` | 40.18 | 2.56 | 88 | 0.000 | 0.548 |
| 9 | `right_knee_joint` | 99.10 | 6.31 | 139 | +0.669 | 0.351 |
| 10 | `right_ankle_pitch_joint` | 28.50 | 1.81 | 50 | -0.363 | 0.439 |
| 11 | `right_ankle_roll_joint` | 28.50 | 1.81 | 50 | 0.000 | 0.439 |
| 12 | `waist_yaw_joint` | 40.18 | 2.56 | 88 | 0.000 | 0.548 |
| 13 | `waist_roll_joint` | 28.50 | 1.81 | 50 | 0.000 | 0.439 |
| 14 | `waist_pitch_joint` | 28.50 | 1.81 | 50 | 0.000 | 0.439 |
| 15 | `left_shoulder_pitch_joint` | 14.25 | 0.91 | 25 | +0.200 | 0.439 |
| 16 | `left_shoulder_roll_joint` | 14.25 | 0.91 | 25 | +0.200 | 0.439 |
| 17 | `left_shoulder_yaw_joint` | 14.25 | 0.91 | 25 | 0.000 | 0.439 |
| 18 | `left_elbow_joint` | 14.25 | 0.91 | 25 | +0.600 | 0.439 |
| 19 | `left_wrist_roll_joint` | 14.25 | 0.91 | 25 | 0.000 | 0.439 |
| 20 | `left_wrist_pitch_joint` | 16.78 | 1.07 | 5 | 0.000 | 0.075 |
| 21 | `left_wrist_yaw_joint` | 16.78 | 1.07 | 5 | 0.000 | 0.075 |
| 22 | `right_shoulder_pitch_joint` | 14.25 | 0.91 | 25 | +0.200 | 0.439 |
| 23 | `right_shoulder_roll_joint` | 14.25 | 0.91 | 25 | -0.200 | 0.439 |
| 24 | `right_shoulder_yaw_joint` | 14.25 | 0.91 | 25 | 0.000 | 0.439 |
| 25 | `right_elbow_joint` | 14.25 | 0.91 | 25 | +0.600 | 0.439 |
| 26 | `right_wrist_roll_joint` | 14.25 | 0.91 | 25 | 0.000 | 0.439 |
| 27 | `right_wrist_pitch_joint` | 16.78 | 1.07 | 5 | 0.000 | 0.075 |
| 28 | `right_wrist_yaw_joint` | 16.78 | 1.07 | 5 | 0.000 | 0.075 |

*(Always load the full float32 arrays programmatically from `policy_spec.json` rather than rounding.)*

### 3.3 Observation Vector Layout
1. **`history` (`930` floats = `10` frames × `93` dims, oldest → newest):**
   - `joint_pos - q0` (`29`, scale `1.0`)
   - `joint_vel * 0.2` (`29`)
   - `pelvis_ang_vel_body * 0.5` (`3`, from IMU gyroscope)
   - `gravity_in_pelvis_frame` (`3`, `[0, 0, -1]` rotated by `quat_inv(pelvis_quat)`)
   - `prev_applied_action` (`29`, initialized to `0` at `t = 0`, tiled 10× for initial buffer)
2. **`goal` (`686` floats):**
   - `ref_frames` (`680` = `10` future reference frames `t .. t+9` × `68` dims):
     `[q_ref - q0 (29), dq_ref * 0.2 (29), ref_gravity_body (3), ref_root_ang_vel * 0.5 (3), ref_heading_lin_vel (3), ref_root_z (1)]`
   - `anchor_ori` (`6`): First two columns (`R[:, 0]`, `R[:, 1]`) of `R_robot_torso^T @ R_ref_torso[t]`.
     - **IMU Frame Check:** On G1 EDU, check whether `rt/lowstate.imu_state` is mounted in the **pelvis** (default) or **torso**. If pelvis-mounted, our script automatically computes `torso_quat = pelvis_quat * waist_quat(waist_yaw, waist_roll, waist_pitch)`. If your unit reports torso IMU directly, pass `--imu_on_torso`.
     - **Yaw Alignment:** At `t = 0`, zero-align the reference clip's initial yaw to the robot's current facing heading so the robot dances forward from wherever it stands.
3. **Network Forward Pass (`enc_dec`, `SiLU`, `ln1p`):**
   - `z = tanh(enc(goal[:680]))` (`680 → 2048 → 1024 → 512 → 256 → 32`)
   - `action = dec(concat([z, history, goal[680:686]]))` (`968 → 2048 → 1024 → 512 → 256 → 29`)

---

## 4. Step-by-Step Commissioning Checklist

### Step 0 — Laptop Dry-Run in Standard CPU MuJoCo (No Robot Required)
Verify the unpacked bundle, observation math, and inference speed on a laptop first:
```bash
python scripts/deploy_g1_numpy.py \
  --policy_dir outputs/multi_adavu_policy \
  --clip_csv data/multi_adavu_g1/02_tattadavu.csv \
  --scene_xml /path/to/mujoco_menagerie/unitree_g1/scene_mjx.xml \
  --mode mujoco
```
Expected output:
```text
[CPU MuJoCo Sim-to-Sim Dry-Run] completed=True (874/874 steps = 17.48s) | mean_jnt_err=0.0470 rad | mean_root_err=4.39 cm | inference=1.32 ms/step
```

### Step 1 — Overhead Gantry Air-Test (Feet Off the Ground)
1. Suspend the G1 securely on an overhead gantry (`~15–20 cm` off the floor), enter Unitree Low-Level / Debug mode, and verify `rt/lowstate` is publishing on `eth0`.
2. Run `02_tattadavu.csv` in the air first:
   ```bash
   python scripts/deploy_g1_numpy.py \
     --policy_dir outputs/multi_adavu_policy \
     --clip_csv data/multi_adavu_g1/02_tattadavu.csv \
     --mode unitree_sdk2 --iface eth0 --max_tilt_deg 35
   ```
3. Verify:
   - Smooth 3-second ramp into the knees-bent `default_pose` (`q0`) with zero twitching.
   - Left/right symmetry and correct joint sign conventions (especially ankles & waist).
   - `Ctrl+C` immediately engages passive damping (`kp = 0, kd = 4.0`).

### Step 2 — Tethered Floor Test (Slack Safety Harness)
Lower the G1 onto a flat, medium-friction floor (rubber gym mat or studio wood, `μ ≈ 0.6–0.9`) with the harness slack enough not to pull the torso, and progress through the clips in order of difficulty:

| Order | Clip | Why Start Here | Sim Return |
|---:|---|---|---:|
| **1 (Easiest)** | `02_tattadavu.csv` | Calm flat-foot *araimandi* stamps, minimal XY travel (`17.5 s`) | `0.9826` |
| **2** | `01_tisra_alarippu.csv` | Full classical finale with wide arms & rhythmic stamps (`32.5 s`) | `0.9566` |
| **3** | `05_visharu_adavu.csv` | Wide arm sweeps & controlled turning (`21.5 s`) | `0.9701` |
| **4** | `03_nattadavu.csv` | Wide leg extensions & heel-strikes (`21.5 s`) | `0.9640` |
| **5** | `07_jathiswaram.csv` | Deep *mandi* knee bend transition (`21.5 s`) | `0.9618` |
| **6** | `06_sarukkal_adavu.csv` | Single-leg sliding transitions (`13.5 s`) | `0.9519` |
| **7 (Hardest)** | `04_kuditta_mettu.csv` | Dynamic toes-up jumps & landing impulses (`21.5 s`) | `0.9689` |

### Step 3 — Optional Enhancements
- **Beat-Locked Audio Sync (`40 ms` predictive phase lead):** Add `--beat_lead_frames 2` (`2 × 20 ms = 40 ms`) when playing the accompanying music track simultaneously — this compensates the G1's PD *tattadavu* lag and cuts signed beat-to-stamp latency by ~79%.
- **Articulated Hand *Hastas* (Dex3-1 or 5-Finger):** Hand finger controllers run completely decoupled from the 29-DoF whole-body controller! Send 50 Hz finger joint targets independently over Unitree's hand DDS topic (`rt/dex3/{left,right}/cmd`) using the presets in [`scripts/track4b_wholebody_hasta.py`](../scripts/track4b_wholebody_hasta.py) (3-finger Dex3-1) or [`scripts/hasta_library_28.py`](../scripts/hasta_library_28.py) (5-finger *Abhinaya Darpana* canon).

---

## 5. Want Extra Hardware Margin Before Un-Tethered Testing?
If your team plans to run **un-tethered** on real hardware (especially `04_kuditta_mettu` jumps), we recommend a quick 20-minute fine-tuning pass on `configs/multi_adavu_tracking.toml` turning on the remaining 3 DR switches in `nablapo`:
```toml
[task.dr]
kp_scale = "on"      # U[0.8, 1.2] motor stiffness mismatch
action_delay = "on"  # 50% episodes with 1-step (20 ms) DDS/actuator latency
push = "on"          # Random horizontal & yaw velocity perturbations
```
This preserves the exact same `actor.npz` + `policy_spec.json` deployment interface while hardening the policy against real-world actuator latency and motor torque mismatch.
