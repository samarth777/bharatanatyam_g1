# Bharatanatyam Biomechanical Feasibility & Bottleneck Analysis (Unitree G1)

**Source Clip:** Pure-*nritta* Tisra Alarippu finale (`02:19`–`02:50`, 31.00s, 930 frames @ 30 Hz -> 1,599 frames @ 50 Hz including 1.00s *Samapada* startup ramp).

## 1. Kinematic Feasibility Audit (`results/retarget_audit.json`)

| Metric | Value | Physical Interpretation |
|---|---:|---|
| Root height (`root_z`) min / mean / max | `0.505 / 0.747 / 0.814 m` | Clean transition between upright *Samapada* (`0.81 m`) and deep *Araimandi* half-squat (`0.50 m`). |
| Lowest foot collision geom (`foot_min_z`) min / p05 / median | `-0.0020 / 0.0000 / 0.0114 m` | Zero floor clipping; exact `z = 0.0` stance-foot contact aligned with `nablapo`'s p05 convention. |
| Max foot lift height (L / R) | `0.309 m` / `0.215 m` | Crisp *tattadavu* and single-leg *adavu* foot lifts preserved without smoothing washout. |
| Peak / 99th-pct joint velocity | `20.52` / `7.70 rad/s` | High-impulse wrist/ankle transitions well within G1 actuator bandwidth after Savitzky-Golay (`w=5, p=2`). |
| Self-collision frames (`> 1 mm`) before / after clearance | `329 -> 90` / `1599` | Entirely `left_hand_collision <-> right_hand_collision` during *Anjali* (*Namaskaram*) palms-together poses; **0 leg-leg or arm-leg collisions**. |

## 2. Joint-Limit Saturation Audit (29-DoF Menagerie G1 XML)

All joints are clamped to exact Menagerie G1 XML limits with a **2% safety margin** (`[lo + 0.02*span, hi - 0.02*span]`):

| Joint | XML Range (rad) | Hard-Limit Sat. (%) | 2%-Margin Sat. (%) | Bharatanatyam Pose Driver |
|---|---:|---:|---:|---|
| `right_shoulder_roll_joint` | `[-2.2515, +1.5882]` | `5.42%` | `15.82%` | Overhead *Anjali* / *Alapadma* medial adduction across midline |
| `left_shoulder_roll_joint` | `[-1.5882, +2.2515]` | `3.62%` | `11.88%` | Symmetric overhead/chest *Anjali* medial adduction |
| `left_ankle_roll_joint` | `[-0.2618, +0.2618]` | `3.49%` | `5.36%` | Wide *Araimandi* (~45°–60° turnout) lateral foot roll |
| `left_ankle_pitch_joint` | `[-0.8727, +0.5236]` | `1.68%` | `3.62%` | Deep *Araimandi* dorsiflexion (`-0.87 rad` ceiling) |
| `right_ankle_roll_joint` | `[-0.2618, +0.2618]` | `1.42%` | `2.84%` | Wide *Araimandi* lateral foot roll |
| `waist_pitch_joint` | `[-0.5200, +0.5200]` | `0.00%` | `0.39%` | Subtle forward torso lean during low *Araimandi* |
| `right_elbow_joint` | `[-1.0472, +2.0944]` | `0.00%` | `0.13%` | Tight chest *Natyarambhe* elbow flexion |
| All 6 Hip Joints (`pitch/roll/yaw`) | `yaw ±2.7576` | `0.00%` | `0.00%` | G1's wide hip yaw range accommodates *Araimandi* turnout without clipping |

**Key Insight:** Contrary to naive intuition, Unitree G1's **hip yaw (`±158°`)** is *not* the kinematic bottleneck for *Araimandi* turnout—the true lower-body kinematic bottleneck is the **ankle roll (`±15°`) and ankle dorsiflexion (`-50°`)**, while the upper-body bottleneck is **shoulder roll adduction** during palms-together *Anjali* mudras.

## 3. Physics Policy Tracking & Scaling Roadmap

*(Detailed 3-seed physics tracking errors, peak-error timestamps, and beat-to-stamp rhythm alignment will be appended upon Phase 4 completion.)*

### Next Steps for Multi-*Adavu* Scaling & Sim-to-Real Transfer
1. **Multi-*Adavu* Curriculum:** Curate a balanced library across core *adavu* families (*Tattadavu*, *Nattadavu*, *Visharu*, *Kuditta Mettu*, *Mandi*, *Teermanam*) exported as 30.0 Hz CSVs in `task.data_dir`; NablaMimic's evaluation-guided reset sampler (`eval_guided_resets`) automatically focuses compute on high-failure transition bins (e.g., *Kuditta Mettu* heel-toe jumps and single-leg *mandi* pivots).
2. **Ankle-Safe Retargeting Weights:** In GMR's `smplx_to_g1.json`, slightly relax ankle orientation weight relative to foot position/yaw so the IK solver shifts *Araimandi* turnout into the ample hip-yaw DoF (`±2.76 rad`) rather than saturating ankle roll (`±0.26 rad`).
3. **Sim-to-Real Transfer (SuperMimic / Hardware Deployment):**
   - Train with full NablaMimic domain randomization (`friction`, `enc_bias`, `com`, `obs_noise`, `reset_noise` — already active in our config) plus actuator latency/torque-derating sweeps for sustained *Araimandi* knee/ankle holding torques.
   - Export the winning EMA actor via `nablapo-export-policy` (`actor.npz` + `policy_spec.json`, pure NumPy/ONNX runtime) for 50 Hz onboard deployment on Unitree G1's Jetson Orin with a hardware-safe *Samapada* standing ramp and emergency damping fallback.
