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

**Key Insight:** Unitree G1's **hip yaw (`±158°`)** is *not* the kinematic bottleneck for *Araimandi* turnout—the true lower-body kinematic bottleneck is **ankle roll (`±15°`) and ankle pitch dorsiflexion (`-50°`)**, while the upper-body bottleneck is **shoulder roll adduction** during palms-together *Anjali* mudras.

## 3. Physics Policy Tracking Bottlenecks (`results/eval_metrics.json`, Winning Seed 2)

Across the full 1,599-frame deterministic MuJoCo Warp rollout (`normalized_return = 0.96376`, `0` falls, `mean_joint_err = 0.0449 rad = 2.57°`, `mean_body_mpjpe = 3.67 cm` / `1.34 cm` root-relative):

### Highest Per-Joint Tracking Errors (Seed 2)
| Joint | Mean Abs Error (rad) | Max Abs Error (rad) | Physical Mechanism |
|---|---:|---:|---|
| `left_ankle_pitch_joint` | `0.1138` (`6.5°`) | `0.4492` | Active balance compliance during deep *Araimandi* weight shifts and *tattadavu* landing absorption |
| `left_wrist_pitch_joint` | `0.0781` (`4.5°`) | `0.2227` | Low-inertia end-effector distal to tracked `wrist_yaw_link` + rapid *hasta* flips |
| `right_wrist_yaw_joint` | `0.0758` (`4.3°`) | `0.3121` | High-velocity *Alarippu* arm/wrist flourishes penalized by `action_rate` regularization |
| `left_wrist_yaw_joint` | `0.0747` (`4.3°`) | `0.3889` | Same rapid *hasta* orientation changes |
| `left_elbow_joint` | `0.0661` (`3.8°`) | `0.2323` | Sharp elbow snaps in *Natyarambhe* transitions |
| `left_knee_joint` | `0.0638` (`3.7°`) | `0.8376` | Finale single-leg *teermanam* deceleration at `t = 31.96 s` (`frame 1598`) |
| `right_ankle_pitch_joint` | `0.0605` (`3.5°`) | `0.2808` | Ankle torque modulation for ZMP balance during single-stance transitions |

### Highest-Error Timestamps Across Seeds
1. **`t = 31.96 s` (frame `1598`, final *teermanam* / closing stance):** Highest instantaneous error across all 3 seeds (`left_knee` `0.84 rad` on Seed 2, `left_hip_pitch` `0.62 rad` on Seed 0) as the dancer executes a sharp final cadence stop and the goal horizon clamps at the terminal clip frame.
2. **`t = 27.14 s` (frame `1357`, high-tempo finale *adavu* transition):** Consistent secondary spike across all 3 seeds (`mean_joint_err = 0.138 rad`; `left_ankle_pitch` & `left_wrist_roll`) during rapid directional reversal and foot strike.
3. **`t = 1.94 s` (frame `97`, initial drop into deep *Araimandi*, `root_z = 0.625 m`):** Initial rapid knee/ankle flexion (`left_ankle_pitch` `0.265 rad`) immediately after the 1.0 s *Samapada* ramp.
4. **Per-body MPJPE:** `left_ankle_roll_link` (`5.65 cm`) and `right_ankle_roll_link` (`4.56 cm`) dominate all 14 tracked bodies (torso/pelvis/hips/shoulders/wrists are all `3.1–3.7 cm`), confirming that crisp foot placement during rapid *tattadavu* stamps is the primary dynamic challenge.

## 4. Next Steps for Multi-*Adavu* Scaling & Sim-to-Real Transfer
1. **Multi-*Adavu* Library Scaling:** Curate a balanced 30.0 Hz CSV dataset spanning core *adavu* families (*Tattadavu*, *Nattadavu*, *Visharu*, *Kuditta Mettu*, *Mandi*, *Teermanam*). NablaMimic's `eval_guided_resets` will automatically allocate rollout budget to hard transition bins (e.g., *Kuditta Mettu* heel-toe jumps and rapid *teermanam* halts). Append a 0.5 s closing *Samapada* hold to every clip so the 10-frame lookahead goal buffer never truncates mid-step at the finale.
2. **Ankle-Safe GMR IK Tuning:** Lower ankle orientation cost relative to foot position/yaw in `repos/GMR/general_motion_retargeting/ik_configs/smplx_to_g1.json` so *Araimandi* turnout distributes into G1's wide hip-yaw DoF (`±2.76 rad`) rather than saturating ankle roll (`±0.26 rad`) and ankle pitch (`-0.87 rad`).
3. **Sim-to-Real Transfer (SuperMimic / Hardware Deployment):**
   - Retain NablaMimic's active DR suite (`friction`, `enc_bias`, `com`, `obs_noise`, `reset_noise`) and add 1–2 control-step actuator delay randomization + ankle/knee torque-derating tests for sustained *Araimandi* thermal budgets.
   - Deploy the exported pure-NumPy/ONNX policy (`outputs/winning_policy/{actor.npz, policy_spec.json}`) at 50 Hz on Unitree G1's onboard computer behind a 1.0 s *Samapada* entry ramp and a hardware ankle-torque / tilt safety watchdog.
