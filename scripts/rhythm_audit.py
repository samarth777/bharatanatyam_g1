#!/usr/bin/env python3
"""Rhythm alignment audit: detects percussive onsets in work/audio_padded.wav via librosa
and matches them against closed-loop simulated foot-ground impact impulses from each seed's
MuJoCo Warp rollout (left_foot_z_m, right_foot_z_m)."""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks


def compute_rhythm_alignment(audio_wav: str, rollout_npz: str, ramp_sec: float = 1.0, max_match_ms: float = 250.0):
    # 1. Detect percussive onsets in padded audio (mridangam / nattuvangam / ankle-bell beats)
    y, sr = librosa.load(audio_wav, sr=48000, mono=True)
    y_perc = librosa.effects.percussive(y)
    onset_env = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=512)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=512,
        backtrack=False,
        pre_max=4,
        post_max=4,
        pre_avg=6,
        post_avg=6,
        delta=0.18,
        wait=8,  # min ~85ms between distinct percussive beats
    )
    beat_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=512)
    beat_times = beat_times[beat_times >= ramp_sec + 0.05]

    # 2. Extract exact closed-loop simulated foot-ground impact impulses from Warp rollout
    # Foot landing / tattadavu stamp = rapid downward velocity arresting at floor contact (positive a_z near floor)
    z = np.load(rollout_npz)
    fps = float(z["fps"])
    dt = 1.0 / fps
    lz = z["left_foot_z_m"].astype(np.float64)
    rz = z["right_foot_z_m"].astype(np.float64)

    def foot_impact_impulse(fz: np.ndarray) -> np.ndarray:
        floor_level = float(np.percentile(fz, 10))
        vz = np.gradient(fz, dt)
        az = np.gradient(vz, dt)  # upward acceleration (N/kg); sharp positive spike at floor impact!
        # Require foot to be near ground contact (< 3.5 cm above stance floor) AND have been descending
        near_floor = fz <= (floor_level + 0.035)
        prior_down = np.maximum(0.0, -np.roll(vz, 1))
        prior_down[0] = 0.0
        # Impulse proxy: upward floor-contact arrest acceleration gated by near-floor contact
        return np.where(near_floor & (prior_down > 0.08), np.maximum(0.0, az), 0.0)

    l_imp = foot_impact_impulse(lz)
    r_imp = foot_impact_impulse(rz)
    impact_signal = np.maximum(l_imp, r_imp)

    start_idx = int(round(ramp_sec * fps))
    dance_imp = impact_signal[start_idx:]
    nonzero = dance_imp[dance_imp > 0]
    thresh = max(8.0, float(np.percentile(nonzero, 35))) if len(nonzero) > 0 else 8.0
    stamp_idx, _ = find_peaks(impact_signal, height=thresh, distance=int(round(0.16 * fps)))
    stamp_times = stamp_idx * dt
    stamp_times = stamp_times[stamp_times >= ramp_sec + 0.05]

    if len(beat_times) == 0 or len(stamp_times) == 0:
        return {
            "method": "closed_loop_warp_foot_impact_impulse",
            "num_audio_beats": int(len(beat_times)),
            "num_sim_foot_stamps": int(len(stamp_times)),
            "matched_stamps": 0,
            "median_abs_beat_to_stamp_ms": None,
            "mean_abs_beat_to_stamp_ms": None,
            "median_signed_latency_ms": None,
        }

    signed_diffs_ms = []
    abs_diffs_ms = []
    for st in stamp_times:
        diffs = (st - beat_times) * 1000.0
        nearest = int(np.argmin(np.abs(diffs)))
        if abs(diffs[nearest]) <= max_match_ms:
            signed_diffs_ms.append(float(diffs[nearest]))
            abs_diffs_ms.append(float(abs(diffs[nearest])))

    return {
        "method": "closed_loop_warp_foot_impact_impulse",
        "num_audio_beats": int(len(beat_times)),
        "num_sim_foot_stamps": int(len(stamp_times)),
        "matched_stamps": int(len(abs_diffs_ms)),
        "match_rate_pct": round(100.0 * len(abs_diffs_ms) / max(1, len(stamp_times)), 1),
        "median_abs_beat_to_stamp_ms": round(float(np.median(abs_diffs_ms)), 1) if abs_diffs_ms else None,
        "mean_abs_beat_to_stamp_ms": round(float(np.mean(abs_diffs_ms)), 1) if abs_diffs_ms else None,
        "median_signed_latency_ms": round(float(np.median(signed_diffs_ms)), 1) if signed_diffs_ms else None,
        "impact_threshold_m_s2": round(float(thresh), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_wav", required=True)
    parser.add_argument("--metrics_json", required=True)
    args = parser.parse_args()

    p = Path(args.metrics_json)
    data = json.loads(p.read_text())

    for entry in data["seeds"]:
        rhythm = compute_rhythm_alignment(args.audio_wav, entry["rollout_npz"])
        entry["rhythm_alignment"] = rhythm
        print(f"[Rhythm seed={entry['seed']}] {rhythm}")
        if entry["seed"] == data["best_seed"]:
            data["best_summary"]["rhythm_alignment"] = rhythm

    p.write_text(json.dumps(data, indent=2))
    print(f"[Updated] {p} with closed-loop Warp rhythm alignment metrics.")


if __name__ == "__main__":
    main()
