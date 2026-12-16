#!/usr/bin/env python3
"""Rhythm alignment audit: detects percussive onsets in work/audio_padded.wav via librosa
and matches them against simulated foot-contact force/impulse spikes from each seed's rollout."""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks


def compute_rhythm_alignment(audio_wav: str, rollout_npz: str, ramp_sec: float = 1.0, max_match_ms: float = 250.0):
    # 1. Detect percussive onsets in padded audio (mridangam / nattuvangam / ankle-bell beats)
    y, sr = librosa.load(audio_wav, sr=48000, mono=True)
    # Use HPSS percussive component so vocal/melody doesn't swamp tattadavu / mridangam beats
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
    # Exclude leading 1.0s silence ramp
    beat_times = beat_times[beat_times >= ramp_sec + 0.05]

    # 2. Detect simulated foot-contact impact spikes (sharp positive dF/dt on left or right foot contact normal force)
    z = np.load(rollout_npz)
    fps = float(z["fps"])
    lf = z["left_foot_force_n"].astype(np.float64)
    rf = z["right_foot_force_n"].astype(np.float64)
    dt = 1.0 / fps

    # Positive contact impact derivative (foot landing/stamping onto the floor)
    dlf = np.maximum(0.0, np.diff(lf, prepend=lf[0]))
    drf = np.maximum(0.0, np.diff(rf, prepend=rf[0]))
    impact_signal = np.maximum(dlf, drf)  # N per 20ms control step

    # Threshold at 25% of 95th-percentile impact (at least 40 N sudden contact rise = crisp stamp/step)
    thresh = max(40.0, 0.25 * float(np.percentile(impact_signal[int(ramp_sec * fps):], 95)))
    stamp_idx, props = find_peaks(impact_signal, height=thresh, distance=int(round(0.14 * fps)))
    stamp_times = stamp_idx * dt
    stamp_times = stamp_times[stamp_times >= ramp_sec + 0.05]

    # 3. Match each simulated foot-stamp to nearest percussive audio beat (and vice-versa)
    if len(beat_times) == 0 or len(stamp_times) == 0:
        return {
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
        "num_audio_beats": int(len(beat_times)),
        "num_sim_foot_stamps": int(len(stamp_times)),
        "matched_stamps": int(len(abs_diffs_ms)),
        "match_rate_pct": round(100.0 * len(abs_diffs_ms) / max(1, len(stamp_times)), 1),
        "median_abs_beat_to_stamp_ms": round(float(np.median(abs_diffs_ms)), 1) if abs_diffs_ms else None,
        "mean_abs_beat_to_stamp_ms": round(float(np.mean(abs_diffs_ms)), 1) if abs_diffs_ms else None,
        "median_signed_latency_ms": round(float(np.median(signed_diffs_ms)), 1) if signed_diffs_ms else None,
        "impact_threshold_n": round(float(thresh), 1),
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
    print(f"[Updated] {p} with rhythm alignment metrics.")


if __name__ == "__main__":
    main()
