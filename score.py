"""
SyncScore MVP
=============
Compares two dance videos and outputs an overall + per-body-part similarity score (0–100).

Usage:
    python3 score.py --original path/to/original.mp4 --user path/to/user.mp4

How it works:
1. Read both videos frame-by-frame with OpenCV
2. Run MediaPipe Pose on each frame to get 33 body landmarks (x, y, z per joint)
3. Flatten each frame's landmarks into a feature vector
4. Use Dynamic Time Warping (DTW) to compare the two sequences
5. Convert DTW distance to a 0–100 score — overall AND per body part
"""

import argparse
import sys
import numpy as np
import cv2
import mediapipe as mp
from dtaidistance import dtw_ndim
from tqdm import tqdm


# ── Body part landmark groups ──────────────────────────────────────────────────
#
# MediaPipe gives 33 landmarks. Each landmark has index 0–32.
# Each landmark occupies 3 columns in our flattened array: [x, y, z].
# So landmark i → columns [i*3, i*3+1, i*3+2].
#
# Full landmark map: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

BODY_PARTS = {
    "Left Arm":  [11, 13, 15, 17, 19, 21],   # shoulder, elbow, wrist, pinky, index, thumb
    "Right Arm": [12, 14, 16, 18, 20, 22],
    "Left Leg":  [23, 25, 27, 29, 31],        # hip, knee, ankle, heel, foot index
    "Right Leg": [24, 26, 28, 30, 32],
    "Torso":     [11, 12, 23, 24],            # shoulders + hips
}

def landmark_indices_to_columns(landmark_ids):
    """Convert a list of landmark IDs to the column indices in the flattened array."""
    cols = []
    for lm_id in landmark_ids:
        cols.extend([lm_id * 3, lm_id * 3 + 1, lm_id * 3 + 2])
    return cols


# ── Pose extraction ────────────────────────────────────────────────────────────

def extract_pose_sequence(video_path: str, max_frames: int = 0):
    """
    Open a video and return a 2-D array of shape (num_frames, 99).
    (33 landmarks × 3 coordinates = 99 columns per frame)

    Returns None if the video can't be opened or has no detected poses.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames > 0:
        total = min(total, max_frames)

    pose_detector = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    sequences = []
    frame_idx = 0

    print(f"  Extracting poses from: {video_path}")
    with tqdm(total=total, unit="frame") as bar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if max_frames > 0 and frame_idx >= max_frames:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose_detector.process(rgb)

            if result.pose_landmarks:
                coords = []
                for lm in result.pose_landmarks.landmark:
                    coords.extend([lm.x, lm.y, lm.z])
                sequences.append(coords)

            frame_idx += 1
            bar.update(1)

    cap.release()
    pose_detector.close()

    if not sequences:
        print(f"[ERROR] No poses detected in: {video_path}")
        return None

    return np.array(sequences, dtype=np.float32)


# ── Scoring ────────────────────────────────────────────────────────────────────

def compute_score(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """
    Compare two pose sequences with multivariate DTW.
    Returns a score from 0 (completely different) to 100 (perfect match).
    """
    distance = dtw_ndim.distance(seq_a, seq_b)
    avg_len = (len(seq_a) + len(seq_b)) / 2.0
    normalised_distance = distance / avg_len
    k = 0.05
    return float(100.0 * np.exp(-k * normalised_distance))


def compute_all_scores(seq_original: np.ndarray, seq_user: np.ndarray) -> dict:
    """
    Compute overall score + one score per body part.
    Returns a dict like: {"Overall": 82.3, "Left Arm": 74.1, ...}
    """
    scores = {}

    # Overall — use all 99 columns
    scores["Overall"] = compute_score(seq_original, seq_user)

    # Per body part — slice only the relevant columns
    for part_name, landmark_ids in BODY_PARTS.items():
        cols = landmark_indices_to_columns(landmark_ids)
        part_a = seq_original[:, cols]
        part_b = seq_user[:, cols]
        scores[part_name] = compute_score(part_a, part_b)

    return scores


def rating(score: float) -> str:
    if score >= 85:
        return "Excellent ✦"
    elif score >= 70:
        return "Good"
    elif score >= 50:
        return "Moderate"
    else:
        return "Needs work"


def print_bar(score: float, width: int = 20) -> str:
    """Render a simple ASCII progress bar for a score."""
    filled = int(round(score / 100 * width))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SyncScore: compare two dance videos and output a similarity score."
    )
    parser.add_argument("--original", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Limit frames per video (0 = no limit)")
    args = parser.parse_args()

    print("\n=== SyncScore MVP ===\n")

    print("[1/3] Extracting poses from original video...")
    seq_original = extract_pose_sequence(args.original, args.max_frames)
    if seq_original is None:
        sys.exit(1)

    print(f"\n[2/3] Extracting poses from user video...")
    seq_user = extract_pose_sequence(args.user, args.max_frames)
    if seq_user is None:
        sys.exit(1)

    print(f"\n[3/3] Computing scores...")
    print(f"  Original: {len(seq_original)} frames with detected pose")
    print(f"  User:     {len(seq_user)} frames with detected pose")

    scores = compute_all_scores(seq_original, seq_user)

    # ── Print results ──────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print(f"  {'SYNC SCORE':30s}  {scores['Overall']:5.1f} / 100")
    print("=" * 50)

    print(f"\n  {'Body Part':<14} {'Score':>6}   {'':20}  Rating")
    print(f"  {'-'*14} {'-'*6}   {'-'*20}  {'-'*10}")

    part_order = ["Left Arm", "Right Arm", "Torso", "Left Leg", "Right Leg"]
    for part in part_order:
        s = scores[part]
        bar = print_bar(s)
        print(f"  {part:<14} {s:>5.1f}   {bar}  {rating(s)}")

    print()
    overall = scores["Overall"]
    if overall >= 85:
        print("  Overall rating: Excellent sync! 🎯")
    elif overall >= 70:
        print("  Overall rating: Good sync 👍")
    elif overall >= 50:
        print("  Overall rating: Moderate sync — keep practicing!")
    else:
        print("  Overall rating: Low sync — significant differences detected.")
    print()


if __name__ == "__main__":
    main()
