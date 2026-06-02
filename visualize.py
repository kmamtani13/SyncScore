"""
SyncScore — Visual Overlay
==========================
Produces a side-by-side video with pose skeletons drawn on both videos
and the per-body-part scores overlaid in real time.

Usage:
    python3 visualize.py --original videos/original.MP4 --user videos/user.MP4

Output:
    output/comparison.mp4
"""

import argparse
import sys
import os
import numpy as np
import cv2
import mediapipe as mp
from tqdm import tqdm

# Re-use scoring logic from score.py
from score import (
    extract_pose_sequence,
    compute_all_scores,
    rating,
    print_bar,
    BODY_PARTS,
    landmark_indices_to_columns,
)


# ── Drawing helpers ────────────────────────────────────────────────────────────

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_pose = mp.solutions.pose

# Colour per body part (BGR)
PART_COLOURS = {
    "Left Arm":  (255, 100,  50),   # blue-ish
    "Right Arm": ( 50, 200, 255),   # orange-ish
    "Torso":     ( 50, 255, 150),   # green
    "Left Leg":  (200,  50, 255),   # purple
    "Right Leg": ( 50, 100, 255),   # red-ish
}

# Which connections belong to each part
PART_CONNECTIONS = {
    "Left Arm":  [(11,13),(13,15),(15,17),(15,19),(15,21)],
    "Right Arm": [(12,14),(14,16),(16,18),(16,20),(16,22)],
    "Torso":     [(11,12),(11,23),(12,24),(23,24)],
    "Left Leg":  [(23,25),(25,27),(27,29),(27,31)],
    "Right Leg": [(24,26),(26,28),(28,30),(28,32)],
}


def draw_skeleton(frame, landmarks, scores_by_part):
    """Draw coloured skeleton on a frame. Each body part gets its own colour."""
    h, w = frame.shape[:2]

    if landmarks is None:
        return frame

    lm = landmarks.landmark

    # Draw connections
    for part, connections in PART_CONNECTIONS.items():
        colour = PART_COLOURS[part]
        for (a, b) in connections:
            pt_a = (int(lm[a].x * w), int(lm[a].y * h))
            pt_b = (int(lm[b].x * w), int(lm[b].y * h))
            cv2.line(frame, pt_a, pt_b, colour, 2, cv2.LINE_AA)

    # Draw joint dots
    for i, l in enumerate(lm):
        cx, cy = int(l.x * w), int(l.y * h)
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 2, (0, 0, 0), -1, cv2.LINE_AA)

    return frame


def draw_scores_panel(frame, scores, title):
    """Draw a semi-transparent score panel in the top-left corner."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    panel_w, panel_h = 260, 175
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Title
    cv2.putText(frame, title, (18, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    # Overall score
    overall = scores.get("Overall", 0)
    cv2.putText(frame, f"Overall: {overall:.1f}/100", (18, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 1, cv2.LINE_AA)

    # Per-part scores
    y = 78
    part_order = ["Left Arm", "Right Arm", "Torso", "Left Leg", "Right Leg"]
    for part in part_order:
        s = scores.get(part, 0)
        colour = PART_COLOURS[part]
        # Draw small coloured square as legend
        cv2.rectangle(frame, (18, y - 9), (28, y + 1), colour, -1)
        cv2.putText(frame, f"{part}: {s:.1f}", (34, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
        y += 19

    return frame


# ── Main processing ────────────────────────────────────────────────────────────

def process_videos(original_path: str, user_path: str, output_path: str, max_frames: int = 0):

    # --- Open both video captures ---
    cap_orig = cv2.VideoCapture(original_path)
    cap_user = cv2.VideoCapture(user_path)

    if not cap_orig.isOpened():
        print(f"[ERROR] Cannot open: {original_path}")
        sys.exit(1)
    if not cap_user.isOpened():
        print(f"[ERROR] Cannot open: {user_path}")
        sys.exit(1)

    fps = cap_orig.get(cv2.CAP_PROP_FPS) or 30
    w_orig = int(cap_orig.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_orig = int(cap_orig.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w_user = int(cap_user.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_user = int(cap_user.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Resize both to the same height for side-by-side
    out_h = 480
    w_orig_r = int(w_orig * out_h / h_orig)
    w_user_r = int(w_user * out_h / h_user)
    out_w = w_orig_r + w_user_r

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))

    # --- Pre-compute scores from full sequences ---
    print("\n[1/2] Pre-computing scores (needed for the overlay)...")
    seq_orig = extract_pose_sequence(original_path, max_frames)
    seq_user = extract_pose_sequence(user_path, max_frames)

    if seq_orig is None or seq_user is None:
        sys.exit(1)

    scores = compute_all_scores(seq_orig, seq_user)
    print(f"  Overall score: {scores['Overall']:.1f}/100")

    # --- Re-run pose detection frame-by-frame for drawing ---
    print("\n[2/2] Rendering output video with skeleton overlay...")

    cap_orig.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cap_user.set(cv2.CAP_PROP_POS_FRAMES, 0)

    pose_orig = mp_pose.Pose(static_image_mode=False, model_complexity=1,
                             min_detection_confidence=0.5, min_tracking_confidence=0.5)
    pose_user = mp_pose.Pose(static_image_mode=False, model_complexity=1,
                             min_detection_confidence=0.5, min_tracking_confidence=0.5)

    total = int(min(cap_orig.get(cv2.CAP_PROP_FRAME_COUNT),
                    cap_user.get(cv2.CAP_PROP_FRAME_COUNT)))
    if max_frames > 0:
        total = min(total, max_frames)

    frame_idx = 0
    with tqdm(total=total, unit="frame") as bar:
        while frame_idx < total:
            ret_o, frame_o = cap_orig.read()
            ret_u, frame_u = cap_user.read()
            if not ret_o or not ret_u:
                break

            # Detect poses
            res_o = pose_orig.process(cv2.cvtColor(frame_o, cv2.COLOR_BGR2RGB))
            res_u = pose_user.process(cv2.cvtColor(frame_u, cv2.COLOR_BGR2RGB))

            # Draw skeletons
            draw_skeleton(frame_o, res_o.pose_landmarks, scores)
            draw_skeleton(frame_u, res_u.pose_landmarks, scores)

            # Resize to same height
            frame_o = cv2.resize(frame_o, (w_orig_r, out_h))
            frame_u = cv2.resize(frame_u, (w_user_r, out_h))

            # Draw score panel on user side only
            draw_scores_panel(frame_u, scores, "USER SCORE")

            # Label each side at the bottom
            cv2.putText(frame_o, "ORIGINAL", (w_orig_r // 2 - 50, out_h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
            cv2.putText(frame_u, "USER", (w_user_r // 2 - 28, out_h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

            # Stitch side by side
            combined = np.hstack([frame_o, frame_u])
            writer.write(combined)

            frame_idx += 1
            bar.update(1)

    cap_orig.release()
    cap_user.release()
    pose_orig.close()
    pose_user.close()
    writer.release()

    print(f"\n✓ Saved to: {output_path}")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SyncScore visualizer: side-by-side video with pose skeleton and scores."
    )
    parser.add_argument("--original", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--output", default="output/comparison.mp4",
                        help="Where to save the output video (default: output/comparison.mp4)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Limit frames (0 = no limit). Use e.g. 150 for a quick preview.")
    args = parser.parse_args()

    process_videos(args.original, args.user, args.output, args.max_frames)

    print("\n=== Scores Summary ===")
    seq_orig = extract_pose_sequence(args.original, args.max_frames)
    seq_user_seq = extract_pose_sequence(args.user, args.max_frames)
    scores = compute_all_scores(seq_orig, seq_user_seq)

    print(f"\n  {'Overall':<14} {scores['Overall']:>5.1f}/100")
    for part in ["Left Arm", "Right Arm", "Torso", "Left Leg", "Right Leg"]:
        print(f"  {part:<14} {scores[part]:>5.1f}/100  {rating(scores[part])}")
    print()


if __name__ == "__main__":
    main()
