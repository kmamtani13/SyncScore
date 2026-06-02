"""
SyncScore — Web UI
==================
A simple Flask web app to upload two dance videos and see scores in the browser.

Usage:
    python3 app.py
Then open: http://localhost:5000
"""

import os
import uuid
import threading
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from score import extract_pose_sequence, compute_all_scores
from visualize import process_videos

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB max upload

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "output"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Store job status in memory (good enough for a single-user MVP)
jobs = {}


def run_scoring(job_id, original_path, user_path):
    """Runs in a background thread so the browser doesn't time out."""
    try:
        jobs[job_id]["status"] = "extracting"

        seq_orig = extract_pose_sequence(original_path)
        seq_user = extract_pose_sequence(user_path)

        if seq_orig is None or seq_user is None:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = "Could not detect a pose in one or both videos. Make sure the person is clearly visible."
            return

        jobs[job_id]["status"] = "scoring"
        scores = compute_all_scores(seq_orig, seq_user)

        jobs[job_id]["status"] = "rendering"
        output_path = os.path.join(OUTPUT_FOLDER, f"{job_id}.mp4")
        process_videos(original_path, user_path, output_path)

        jobs[job_id]["status"] = "done"
        jobs[job_id]["scores"] = scores
        jobs[job_id]["video"] = f"{job_id}.mp4"

    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "original" not in request.files or "user" not in request.files:
        return jsonify({"error": "Both videos are required."}), 400

    original_file = request.files["original"]
    user_file = request.files["user"]

    job_id = str(uuid.uuid4())[:8]
    orig_path = os.path.join(UPLOAD_FOLDER, f"{job_id}_original.mp4")
    user_path = os.path.join(UPLOAD_FOLDER, f"{job_id}_user.mp4")

    original_file.save(orig_path)
    user_file.save(user_path)

    jobs[job_id] = {"status": "queued"}

    thread = threading.Thread(target=run_scoring, args=(job_id, orig_path, user_path))
    thread.daemon = True
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/output/<filename>")
def output_video(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


if __name__ == "__main__":
    print("\n=== SyncScore Web UI ===")
    print("Open your browser and go to: http://localhost:5000\n")
    app.run(debug=False, port=5000)
