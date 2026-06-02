# SyncScore — Setup Guide

A step-by-step guide to get this running on a Mac, even if you've never used Python before.

---

## Step 1 — Install Python 3

1. Open **Terminal** (press `Cmd + Space`, type "Terminal", hit Enter)
2. Type this and press Enter:
   ```
   python3 --version
   ```
3. If you see something like `Python 3.11.x` → you're good, skip to Step 2.
4. If you get an error, install Python from: https://www.python.org/downloads/
   - Download the latest **3.11** or **3.12** installer for Mac
   - Run the `.pkg` file and follow the prompts
   - Re-open Terminal and run `python3 --version` again to confirm

---

## Step 2 — Navigate to the project folder in Terminal

In Terminal, type:
```
cd ~/Desktop/SyncScore
```
Press Enter. You should now be "inside" the SyncScore folder.

---

## Step 3 — Create a virtual environment (keeps dependencies isolated)

```
python3 -m venv venv
```
Then activate it:
```
source venv/bin/activate
```
Your Terminal prompt will now start with `(venv)` — that means it's active.

> **Every time you open a new Terminal window to use SyncScore, run `source venv/bin/activate` first.**

---

## Step 4 — Install dependencies

```
pip install -r requirements.txt
```
This installs OpenCV, MediaPipe, NumPy, DTAIDistance, and tqdm.
It may take 1–3 minutes.

---

## Step 5 — Add your videos

Put your two videos inside the `videos/` folder:
```
SyncScore/
  videos/
    original.mp4   ← the reference choreography
    user.mp4       ← the person being scored
```

Any `.mp4` file works. You can rename them whatever you like — just use the same names when running the script.

---

## Step 6 — Run the scorer

```
python3 score.py --original videos/original.mp4 --user videos/user.mp4
```

You'll see a progress bar while it processes each video, then a final score like:

```
========================================
  SYNC SCORE:  73.4 / 100
========================================
  Rating: Good sync 👍
```

### Quick test (process only first 100 frames — much faster)
```
python3 score.py --original videos/original.mp4 --user videos/user.mp4 --max-frames 100
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `command not found: python3` | Re-install Python from python.org |
| `No module named mediapipe` | Make sure the venv is active (`source venv/bin/activate`), then re-run `pip install -r requirements.txt` |
| `Cannot open video` | Check the file path — make sure the video is inside the `videos/` folder and the name matches exactly |
| Score is 0 or very low | MediaPipe couldn't detect a pose — ensure the person is fully visible and well-lit in both videos |

---

## Project structure

```
SyncScore/
├── score.py          ← main script
├── requirements.txt  ← Python dependencies
├── SETUP.md          ← this file
├── videos/           ← put your .mp4 files here
└── output/           ← reserved for future output files (reports, graphs)
```
