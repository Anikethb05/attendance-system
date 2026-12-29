# Attendance System — Technical Documentation

## Overview

Reads live MJPEG streams from N9 dashcam devices, detects and tracks people crossing a virtual doorway line, and writes a per-device CSV recording each person's entry time, exit time, and hours spent.

```
N9 Phone App  →  MJPEG HTTP relay  →  tracker.py
                                           │
                              ┌────────────┼────────────┐
                         YOLOv8-Pose   BoT-SORT     ResNet-50
                         (detection  (track IDs)    ReID
                          + ankles)                (person IDs)
                              └────────────┼────────────┘
                                           │
                                    attendance_logs/
                                    <device>_ch1.csv
```

---

## Project Structure

```
attendance_system/
├── .env                   # server IP/ports — edit this, never commit
├── config.yaml            # all tunable parameters
├── requirements.txt       # Python dependencies
├── tracker.py             # main entry point — stream reading, detection, crossing logic
├── reid_manager.py        # person re-identification across sessions
├── attendance.py          # CSV ledger (entry/exit/hours)
├── train.py               # optional: fine-tune YOLO on custom data
├── download_dataset.py    # optional: download COCO person images for fine-tuning
└── reid_gallery/
    └── gallery.pkl        # persistent person embeddings (auto-created)
```

---

## Pipeline — Frame-by-Frame

```
Frame from MJPEG stream
        │
        ▼
MJPEGCapture.read()          urllib HTTP byte stream → JPEG boundary scan → cv2.imdecode
        │
        ▼
YOLO.track()                 YOLOv8m-pose: detects persons + 17 body keypoints
        │                    BoT-SORT assigns persistent track IDs per session
        ▼
feet_y(keypoints, box)       Uses ankle midpoint (kp[15]+kp[16])/2 if conf ≥ 0.3
        │                    Falls back to bbox bottom if ankles not visible
        ▼
LineCrossingTracker          Compares feet_y against line_y pixel threshold
        │                    Fires only if track age ≥ min_track_age frames
        │                    Direction: +1 = bottom→top is ENTRY
        ▼
ReIDManager.update()         ResNet-50 backbone extracts 2048-dim L2-norm embedding
        │                    Buffers min_crops_to_register frames before matching
        │                    Cosine similarity vs gallery → assign global PersonID
        ▼
AttendanceLedger             enter(PersonID) / exit(PersonID) → append CSV row
```

---

## Files

### [tracker.py](tracker.py)

Main loop. Handles stream connection, YOLO inference, crossing detection, and display.

**Key classes and functions:**

| Symbol | Description |
|---|---|
| `MJPEGCapture` | Replaces `cv2.VideoCapture` for MJPEG-over-HTTP streams. Scans byte buffer for `\xff\xd8`…`\xff\xd9` JPEG markers. Drop-in interface: `isOpened()`, `read()`, `release()`. |
| `feet_y(keypoints, box)` | Returns the Y pixel to use for line-crossing. Uses mean of COCO ankle keypoints 15 and 16 if both have confidence ≥ 0.3. Falls back to `box[3]` (bbox bottom edge). |
| `LineCrossingTracker` | Tracks which side of `line_y` each track was last seen on. Fires `"entry"` or `"exit"` on a side flip, but only if the track has been seen for `min_age` frames or more. |
| `StreamTracker` | One instance per device/channel. Owns a `YOLO` model, a `ReIDManager`, and an `AttendanceLedger`. Runs a reconnecting read loop in its own thread. |
| `load_config()` | Reads `config.yaml`, then overrides with `.env` values. |
| `fetch_online_phones()` | Polls `N9_SERVER/status` for authenticated online devices (auto-discovery mode). |
| `run()` | Entry point. If `source` is a direct HTTP URL, runs a single `StreamTracker`. Otherwise polls `/status` and spawns/teardown threads per device. |

**Display overlay:**
- Cyan horizontal line = crossing threshold
- Coloured bounding box + PersonID label per tracked person
- Orange dots = detected ankle positions
- Filled coloured circle = the actual Y point used for crossing decisions
- Top-left counter = number of people currently inside

---

### [reid_manager.py](reid_manager.py)

Persistent cross-session person identity.

**`EmbeddingExtractor`**
- Backbone: ResNet-50 pretrained on ImageNet (weights: `IMAGENET1K_V2`)
- All layers except the final FC are kept → 2048-dim feature vector
- Input crop is resized to 256×128 (standard Re-ID aspect ratio) and ImageNet-normalised
- Output embedding is L2-normalised

**`ReIDManager`**
- `gallery.pkl` persists across runs — persons seen previously are recognised on next startup
- New track → buffer `min_crops_to_register` embeddings → compute mean → cosine similarity vs gallery
- If best match ≥ `reid_threshold`: merge into existing PersonID, update running mean embedding
- Otherwise: assign new PersonID (P0001, P0002, …)
- Once a track is resolved to a global ID, every subsequent crop updates the gallery mean online

---

### [attendance.py](attendance.py)

**`Session`** — dataclass: `person_id`, `entry_time`, `exit_time`, computed `hours_spent`

**`AttendanceLedger`**
- `enter(person_id)` — records entry timestamp, ignores if person already inside
- `exit(person_id)` — closes the session, appends row to CSV immediately
- `close()` — called on shutdown; exits all currently-inside persons
- `summary()` — prints a pandas grouped summary to terminal on shutdown

**CSV columns:**

| Column | Example |
|---|---|
| PersonID | P0001 |
| Date | 2026-06-03 |
| EntryTime | 09:02:14 |
| ExitTime | 17:45:33 |
| HoursSpent | 8.7219 |

One CSV per device per channel: `attendance_logs/<device_id>_ch<N>.csv`

---

### [config.yaml](config.yaml)

```yaml
# ── Model ──────────────────────────────────────────────────────────
model: yolov8m-pose.pt   # auto-downloaded on first run (~65 MB)
                         # alternatives: yolov8n-pose.pt (faster, less accurate)
                         #               yolov8l-pose.pt (slower, more accurate)
tracker: botsort.yaml    # BoT-SORT multi-object tracker config (bundled with ultralytics)
confidence: 0.50         # YOLO detection confidence threshold (0–1)
iou: 0.45                # NMS IoU threshold — lower = fewer overlapping boxes
device: cpu              # 'cpu' or GPU index e.g. 0, 1

# ── Input ──────────────────────────────────────────────────────────
source: auto             # 'auto' = poll /status API for devices
                         # or set to a direct URL:
                         # http://<ip>:<mjpeg_port>/mjpeg/<device_id>/<channel>
n9_server: ...           # overridden by N9_SERVER_IP + N9_HTTP_PORT in .env
n9_mjpeg_port: 10002     # overridden by N9_MJPEG_PORT in .env
watch_channel: 1         # which camera channel to watch
discovery_interval: 10   # seconds between /status polls (auto mode only)
width: 1280              # requested capture resolution (informational only for MJPEG)
height: 720

# ── Entry/Exit line ────────────────────────────────────────────────
line_y: 0.50             # fraction of frame height (0.0 = top, 1.0 = bottom)
entry_direction: 1       # +1: crossing bottom→top = ENTRY
                         # -1: crossing top→bottom = ENTRY (flip if reversed)

# ── Crossing gate ──────────────────────────────────────────────────
min_track_age: 8         # a track must be seen for this many frames before
                         # a crossing event is accepted — eliminates flash detections

# ── Re-identification ──────────────────────────────────────────────
reid_gallery: reid_gallery/           # directory for gallery.pkl
reid_threshold: 0.72                  # cosine similarity cutoff (0–1)
                                      # lower = more lenient matching (more merges)
                                      # higher = stricter (more new IDs)
min_crops_to_register: 5              # frames needed before assigning a global ID
embedding_update_interval: 30        # update gallery embedding every N frames

# ── Output ─────────────────────────────────────────────────────────
attendance_dir: attendance_logs
display: true            # show OpenCV window (set false for headless/server)
```

---

### [.env](.env)

```
N9_SERVER_IP=...   # server running the N9 relay
N9_HTTP_PORT=...           # port for /status discovery API
N9_MJPEG_PORT=...         # port for MJPEG streams
ATTENDANCE_DIR=attendance_logs
```

Values here override the matching keys in `config.yaml` at startup.

---

## Running

### Prerequisites

- Python 3.10+
- N9 dashcam app active on phone and connected to server

### Setup (first time)

```powershell
cd "Attendance System"
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Models download automatically on first run:
- `yolov8m-pose.pt` — ~65 MB (YOLO)
- `resnet50-11ad3fa6.pth` — ~100 MB (ReID backbone)

### Run

```powershell
venv\Scripts\activate
python tracker.py
```

To use a custom config file:
```powershell
python tracker.py --config path/to/config.yaml
```

Press **Q** in any video window to stop cleanly. CSV rows are flushed on exit.

---

## Tuning Guide

### False positives / wrong crossings

| Problem | Fix |
|---|---|
| Phantom detections firing crossings | Raise `min_track_age` (e.g. 12–15) |
| Real crossings missed | Lower `min_track_age` (e.g. 4–6) |
| Line in wrong position | Adjust `line_y` while watching the display |
| Entry/exit labels swapped | Set `entry_direction: -1` |
| Too many false detections overall | Raise `confidence` (e.g. 0.60) |
| People missed | Lower `confidence` (e.g. 0.40) or switch to `yolov8l-pose.pt` |
| Slow on CPU | Switch to `yolov8n-pose.pt` |

### Re-identification

| Problem | Fix |
|---|---|
| Same person gets multiple IDs across days | Lower `reid_threshold` (e.g. 0.60) |
| Different people merged into one ID | Raise `reid_threshold` (e.g. 0.82) |
| New person takes too long to get an ID | Lower `min_crops_to_register` (e.g. 3) |
| Reset all learned identities | Delete `reid_gallery/gallery.pkl` |

---

## Optional: Fine-tuning

Only needed if the pretrained COCO model misses people in your specific camera angle or lighting.

```powershell
# 1. Install fiftyone
pip install fiftyone

# 2. Download COCO person images (~7 GB, ~40 min)
python download_dataset.py

# 3. Fine-tune
python train.py --data data/dataset.yaml --epochs 50

# 4. Update config.yaml
# model: runs/train/attendance/weights/best.pt
```

---

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────┐
│  N9 Phone App                                           │
│  └─ streams video → server:10002/mjpeg/<id>/1          │
└──────────────────────────┬──────────────────────────────┘
                           │ HTTP multipart/x-mixed-replace
                           ▼
┌─────────────────────────────────────────────────────────┐
│  MJPEGCapture (tracker.py)                              │
│  └─ scans byte stream for ff d8 … ff d9 JPEG frames    │
└──────────────────────────┬──────────────────────────────┘
                           │ numpy BGR frame
                           ▼
┌─────────────────────────────────────────────────────────┐
│  YOLOv8m-pose + BoT-SORT                                │
│  ├─ bounding boxes  (x1,y1,x2,y2)                      │
│  ├─ track IDs       (persistent within session)        │
│  └─ keypoints       17 × (x, y, conf)                  │
└──────────────────────────┬──────────────────────────────┘
                           │
               ┌───────────┴───────────┐
               ▼                       ▼
  feet_y()                    crop_person()
  ankle mean Y or             padded bbox crop
  bbox bottom                         │
               │                       ▼
               │              EmbeddingExtractor
               │              ResNet-50 → 2048-d
               │              L2-norm vector
               │                       │
               │              ReIDManager
               │              buffer → gallery match
               │              → global PersonID
               │                       │
               └───────────┬───────────┘
                           ▼
               LineCrossingTracker
               side-flip + age gate
               → "entry" / "exit"
                           │
                           ▼
               AttendanceLedger
               in-memory sessions
               → CSV append on exit
```
