import argparse
import json
import os
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import yaml
from dotenv import load_dotenv
from ultralytics import YOLO

from attendance import AttendanceLedger
from reid_manager import ReIDManager


def load_config(path="config.yaml"):
    env_path = Path(path).parent / ".env"
    load_dotenv(dotenv_path=env_path if env_path.exists() else ".env")

    with open(path) as f:
        cfg = yaml.safe_load(f)

    ip   = os.getenv("N9_SERVER_IP")
    http = os.getenv("N9_HTTP_PORT")
    mp   = os.getenv("N9_MJPEG_PORT")
    ad   = os.getenv("ATTENDANCE_DIR")

    if ip and http:
        cfg["n9_server"] = f"http://{ip}:{http}"
    if ip:
        cfg["n9_ip"] = ip
    if mp:
        cfg["n9_mjpeg_port"] = int(mp)
    if ad:
        cfg["attendance_dir"] = ad

    Path(cfg["attendance_dir"]).mkdir(parents=True, exist_ok=True)

    print(f"[Config] N9 server  : {cfg['n9_server']}")
    print(f"[Config] MJPEG base : http://{cfg.get('n9_ip', '?')}:{cfg['n9_mjpeg_port']}/mjpeg/")
    print(f"[Config] CSV output : {Path(cfg['attendance_dir']).resolve()}/")
    return cfg


def fetch_online_phones(n9_server: str):
    try:
        raw = urllib.request.urlopen(f"{n9_server}/status", timeout=5).read()
        status = json.loads(raw)
    except Exception as e:
        print(f"[Discovery] Cannot reach {n9_server}/status — {e}")
        return []
    phones = [p for p, info in status.get("devices", {}).items()
              if info.get("authed") and info.get("online")]
    print(f"[Discovery] {len(phones)} device(s) online: {phones}")
    return phones


def make_stream_url(cfg, phone):
    ip   = cfg.get("n9_ip", cfg["n9_server"].split("//")[1].split(":")[0])
    port = cfg["n9_mjpeg_port"]
    ch   = cfg["watch_channel"]
    return f"http://{ip}:{port}/mjpeg/{phone}/{ch}"


class MJPEGCapture:
    """urllib-based MJPEG reader — cv2.VideoCapture-compatible interface."""

    def __init__(self, url, timeout=10):
        self._url = url
        self._timeout = timeout
        self._stream = None
        self._buf = b""
        self._frame_h = 0
        self._open()

    def _open(self):
        try:
            self._stream = urllib.request.urlopen(self._url, timeout=self._timeout)
            self._buf = b""
        except Exception as e:
            print(f"[MJPEGCapture] open failed: {e}")
            self._stream = None

    def isOpened(self):
        return self._stream is not None

    def read(self):
        if self._stream is None:
            return False, None
        try:
            while True:
                a = self._buf.find(b'\xff\xd8')
                if a != -1:
                    b = self._buf.find(b'\xff\xd9', a)
                    if b != -1:
                        jpg = self._buf[a:b + 2]
                        self._buf = self._buf[b + 2:]
                        frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            self._frame_h = frame.shape[0]
                            return True, frame
                        self._buf = self._buf[a + 2:]
                        continue
                chunk = self._stream.read(8192)
                if not chunk:
                    return False, None
                self._buf += chunk
        except Exception:
            return False, None

    def get(self, prop_id):
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return self._frame_h
        return 0

    def set(self, *args):
        pass

    def release(self):
        if self._stream:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None


def open_stream(url):
    return MJPEGCapture(url)


def crop_person(frame, box, pad=0.05):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box.astype(int)
    pw = int((x2-x1)*pad); ph = int((y2-y1)*pad)
    return frame[max(0,y1-ph):min(h,y2+ph), max(0,x1-pw):min(w,x2+pw)]


# COCO keypoint indices for ankles
_KP_LEFT_ANKLE  = 15
_KP_RIGHT_ANKLE = 16
_KP_CONF_MIN    = 0.3  # minimum keypoint confidence to trust


def feet_y(keypoints, box):
    """Return the Y coordinate to use for line-crossing.

    Prefers the mean of visible ankle keypoints (pose model).
    Falls back to the bottom of the bounding box (plain detection model).
    keypoints: numpy array shape (N, 3) — x, y, conf — or None.
    """
    if keypoints is not None and len(keypoints) > _KP_RIGHT_ANKLE:
        pts = []
        for idx in (_KP_LEFT_ANKLE, _KP_RIGHT_ANKLE):
            kp = keypoints[idx]
            if kp[2] >= _KP_CONF_MIN:
                pts.append(kp[1])
        if pts:
            return float(np.mean(pts))
    # fallback: bbox bottom
    return float(box[3])


class LineCrossingTracker:
    def __init__(self, line_y, entry_direction=1, min_age=8):
        self.line_y = line_y
        self.entry_direction = entry_direction
        self.min_age = min_age
        self._last: dict[int, int] = {}
        self._age:  dict[int, int] = {}  # frames seen per track

    def update(self, tid, cy):
        self._age[tid] = self._age.get(tid, 0) + 1
        new = 1 if cy < self.line_y else -1
        old = self._last.get(tid)
        self._last[tid] = new
        if old is None or old == new:
            return None
        if self._age[tid] < self.min_age:
            return None  # too young — likely a false detection
        return "entry" if (1 if new > old else -1) == self.entry_direction else "exit"

    def forget(self, tid):
        self._last.pop(tid, None)
        self._age.pop(tid, None)


_PALETTE = [
    (255,56,56),(255,157,151),(255,112,31),(255,178,29),(207,210,49),
    (72,249,10),(146,204,23),(61,219,134),(26,147,52),(0,212,187),
    (44,153,168),(0,194,255),(52,69,147),(100,115,255),(0,24,236),(132,56,255),
]

def _colour(gid):
    n = int(gid[1:]) if gid and gid.startswith("P") else 0
    return _PALETTE[n % len(_PALETTE)]

def annotate(frame, tracks, gids, kps_map, line_y, inside, label):
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0,255,255), 2)
    cv2.putText(frame, "Entry/Exit", (10, line_y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
    for tid, box in tracks.items():
        gid = gids.get(tid, f"T{tid}")
        col = _colour(gid)
        x1,y1,x2,y2 = box.astype(int)
        cv2.rectangle(frame, (x1,y1), (x2,y2), col, 2)
        cv2.putText(frame, gid, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        # draw ankle keypoints and feet crossing point
        kps = kps_map.get(tid)
        cx = int((x1 + x2) / 2)
        fy = int(feet_y(kps, box))
        cv2.circle(frame, (cx, fy), 5, col, -1)  # feet dot used for crossing
        if kps is not None:
            for idx in (_KP_LEFT_ANKLE, _KP_RIGHT_ANKLE):
                if idx < len(kps) and kps[idx][2] >= _KP_CONF_MIN:
                    ax, ay = int(kps[idx][0]), int(kps[idx][1])
                    cv2.circle(frame, (ax, ay), 4, (0, 165, 255), -1)
    cv2.putText(frame, f"Inside: {inside}  [{label}]", (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,0), 2)
    return frame


class StreamTracker:
    RECONNECT_DELAY = 5
    MAX_FAILS = 30

    def __init__(self, phone, cfg):
        self.phone   = phone
        self.channel = cfg["watch_channel"]
        self.cfg     = cfg
        self.url     = make_stream_url(cfg, phone)
        self.label   = f"{phone[-8:]}/ch{self.channel}"
        csv_path = Path(cfg["attendance_dir"]) / f"{phone}_ch{self.channel}.csv"
        self.ledger  = AttendanceLedger(str(csv_path))
        dev = str(cfg["device"])
        self.reid = ReIDManager(cfg["reid_gallery"], cfg["reid_threshold"],
                                device="cpu" if dev=="cpu" else f"cuda:{dev}")
        self._stop = threading.Event()
        print(f"[{self.label}] CSV → {csv_path}")

    def stop(self):
        self._stop.set()

    def run(self):
        model = YOLO(self.cfg["model"])
        print(f"[{self.label}] Starting — {self.url}")

        while not self._stop.is_set():
            cap = open_stream(self.url)
            if not cap.isOpened():
                print(f"[{self.label}] Not ready, retrying in {self.RECONNECT_DELAY}s …")
                cap.release(); time.sleep(self.RECONNECT_DELAY); continue

            line_y   = None  # set on first frame
            crossing = None
            active, gids, kps_map = {}, {}, {}
            fidx, fails  = 0, 0

            while not self._stop.is_set():
                ret, frame = cap.read()
                if not ret:
                    fails += 1
                    if fails > self.MAX_FAILS:
                        print(f"[{self.label}] Stream lost, reconnecting …"); break
                    time.sleep(0.05); continue
                fails = 0; fidx += 1

                if line_y is None:
                    fh = frame.shape[0]
                    line_y = int(fh * self.cfg["line_y"])
                    crossing = LineCrossingTracker(
                        line_y,
                        self.cfg["entry_direction"],
                        min_age=self.cfg.get("min_track_age", 8),
                    )
                    print(f"[{self.label}] Frame size {frame.shape[1]}x{fh}, line_y={line_y}px")

                results = model.track(frame, persist=True, tracker=self.cfg["tracker"],
                                      conf=self.cfg["confidence"], iou=self.cfg["iou"],
                                      classes=[0], verbose=False)

                current, new_active = set(), {}
                r = results[0]
                if r.boxes is not None and r.boxes.id is not None:
                    boxes = r.boxes.xyxy.cpu().numpy()
                    ids   = r.boxes.id.cpu().numpy().astype(int)
                    # keypoints present when using a pose model
                    all_kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
                    for i, (tid, box) in enumerate(zip(ids, boxes)):
                        current.add(tid); new_active[tid] = box
                        kps = all_kps[i] if all_kps is not None else None
                        kps_map[tid] = kps
                        if fidx % self.cfg["embedding_update_interval"] == 0 or tid not in gids:
                            gid = self.reid.update(tid, crop_person(frame, box),
                                                   min_crops=self.cfg["min_crops_to_register"])
                            if gid: gids[tid] = gid
                        gid = gids.get(tid)
                        if gid:
                            cy = feet_y(kps, box)
                            event = crossing.update(tid, cy)
                            if event == "entry": self.ledger.enter(gid)
                            elif event == "exit": self.ledger.exit(gid)

                for tid in set(active) - current:
                    crossing.forget(tid); self.reid.forget_track(tid)
                    gids.pop(tid, None); kps_map.pop(tid, None)
                active = new_active

                if self.cfg.get("display", True) and line_y is not None:
                    vis = annotate(frame.copy(), active, gids, kps_map, line_y,
                                   len(self.ledger.currently_inside()), self.label)
                    cv2.imshow(f"Attendance — {self.label}", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self._stop.set()

            cap.release()

        self.ledger.close(); self.ledger.summary()
        print(f"[{self.label}] Stopped — CSV: {self.ledger.csv_path}")


def run(config_path="config.yaml"):
    cfg = load_config(config_path)

    if str(cfg.get("source","auto")).startswith("http://"):
        # expect http://ip:port/mjpeg/<phone>/<channel>
        phone = cfg["source"].rstrip("/").split("/")[-2]
        st = StreamTracker(phone, cfg)
        try: st.run()
        except KeyboardInterrupt: st.stop()
        cv2.destroyAllWindows(); return

    running, threads = {}, {}
    try:
        while True:
            for phone in fetch_online_phones(cfg["n9_server"]):
                if phone not in running or not threads[phone].is_alive():
                    st = StreamTracker(phone, cfg)
                    running[phone] = st
                    t = threading.Thread(target=st.run, daemon=True)
                    threads[phone] = t; t.start()
            for phone in list(running):
                if phone not in fetch_online_phones(cfg["n9_server"]):
                    running[phone].stop(); threads[phone].join(10)
                    del running[phone]; del threads[phone]
            time.sleep(cfg.get("discovery_interval", 10))
    except KeyboardInterrupt:
        print("\n[Tracker] Shutting down …")
        for st in running.values(): st.stop()
        for t in threads.values(): t.join(10)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    run(args.config)
