import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

try:                                    # run as: python -m src.tracker_app
    from .recovery import FeatureExtractor, TargetRecovery, iou
    from .activity import ActivityHeuristics
    from .event_logger import EventLogger
except ImportError:                     # run as: python src/tracker_app.py
    from recovery import FeatureExtractor, TargetRecovery, iou
    from activity import ActivityHeuristics
    from event_logger import EventLogger


class TrackerApp:
    def __init__(self, source, output_path, csv_path, model_path="yolo11n.pt",
                 confidence=0.30, max_missing_frames=450, tracker="botsort.yaml",
                 tracking_csv="outputs/tracks.csv", reacquire_threshold=0.60,
                 min_confirm_frames=25, feature_refresh=10, show=True):
        self.source = source
        self.output_path = Path(output_path)
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.tracker = tracker
        self.reacquire_threshold = reacquire_threshold
        self.max_missing_frames = max_missing_frames
        self.min_confirm_frames = min_confirm_frames
        self.feature_refresh = feature_refresh
        self.show = show

        self.extractor = FeatureExtractor()
        self.active_targets = {}   # true_id -> TargetRecovery
        self.id_mapping = {}       # raw tracker id -> true id
        self.pending = {}          # raw id -> probation info
        self.alerts = {}           # true_id -> (label, show_until_frame)

        # Restricted zone & target lock state
        self.zone_poly = None      # np.ndarray of shape (N, 2)
        self.in_zone = set()       # true_ids currently inside the zone
        self.locked_id = None      # true_id locked by user click
        self.latest_final = []     # latest frame's (true_id, box, conf)

        self.activity = ActivityHeuristics()
        self.eventlog = EventLogger(csv_path)
        self.tracklog = Path(tracking_csv)
        self.tracklog.parent.mkdir(parents=True, exist_ok=True)
        self.frame_number = 0
        self.fps = 25.0
        self.writer = None
        self.window = "Robust Human Detection & Acquisition"

    # ------------------------------------------------------------------ utils
    def log(self, tid, event, details=""):
        self.eventlog.log(tid, event, self.frame_number, details,
                          video_time=self.frame_number / self.fps)

    @staticmethod
    def _isolated(box, others, max_iou=0.10):
        return all(iou(box, o) < max_iou for o in others)

    def _on_lock_click(self, event, x, y, flags, param):
        """Click any person's bounding box during playback to lock onto them."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for true_id, (x1, y1, x2, y2), _ in reversed(self.latest_final):
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.locked_id = true_id
                self.log(true_id, "TARGET_LOCKED", "User clicked target")
                print(f"[LOCKED] Target ID {true_id}")
                return

    def _select_zone(self, frame):
        """Interactive polygon selector on the first frame."""
        points = []
        H, W = frame.shape[:2]
        s = max(0.5, H / 720.0)
        th = max(1, int(round(2 * s)))

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN and points:
                points.pop()

        cv2.setMouseCallback(self.window, on_mouse)

        while True:
            canvas = frame.copy()
            if len(points) >= 2:
                pts = np.array(points, dtype=np.int32)
                if len(points) >= 3:
                    overlay = canvas.copy()
                    cv2.fillPoly(overlay, [pts], (0, 255, 255))
                    cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)
                    cv2.polylines(canvas, [pts], True, (0, 255, 255), th + 1)
                else:
                    cv2.polylines(canvas, [pts], False, (0, 255, 255), th + 1)

            for p in points:
                cv2.circle(canvas, p, int(6 * s), (0, 0, 255), -1)

            msg = "Left-click: add point | Right-click: undo | Enter/Space: confirm | S: skip"
            cv2.rectangle(canvas, (10, 10), (W - 10, int(55 * s)), (20, 20, 20), -1)
            cv2.putText(canvas, msg, (20, int(40 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (0, 255, 255), th)

            cv2.imshow(self.window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 32):  # Enter or Space
                if len(points) >= 3:
                    self.zone_poly = np.array(points, dtype=np.int32)
                    break
            elif key in (ord("s"), ord("S"), 27):  # S or Esc to skip
                self.zone_poly = None
                break

        # Switch mouse callback to click-to-lock for playback
        cv2.setMouseCallback(self.window, self._on_lock_click)

    def _detect(self, frame):
        result = self.model.track(frame, persist=True, tracker=self.tracker, classes=[0],
                                  conf=self.confidence, iou=0.5, verbose=False)[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        ids = result.boxes.id.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        return [(int(t), tuple(map(int, b)), float(c)) for b, t, c in zip(boxes, ids, confs)]

    # ------------------------------------------------------------- main step
    def _process_frame(self, frame):
        f = self.frame_number
        raw_tracks = self._detect(frame)

        known, unknown = [], []
        for raw, box, conf in raw_tracks:
            if raw in self.id_mapping or raw in self.active_targets:
                known.append((raw, self.id_mapping.get(raw, raw), box, conf))
            else:
                unknown.append((raw, box, conf))

        seen_true, dedup = set(), []
        for item in known:
            if item[1] not in seen_true:
                seen_true.add(item[1])
                dedup.append(item)
        known = dedup

        unknown_ids = {r for r, _, _ in unknown}
        for r in [r for r in self.pending if r not in unknown_ids]:
            del self.pending[r]
        for raw, box, conf in unknown:
            p = self.pending.setdefault(raw, {"n": 0})
            p["n"] += 1

        all_boxes = [b for _, b, _ in raw_tracks]
        need = {}
        for raw, box, _ in unknown:
            need[raw] = len(need)
        for raw, true, box, conf in known:
            tgt = self.active_targets[true]
            if (f - tgt.last_seen >= self.feature_refresh or f % self.feature_refresh == 0
                    ) and conf >= 0.5 and self._isolated(box, [b for b in all_boxes if b != box]):
                need[raw] = len(need)
        box_of = {r: b for r, b, _ in raw_tracks}
        order = sorted(need, key=need.get)
        feats = dict(zip(order, self.extractor.extract(frame, [box_of[r] for r in order])))

        visible_true = set()
        final = []
        for raw, true, box, conf in known:
            self.active_targets[true].mark_seen(box, f, feats.get(raw))
            visible_true.add(true)
            final.append((true, box, conf))

        lost = []
        for tid, t in self.active_targets.items():
            if tid not in visible_true:
                t.update_missing(f)
                if t.state != "LOST":
                    lost.append(t)

        matched_raw = set()
        cand = [(r, b, c) for r, b, c in unknown if feats.get(r) is not None]
        if lost and cand:
            score = np.zeros((len(lost), len(cand)))
            for i, t in enumerate(lost):
                for j, (r, b, c) in enumerate(cand):
                    score[i, j] = t.score(b, feats[r], f)
            rows, cols = linear_sum_assignment(1.0 - score)
            for i, j in zip(rows, cols):
                if score[i, j] >= self.reacquire_threshold:
                    raw, box, conf = cand[j]
                    tgt = lost[i]
                    self.id_mapping[raw] = tgt.target_id
                    tgt.relink(box, feats[raw], f)
                    visible_true.add(tgt.target_id)
                    final.append((tgt.target_id, box, conf))
                    matched_raw.add(raw)
                    self.pending.pop(raw, None)
                    self.log(tgt.target_id, "AUTO_REACQUIRED",
                             f"from raw {raw} score={score[i, j]:.2f}")

        for raw, box, conf in unknown:
            if raw in matched_raw:
                continue
            if self.pending.get(raw, {}).get("n", 0) >= self.min_confirm_frames:
                tgt = TargetRecovery(raw, self.reacquire_threshold, self.max_missing_frames)
                tgt.acquire(box, feats.get(raw), f)
                self.active_targets[raw] = tgt
                self.pending.pop(raw, None)
                visible_true.add(raw)
                final.append((raw, box, conf))
                self.log(raw, "AUTO_ACQUIRED", "New target confirmed")

        if f % 100 == 0:
            self.activity.prune(t for t, s in self.active_targets.items() if s.state != "LOST")

        self.latest_final = final
        return final

    # ----------------------------------------------------------------- drawing
    def _draw(self, frame, final, track_writer):
        H, W = frame.shape[:2]
        s = max(0.4, H / 720.0)
        th = max(1, int(round(2 * s)))
        t = self.frame_number / self.fps

        # Check who is inside the restricted zone
        currently_in_zone = set()
        breached = False
        if self.zone_poly is not None:
            for true_id, (x1, y1, x2, y2), _ in final:
                foot_point = (float((x1 + x2) // 2), float(y2))
                if cv2.pointPolygonTest(self.zone_poly, foot_point, False) >= 0:
                    currently_in_zone.add(true_id)
                    if true_id not in self.in_zone:
                        self.log(true_id, "ZONE_BREACH", "Entered restricted zone")
            self.in_zone = currently_in_zone

            breached = len(currently_in_zone) > 0
            zone_color = (0, 0, 255) if breached else (0, 255, 255)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [self.zone_poly], zone_color)
            cv2.addWeighted(overlay, 0.25 if breached else 0.15, frame, 0.75 if breached else 0.85, 0, frame)
            cv2.polylines(frame, [self.zone_poly], True, zone_color, th + 1)

        for true_id, (x1, y1, x2, y2), conf in final:
            state = self.active_targets[true_id].state
            in_restricted = true_id in currently_in_zone
            is_locked = (true_id == self.locked_id)

            if in_restricted:
                color = (0, 0, 255)
            elif is_locked:
                color = (0, 255, 255)
            elif state == "REACQUIRED":
                color = (0, 255, 0)
            else:
                color = ((60 + true_id * 29) % 255, (100 + true_id * 17) % 255, (170 + true_id * 11) % 255)

            box_th = th + 3 if is_locked else th + 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_th)

            prefix = "LOCKED " if is_locked else ""
            suffix = " | IN ZONE" if in_restricted else f" | {conf:.2f}"
            cv2.putText(frame, f"{prefix}ID {true_id}{suffix}", (x1, max(int(30 * s), y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, color, th)
            track_writer.writerow([f"{t:.3f}", self.frame_number, true_id,
                                   x1, y1, x2, y2, f"{conf:.4f}", state])

            alert = self.activity.update(true_id, (x1, y1, x2, y2), frame.shape, t)
            if alert:
                self.log(true_id, "HEURISTIC_ALERT", alert)
                self.alerts[true_id] = (alert, self.frame_number + int(1.5 * self.fps))
            if true_id in self.alerts:
                label, until = self.alerts[true_id]
                if self.frame_number <= until:
                    cv2.putText(frame, label, (x1, min(H - 10, y2 + int(28 * s))),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (0, 0, 255), th)
                else:
                    del self.alerts[true_id]

        # Top HUD
        y_hud = int(40 * s)
        cv2.putText(frame, f"Unique people: {len(self.active_targets)}", (15, y_hud),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (0, 255, 255), th)

        if self.locked_id is not None and self.locked_id in self.active_targets:
            y_hud += int(42 * s)
            l_state = self.active_targets[self.locked_id].state
            l_color = (0, 255, 255) if l_state in ("TRACKING", "REACQUIRED") else (0, 165, 255)
            if l_state == "LOST":
                l_color = (0, 0, 255)
            cv2.putText(frame, f"LOCKED TARGET ID {self.locked_id}: {l_state}", (15, y_hud),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, l_color, th + 1)

        if breached:
            y_hud += int(42 * s)
            cv2.putText(frame, "RESTRICTED ZONE BREACH!", (15, y_hud),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, (0, 0, 255), th + 1)

        if self.show:
            cv2.putText(frame, "Click: lock target | C: clear lock | Q: quit", (15, H - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (255, 255, 255), max(1, th - 1))

    # --------------------------------------------------------------------- run
    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.eventlog.close()
            raise RuntimeError(f"Cannot open source: {self.source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 120 else 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = cv2.VideoWriter(str(self.output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                      self.fps, (w, h))
        if self.show:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window, 1280, 720)
            ok, first_frame = cap.read()
            if ok:
                self._select_zone(first_frame)
                if isinstance(self.source, (str, Path)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        track_file = self.tracklog.open("w", newline="", encoding="utf-8")
        track_writer = csv.writer(track_file)
        track_writer.writerow(["video_time_s", "frame", "track_id", "x1", "y1", "x2", "y2",
                               "confidence", "state"])
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                self.frame_number += 1
                final = self._process_frame(frame)
                self._draw(frame, final, track_writer)
                self.writer.write(frame)
                if self.show:
                    cv2.imshow(self.window, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    elif key in (ord("c"), ord("C")) and self.locked_id is not None:
                        self.log(self.locked_id, "TARGET_UNLOCKED", "User cleared lock")
                        self.locked_id = None
        finally:
            cap.release()
            if self.writer:
                self.writer.release()
            self.eventlog.close()
            track_file.close()
            if self.show:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    app = TrackerApp(
        source="test_video.mp4",
        output_path="outputs/annotated_output.mp4",
        csv_path="outputs/tracking_events.csv",
        max_missing_frames=450,
        show=True,
    )
    app.run()
