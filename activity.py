from collections import deque
import numpy as np

class ActivityHeuristics:
    """Experimental box-motion heuristics, not a validated activity classifier.
    Time is VIDEO time (frame_no / fps) passed in by the caller, so results do not
    depend on how fast the video is processed.
    """

    # Sets up the history length and cooldown settings for tracking movements.
    def __init__(self, history_size=18, cooldown_seconds=2.0, edge_margin=4):
        self.history_size = history_size
        self.cooldown_seconds = cooldown_seconds
        self.edge_margin = edge_margin
        
        self.history = {}
        self.last_alert = {}

    # Checks the bounding box history to see if the person is running, jumping, or crawling.
    def update(self, track_id, box, frame_shape, t):
        fh, fw = frame_shape[:2]
        x1, y1, x2, y2 = map(float, box)
        w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        touches_edge = (x1 <= self.edge_margin or y1 <= self.edge_margin or
                        x2 >= fw - self.edge_margin or y2 >= fh - self.edge_margin)

        hist = self.history.setdefault(track_id, deque(maxlen=self.history_size))
        hist.append((cx, cy, w, h, t))
        
        # Need at least 5 frames to calculate a reliable motion trend
        if len(hist) < 5:
            return None

        recent = list(hist)[-5:]
        dt = max(1e-3, recent[-1][4] - recent[0][4])
        displacement = np.hypot(recent[-1][0] - recent[0][0], recent[-1][1] - recent[0][1])
        
        # Speed is measured in body-heights per second to account for depth/camera distance
        speed = displacement / max(1.0, h) / dt
        aspect = w / h
        vertical_delta = recent[-1][1] - recent[0][1]

        label = None
        if aspect > 1.35 and h < fh * 0.55 and not touches_edge:
            label = "CRAWLING-LIKE POSTURE"
        elif speed > 2.4:
            label = "RUNNING-LIKE MOTION"
        elif abs(vertical_delta) > 0.45 * h and speed > 0.7:
            label = "JUMPING-LIKE MOTION"

        # Check against the cooldown timer before firing the alert
        if label:
            key = (track_id, label)
            if t - self.last_alert.get(key, -1e9) >= self.cooldown_seconds:
                self.last_alert[key] = t
                return label
        return None

    # Clears out old coordinate data for people who are no longer on the screen.
    def prune(self, keep_ids):
        keep = set(keep_ids)
        for tid in [k for k in self.history if k not in keep]:
            del self.history[tid]
        for key in [k for k in self.last_alert if k[0] not in keep]:
            del self.last_alert[key]
