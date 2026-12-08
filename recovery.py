"""Appearance + motion based target recovery.

Changes vs. the original:
- No model loading at import time (FeatureExtractor is created once by the app).
- Crops are embedded in ONE batched forward pass per frame.
- Embedding = MobileNetV2 deep feature + HSV colour histograms (upper/lower body),
  which separates people far better than raw post-ReLU cosine similarity.
- TargetRecovery keeps a fixed true `target_id` and a small gallery of good
  embeddings instead of one drifting moving average.
- Scoring is exposed as `score()` so the app can do one-to-one (Hungarian) matching.
"""
from collections import deque
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

# Calculates the exact middle point of a bounding box.
def center(box):
    x1, y1, x2, y2 = map(float, box)
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)

# Calculates how much two bounding boxes overlap with each other.
def iou(a, b):
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (aa + bb - inter + 1e-9)

class Feature:
    __slots__ = ("deep", "hists")

    # Stores the deep learning math and color histograms for a person.
    def __init__(self, deep, hists):
        self.deep = deep      
        self.hists = hists    

# Compares two people's visual features to give a similarity score.
def appearance_sim(a, b):
    if a is None or b is None:
        return 0.0
    # Stretch post-ReLU cosine similarity from 0.6-1.0 down to 0-1 for better contrast
    deep = float(np.clip((float(np.dot(a.deep, b.deep)) - 0.6) / 0.4, 0.0, 1.0))
    
    cols = [max(0.0, cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
            for h1, h2 in zip(a.hists, b.hists)]
    col = float(np.mean(cols)) if cols else 0.0
    
    # 50% weight on deep features, 50% on color histograms
    return 0.5 * deep + 0.5 * col

class FeatureExtractor:
    # Loads the MobileNetV2 neural network into memory.
    def __init__(self, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights = models.MobileNet_V2_Weights.DEFAULT
        self.net = models.mobilenet_v2(weights=weights).features.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    # Cuts out the exact image of the person from the full video frame.
    @staticmethod
    def _crop(frame, box):
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = map(int, box)
        x1, x2 = max(0, x1), min(W, x2)
        y1, y2 = max(0, y1), min(H, y2)
        
        # Discard boxes that are too small to extract meaningful features
        if x2 - x1 < 8 or y2 - y1 < 16:
            return None
        return frame[y1:y2, x1:x2]

    # Creates color profiles for the person's upper and lower body.
    @staticmethod
    def _hists(crop):
        h = crop.shape[0]
        # Split crop into shirt (15-50%) and pants (50-90%) sections
        parts = [crop[int(0.15 * h):int(0.50 * h)], crop[int(0.50 * h):int(0.90 * h)]]
        out = []
        for p in parts:
            if p.size == 0:
                p = crop
            hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
            hist = cv2.normalize(hist, None, 0, 1, cv2.NORM_MINMAX).flatten().astype(np.float32)
            out.append(hist)
        return out

    # Runs a batch of images through the neural network to get their features.
    @torch.no_grad()
    def extract(self, frame, boxes):
        result = [None] * len(boxes)
        crops, idx = [], []
        
        for i, b in enumerate(boxes):
            c = self._crop(frame, b)
            if c is not None:
                crops.append(c)
                idx.append(i)
                
        if not crops:
            return result

        # Batch process all crops at once to avoid a massive loop bottleneck
        batch = np.stack([cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (64, 128)) for c in crops])
        t = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        t = (t - self.mean) / self.std
        v = F.adaptive_avg_pool2d(self.net(t), (1, 1)).flatten(1)
        v = F.normalize(v, dim=1).cpu().numpy()

        for k, i in enumerate(idx):
            result[i] = Feature(v[k], self._hists(crops[k]))
        return result

class TargetRecovery:
    # Sets up tracking variables for a newly detected person.
    def __init__(self, target_id, threshold=0.60, max_missing=45, gallery_size=8):
        self.target_id = int(target_id)
        self.threshold = threshold
        self.max_missing = max_missing
        self.gallery = deque(maxlen=gallery_size)
        
        self.box = None
        self.prev_center = None
        self.velocity = np.zeros(2, dtype=np.float32)
        self.last_seen = 0
        self.state = "TRACKING"
        self.reacquired_until = -1
        self.reacquisitions = 0

    # Initializes a target's position and features when first seen.
    def acquire(self, box, feat, frame_no):
        self.box = tuple(map(int, box))
        self.prev_center = center(box)
        self.velocity[:] = 0
        self.last_seen = frame_no
        self.state = "TRACKING"
        if feat is not None:
            self.gallery.append(feat)

    # Updates the target's current location and smooths out their speed.
    def mark_seen(self, box, frame_no, feat=None):
        c = center(box)
        if self.prev_center is not None:
            # Exponential moving average to smooth camera jitter
            self.velocity = 0.65 * self.velocity + 0.35 * (c - self.prev_center)
        self.prev_center = c
        self.box = tuple(map(int, box))
        self.last_seen = frame_no
        if feat is not None:
            self.gallery.append(feat)
        self.state = "REACQUIRED" if frame_no <= self.reacquired_until else "TRACKING"

    # Connects a lost ID back to a person when they reappear on screen.
    def relink(self, box, feat, frame_no, show_frames=30):
        self.reacquisitions += 1
        self.reacquired_until = frame_no + show_frames
        self.prev_center = None  # Prevent velocity corruption across the occlusion gap
        self.mark_seen(box, frame_no, feat)

    # Changes a person's status to lost if they are gone too long.
    def update_missing(self, frame_no):
        self.state = "LOST" if self.is_lost(frame_no) else "OCCLUDED / SEARCHING"

    # Checks if a person has been missing longer than the allowed time limit.
    def is_lost(self, frame_no):
        return frame_no - self.last_seen > self.max_missing

    # Calculates how likely a new detection is to be this specific missing person.
    def score(self, box, feat, frame_no):
        if self.box is None:
            return 0.0
            
        age = max(1, frame_no - self.last_seen)
        # Predict location based on velocity (capped at 8 frames to avoid wild guesses)
        predicted = center(self.box) + self.velocity * min(age, 8)
        
        bw = max(1, self.box[2] - self.box[0])
        bh = max(1, self.box[3] - self.box[1])
        scale = max(40.0, float(np.hypot(bw, bh)))
        
        # Search radius grows dynamically based on how long they've been missing
        sigma = scale * min(1.5 + 0.15 * age, 4.0)
        dist = float(np.linalg.norm(center(box) - predicted))
        spatial = float(np.exp(-dist / sigma))

        app = max((appearance_sim(g, feat) for g in self.gallery), default=0.0)
        return 0.35 * spatial + 0.65 * app
