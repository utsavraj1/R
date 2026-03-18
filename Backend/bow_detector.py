"""
bow_detector.py
────────────────────────────────────────────────
YOLOv8-based bow prop + person detector.

Strategy (no training needed):
  - Detects all 'person' instances in frame
  - Detects bow proxy objects:
        stick-like object (COCO class 39) — primary proxy
    elongated bow-like object (COCO class 34) — fallback
    'frisbee'      (COCO class 29) — circular prop fallback
  - Locks onto the person whose bounding box
    overlaps most with the detected bow region
  - If no bow detected → player_locked = False
  - If bow detected but no person overlaps → keep scanning

Usage (standalone test):
  python bow_detector.py
"""

import cv2
import numpy as np
import os
import torch
from ultralytics import YOLO
import time

# ── COCO class IDs relevant to bow detection ──
# We use bow-like COCO proxy classes (no dedicated 'bow' class in COCO)
PERSON_CLASS_ID   = 0    # COCO: person
BAT_CLASS_ID      = 34   # COCO class 34       ← elongated bow-like fallback
FRISBEE_CLASS_ID  = 29   # COCO: frisbee       ← circular prop fallback
BOTTLE_CLASS_ID   = 39   # COCO: bottle        ← stick-like primary proxy

# Priority list: try these COCO classes as bow proxy
BOW_PROXY_CLASSES = [BOTTLE_CLASS_ID, BAT_CLASS_ID, FRISBEE_CLASS_ID]

# ── Thresholds ────────────────────────────────
PERSON_CONF      = 0.50   # min confidence to count a person
BOW_CONF         = 0.30   # min confidence to count a bow proxy
OVERLAP_THRESH   = 0.15   # min IoU to lock person as player
LOCK_TIMEOUT_SEC = 2.0    # seconds before lock resets if bow lost
YOLO_IMAGE_SIZE  = 416    # lower than default 640 for faster CPU inference
YOLO_MAX_DET     = 8      # enough for player + prop candidates in this game
YOLO_WARMUP_SIZE = 320    # small one-time warmup to reduce first-frame lag


class BowDetector:
    """
    Detects bow prop and locks onto the player holding it.
    Uses YOLOv8n (nano) — fast, no GPU needed.
    """

    def __init__(self, model_path: str = 'yolov8n.pt'):
        """
        Args:
            model_path: Path to YOLOv8 weights.
                        'yolov8n.pt' auto-downloads on first run (~6MB).
        """
        cpu_threads = max(1, min(4, (os.cpu_count() or 1)))
        torch.set_num_threads(cpu_threads)

        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        print("[BowDetector] Loading YOLOv8n model...")
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.model.fuse()
        self._warmup_model()
        print(f"[BowDetector] Device: {self.device}")
        print("[BowDetector] Model loaded ✓")

        # Lock state
        self._player_locked   = False
        self._player_box      = None   # (x1,y1,x2,y2)
        self._bow_box         = None
        self._bow_confidence  = 0.0
        self._last_bow_seen   = 0.0    # timestamp
        self._player_count    = 0

    # ── Public API ─────────────────────────────

    def detect(self, frame: np.ndarray) -> dict:
        """
        Run YOLOv8 on frame.
        Returns detection result dict.
        """
        h, w = frame.shape[:2]

        # Run inference (verbose=False suppresses per-frame prints)
        results = self.model(
            frame,
            verbose=False,
            conf=0.25,
            imgsz=YOLO_IMAGE_SIZE,
            max_det=YOLO_MAX_DET,
            classes=[PERSON_CLASS_ID, *BOW_PROXY_CLASSES],
            device=self.device,
            half=self.device.startswith('cuda'),
        )[0]

        persons   = []
        bow_boxes = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            b = {'box': (x1, y1, x2, y2), 'conf': conf, 'cls': cls_id}

            if cls_id == PERSON_CLASS_ID and conf >= PERSON_CONF:
                persons.append(b)

            elif cls_id in BOW_PROXY_CLASSES and conf >= BOW_CONF:
                bow_boxes.append(b)

        self._player_count = len(persons)

        # Pick best bow box (highest confidence)
        bow_box      = None
        bow_conf     = 0.0
        if bow_boxes:
            best_bow     = max(bow_boxes, key=lambda b: b['conf'])
            bow_box      = best_bow['box']
            bow_conf     = best_bow['conf']
            self._last_bow_seen = time.time()

        # Check lock timeout
        now = time.time()
        bow_timeout = (now - self._last_bow_seen) > LOCK_TIMEOUT_SEC

        # Lock logic
        player_box    = None
        player_locked = False

        if bow_box and persons:
            # Find person with highest overlap with bow box
            best_person  = self._find_player(persons, bow_box)
            if best_person:
                player_box    = best_person['box']
                player_locked = True
        elif self._player_locked and not bow_timeout:
            # Keep existing lock briefly even if bow momentarily lost
            player_box    = self._player_box
            player_locked = True
        
        if bow_timeout:
            player_locked = False
            player_box    = None

        # Update internal state
        self._player_locked  = player_locked
        self._player_box     = player_box
        self._bow_box        = bow_box
        self._bow_confidence = bow_conf

        return {
            'persons':        persons,
            'bow_box':        bow_box,
            'bow_confidence': round(bow_conf, 3),
            'player_box':     player_box,
            'player_locked':  player_locked,
            'player_count':   len(persons),
            'bow_detected':   bow_box is not None
        }

    def annotate(self, frame: np.ndarray, result: dict) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame.
        GREEN  = locked player
        RED    = other people
        YELLOW = bow proxy object
        """
        player_box = result['player_box']
        bow_box    = result['bow_box']
        persons    = result['persons']

        # Draw all persons
        for p in persons:
            x1, y1, x2, y2 = p['box']
            is_player = (
                player_box is not None and
                p['box'] == player_box
            )
            if is_player:
                color = (57, 255, 20)   # bright green
                label = f"PLAYER  {p['conf']:.0%}"
                thick = 3
            else:
                color = (60, 60, 235)   # red
                label = f"Not Player  {p['conf']:.0%}"
                thick = 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            cv2.putText(frame, label,
                        (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # Draw bow box
        if bow_box:
            bx1, by1, bx2, by2 = bow_box
            cv2.rectangle(frame, (bx1, by1), (bx2, by2),
                          (0, 220, 255), 2)   # yellow
            cv2.putText(frame,
                        f"Dhanush {result['bow_confidence']:.0%}",
                        (bx1, by1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 220, 255), 2)

        # Lock status top-left
        lock_txt   = "PLAYER LOCKED" if result['player_locked'] else "Scanning for Dhanush..."
        lock_color = (57, 255, 20) if result['player_locked'] else (60, 60, 235)
        cv2.putText(frame, lock_txt,
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, lock_color, 2)

        # People count top-right
        h, w = frame.shape[:2]
        count_txt = f"People: {result['player_count']}"
        cv2.putText(frame, count_txt,
                    (w - 140, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (200, 200, 200), 2)

        return frame

    def get_player_crop(
        self,
        frame: np.ndarray,
        padding: int = 30,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        """
        Returns (cropped frame, crop bounding box) around the locked player.
        Returns None if no player is locked.
        """
        if not self._player_locked or self._player_box is None:
            return None

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self._player_box

        # Add padding and clamp to frame bounds
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)

        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

    # ── Helpers ─────────────────────────────────

    def _find_player(self, persons: list, bow_box: tuple) -> dict | None:
        """
        Find the person with highest IoU overlap with bow_box.
        Returns None if no person exceeds OVERLAP_THRESH.
        """
        best       = None
        best_iou   = OVERLAP_THRESH  # minimum threshold

        for person in persons:
            iou = self._compute_iou(person['box'], bow_box)
            if iou > best_iou:
                best_iou = iou
                best     = person

        # Fallback: if no overlap but only 1 person, lock them
        if best is None and len(persons) == 1:
            best = persons[0]

        return best

    def _compute_iou(self, boxA: tuple, boxB: tuple) -> float:
        """Standard Intersection over Union."""
        ax1, ay1, ax2, ay2 = boxA
        bx1, by1, bx2, by2 = boxB

        # Intersection
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        inter_w = max(0, ix2 - ix1)
        inter_h = max(0, iy2 - iy1)
        inter   = inter_w * inter_h

        if inter == 0:
            return 0.0

        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union  = area_a + area_b - inter

        return inter / union if union > 0 else 0.0

    def _warmup_model(self) -> None:
        warmup = np.zeros((YOLO_WARMUP_SIZE, YOLO_WARMUP_SIZE, 3), dtype=np.uint8)
        self.model(
            warmup,
            verbose=False,
            conf=0.25,
            imgsz=YOLO_WARMUP_SIZE,
            max_det=1,
            classes=[PERSON_CLASS_ID],
            device=self.device,
            half=self.device.startswith('cuda'),
        )


# ── Standalone test ───────────────────────────
if __name__ == '__main__':
    print("Starting BowDetector standalone test...")
    print("Hold a bow-like prop / stick in front of camera")
    print("Press Q to quit\n")

    detector = BowDetector()
    cap      = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame  = cv2.flip(frame, 1)
        result = detector.detect(frame)
        frame  = detector.annotate(frame, result)

        # Print state
        print(
            f"\rLocked={result['player_locked']} | "
            f"Bow={result['bow_detected']} ({result['bow_confidence']:.0%}) | "
            f"People={result['player_count']}     ",
            end='', flush=True
        )

        cv2.imshow('BowDetector Test', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()