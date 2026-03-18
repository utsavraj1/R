"""
gesture_detector.py  (v3 — MediaPipe Tasks API, no legacy solutions)
─────────────────────────────────────────────────────────────────────
Compatible with mediapipe >= 0.10.14 (new Tasks-only builds).

Pipeline:
  1. BowDetector (YOLOv8) → find bow + lock player
  2. If player locked → crop frame to player box
  3. MediaPipe PoseLandmarker (Tasks API) on cropped region
  4. Gesture classifier on cropped landmarks
  5. Map card index from full-frame wrist position

Stages:
  waiting → no bow detected / player not locked
  idle    → player locked but arms at rest
  aim     → both wrists raised and spread apart
  draw    → wrist distance increasing
  release → wrist distance drops sharply (fire!)
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import os
from typing import Any, cast
from collections import deque
from bow_detector import BowDetector

# ── MediaPipe Tasks API ───────────────────────
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions

# ── Pose landmark indices (BlazePose 33-point model) ──
LEFT_WRIST     = 15
RIGHT_WRIST    = 16
LEFT_SHOULDER  = 11
RIGHT_SHOULDER = 12

# Skeleton connections to draw (subset of BlazePose)
_POSE_CONNECTIONS = [
    (11, 12),   # shoulders
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 23), (12, 24),  # torso sides
    (23, 24),            # hips
    (23, 25), (25, 27),  # left leg
    (24, 26), (26, 28),  # right leg
]

# ── Gesture constants ─────────────────────────
WRIST_SPREAD_THRESHOLD = 0.22
DRAW_DELTA_THRESHOLD   = 0.015
RELEASE_DROP_THRESHOLD = 0.04
RELEASE_COOLDOWN_SEC   = 1.5
HISTORY_LEN            = 8
AIM_HEIGHT_THRESHOLD   = 0.55
CARD_BOUNDARIES        = [0.25, 0.50, 0.75]
CAMERA_WIDTH           = 640
CAMERA_HEIGHT          = 480
CAMERA_FPS             = 30
STREAM_MAX_WIDTH       = 480
JPEG_QUALITY           = 70
LOCKED_YOLO_INTERVAL   = 4
UNLOCKED_YOLO_INTERVAL = 2

# Model path — pose_landmarker_lite.task must be in the same folder
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(_SCRIPT_DIR, 'pose_landmarker_lite.task')


def _build_landmarker() -> Any:
    """Create a PoseLandmarker for single-image (non-live) inference."""
    base_opts = _mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options   = PoseLandmarkerOptions(
        base_options=base_opts,
        running_mode=_mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        output_segmentation_masks=False,
    )
    return PoseLandmarker.create_from_options(options)


def _draw_landmarks(frame, landmarks_list):
    """
    Draw pose skeleton on frame using raw cv2 — no legacy API needed.
    landmarks_list: list of poses, each a list of NormalizedLandmark.
    """
    h, w = frame.shape[:2]
    for lm_list in landmarks_list:
        # Draw connections
        for (a, b) in _POSE_CONNECTIONS:
            if a < len(lm_list) and b < len(lm_list):
                x1 = int(lm_list[a].x * w)
                y1 = int(lm_list[a].y * h)
                x2 = int(lm_list[b].x * w)
                y2 = int(lm_list[b].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (200, 130, 30), 2)
        # Draw joints
        for lm in lm_list:
            cx = int(lm.x * w)
            cy = int(lm.y * h)
            cv2.circle(frame, (cx, cy), 3, (240, 180, 41), -1)


class GestureDetector:
    """
    Full pipeline: YOLOv8 bow detection → player lock
    → MediaPipe PoseLandmarker → gesture classification.
    Runs in background thread.
    """

    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self.cap          = None
        self._landmarker  = None
        self.running      = False
        self._thread      = None
        self._lock        = threading.Lock()
        self._latest_jpeg = None
        self._cached_bow_result = {
            'persons': [],
            'bow_box': None,
            'bow_confidence': 0.0,
            'player_box': None,
            'player_locked': False,
            'player_count': 0,
            'bow_detected': False,
        }
        self._last_bow_detect_frame = -1

        # Public state
        self._state = {
            'stage':          'waiting',
            'card_index':     -1,
            'confidence':     0.0,
            'wrist_dist':     0.0,
            'player_locked':  False,
            'bow_detected':   False,
            'bow_confidence': 0.0,
            'player_count':   0,
            'frame_count':    0
        }

        # Gesture history
        self._dist_history   = deque(maxlen=HISTORY_LEN)
        self._last_release   = 0.0
        self._prev_dist      = 0.0
        self._draw_confirmed = False

        # YOLOv8 bow detector
        self._bow_detector = BowDetector()

    # ── Public API ─────────────────────────────

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print("[GestureDetector] Started on camera", self.camera_index)

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
        print("[GestureDetector] Stopped.")

    def get_state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def get_frame(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    # ── Detection loop ──────────────────────────

    def _run(self):
        backend = cv2.CAP_DSHOW if os.name == 'nt' and hasattr(cv2, 'CAP_DSHOW') else 0
        self.cap = cv2.VideoCapture(self.camera_index, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fourcc = getattr(cv2, 'VideoWriter_fourcc', None)
        if callable(fourcc):
            fourcc_value = cast(Any, fourcc)(*'MJPG')
            self.cap.set(cv2.CAP_PROP_FOURCC, float(fourcc_value))

        self._landmarker = _build_landmarker()
        frame_count = 0

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame_count += 1
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            # ── Step 1: YOLOv8 bow + person detection ──
            detect_interval = (
                LOCKED_YOLO_INTERVAL
                if self._cached_bow_result['player_locked']
                else UNLOCKED_YOLO_INTERVAL
            )
            should_detect_bow = (
                self._last_bow_detect_frame < 0 or
                (frame_count - self._last_bow_detect_frame) >= detect_interval
            )

            if should_detect_bow:
                self._cached_bow_result = self._bow_detector.detect(frame)
                self._last_bow_detect_frame = frame_count

            bow_result     = self._cached_bow_result
            player_locked  = bow_result['player_locked']
            bow_detected   = bow_result['bow_detected']
            bow_confidence = bow_result['bow_confidence']
            player_count   = bow_result['player_count']

            self._bow_detector.annotate(frame, bow_result)

            stage      = 'waiting'
            card_index = -1
            confidence = 0.0
            wrist_dist = 0.0

            # ── Step 2: Run pose only on locked player ──
            if player_locked and bow_result['player_box']:
                x1, y1, x2, y2 = bow_result['player_box']

                pad = 30
                cx1 = max(0, x1 - pad)
                cy1 = max(0, y1 - pad)
                cx2 = min(w, x2 + pad)
                cy2 = min(h, y2 + pad)
                crop = frame[cy1:cy2, cx1:cx2]

                if crop.size > 0:
                    ch, cw = crop.shape[:2]

                    # ── Step 3: MediaPipe PoseLandmarker ──
                    rgb      = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB, data=rgb
                    )
                    result = self._landmarker.detect(mp_image)

                    if result.pose_landmarks:
                        lm = result.pose_landmarks[0]  # first pose

                        l_wrist    = lm[LEFT_WRIST]
                        r_wrist    = lm[RIGHT_WRIST]
                        l_shoulder = lm[LEFT_SHOULDER]
                        r_shoulder = lm[RIGHT_SHOULDER]

                        min_vis = min(
                            l_wrist.visibility,    r_wrist.visibility,
                            l_shoulder.visibility, r_shoulder.visibility
                        )
                        confidence = min_vis

                        if min_vis > 0.5:
                            wrist_dist = np.sqrt(
                                (l_wrist.x - r_wrist.x) ** 2 +
                                (l_wrist.y - r_wrist.y) ** 2
                            )
                            self._dist_history.append(wrist_dist)
                            smooth_dist = float(np.mean(self._dist_history))

                            wrists_raised = (
                                l_wrist.y < AIM_HEIGHT_THRESHOLD and
                                r_wrist.y < AIM_HEIGHT_THRESHOLD
                            )

                            now   = time.time()
                            stage = self._classify_stage(
                                smooth_dist, wrists_raised, now
                            )
                            self._prev_dist = smooth_dist
                            wrist_dist      = smooth_dist

                            if stage in ('aim', 'draw', 'release'):
                                full_x     = (cx1 + l_wrist.x * cw) / w
                                card_index = self._classify_card(full_x)

                        _draw_landmarks(crop, result.pose_landmarks)
                        frame[cy1:cy2, cx1:cx2] = crop

                    else:
                        stage = 'idle'
            else:
                self._dist_history.clear()
                self._draw_confirmed = False
                stage = 'waiting'

            self._draw_hud(frame, stage, card_index, wrist_dist,
                           player_locked, bow_detected)

            if w > STREAM_MAX_WIDTH:
                preview_h = int(h * STREAM_MAX_WIDTH / w)
                preview_frame = cv2.resize(
                    frame,
                    (STREAM_MAX_WIDTH, preview_h),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                preview_frame = frame

            _, jpeg = cv2.imencode(
                '.jpg', preview_frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            with self._lock:
                self._state = {
                    'stage':          stage,
                    'card_index':     card_index,
                    'confidence':     round(confidence, 3),
                    'wrist_dist':     round(wrist_dist, 4),
                    'player_locked':  player_locked,
                    'bow_detected':   bow_detected,
                    'bow_confidence': bow_confidence,
                    'player_count':   player_count,
                    'frame_count':    frame_count
                }
                self._latest_jpeg = jpeg.tobytes()

        self._landmarker.close()

    # ── Gesture classifier ──────────────────────

    def _classify_stage(self, smooth_dist, wrists_raised, now):
        if smooth_dist >= WRIST_SPREAD_THRESHOLD and wrists_raised:
            delta         = smooth_dist - self._prev_dist
            release_ready = (now - self._last_release) > RELEASE_COOLDOWN_SEC

            if (self._draw_confirmed and
                    delta < -RELEASE_DROP_THRESHOLD and
                    release_ready):
                self._last_release   = now
                self._draw_confirmed = False
                return 'release'
            elif delta > DRAW_DELTA_THRESHOLD:
                self._draw_confirmed = True
                return 'draw'
            else:
                return 'aim'
        else:
            self._draw_confirmed = False
            return 'idle'

    def _classify_card(self, x_norm):
        if x_norm < CARD_BOUNDARIES[0]:
            return 0
        elif x_norm < CARD_BOUNDARIES[1]:
            return 1
        elif x_norm < CARD_BOUNDARIES[2]:
            return 2
        else:
            return 3

    def _draw_hud(self, frame, stage, card_index, dist,
                  player_locked, bow_detected):
        h, w = frame.shape[:2]
        stage_colors = {
            'waiting': (100, 100, 100),
            'idle':    (160, 160, 160),
            'aim':     (57, 227, 200),
            'draw':    (41, 180, 240),
            'release': (80, 80, 235)
        }
        color = stage_colors.get(stage, (255, 255, 255))
        cv2.putText(frame, f'GESTURE: {stage.upper()}',
                    (12, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if card_index >= 0:
            cv2.putText(frame, f'TARGET CARD: {card_index}',
                        (12, h - 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (240, 180, 41), 2)
        bar_w = int(dist * w * 2)
        cv2.rectangle(frame,
                      (w - 140, h - 24),
                      (w - 140 + min(bar_w, 120), h - 10),
                      color, -1)