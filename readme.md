# 🏹 Banking Focus Challenge

Interactive gesture game that combines YOLOv8 player detection, MediaPipe pose tracking, and a browser UI with four target cards.

## What This Project Does

- Detects people and bow-like props with YOLOv8n.
- Locks onto the player holding the bow proxy.
- Runs MediaPipe Pose on the locked player crop.
- Classifies gesture stages: waiting, idle, aim, draw, release.
- Maps wrist position to one of 4 aspiration cards.
- Streams annotated video and gesture state through Flask endpoints.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER LAYER                                  │
│          Person holding Dhanush (bow prop) in front of camera       │
└──────────────────────────────┬──────────────────────────────────────┘
                               │  (video stream)
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    PYTHON BACKEND  (:5000)                          │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                   gesture_detector.py                        │  │
│  │                                                              │  │
│  │  ┌─────────────────┐   ┌──────────────────┐   ┌──────────┐  │  │
│  │  │  bow_detector   │   │  MediaPipe Pose  │   │ Gesture  │  │  │
│  │  │   (YOLOv8n)     │──▶│  (on player crop)│──▶│ Classify │  │  │
│  │  │                 │   │                  │   │          │  │  │
│  │  │ • Detect person │   │ • 33 landmarks   │   │ IDLE     │  │  │
│  │  │ • Detect bow    │   │ • Wrist distance │   │ AIM      │  │  │
│  │  │ • IoU lock      │   │ • Arm angle      │   │ DRAW     │  │  │
│  │  │ • Player box    │   │ • Height check   │   │ RELEASE  │  │  │
│  │  └─────────────────┘   └──────────────────┘   └──────────┘  │  │
│  │          │                                          │         │  │
│  │          ▼                                          ▼         │  │
│  │    player_locked                             card_index(0-3)  │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                        app.py (Flask)                        │  │
│  │                                                              │  │
│  │   GET /gesture-status  ──▶  JSON state every 100ms          │  │
│  │   GET /video-feed      ──▶  MJPEG annotated camera stream   │  │
│  │   GET /health          ──▶  { status: "ok" }                │  │
│  └──────────────────────────────────────────────────────────────┘  │
└──────────────────────────────┬──────────────────────────────────────┘
                               │  HTTP (localhost:5000)
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   JAVASCRIPT FRONTEND  (:8080)                      │
│                                                                     │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐   │
│  │   game.js    │   │   style.css  │   │     index.html       │   │
│  │              │   │              │   │                      │   │
│  │ • Poll API   │   │ • Dark arena │   │ • 4 aspiration targets│   │
│  │   100ms      │   │ • Card glow  │   │ • Webcam preview     │   │
│  │ • Arrow anim │   │ • Arrow fly  │   │ • Gesture guide      │   │
│  │ • Modal show │   │ • Modal      │   │ • Lock indicator     │   │
│  │ • Lock check │   │ • Lock badge │   │ • Dhanush overlay    │   │
│  └──────────────┘   └──────────────┘   └──────────────────────┘   │
└──────────────────────────────┬──────────────────────────────────────┘
                               │  renders in browser
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        DISPLAY LAYER                                │
│                                                                     │
│   ┌──────────┐  ┌──────────┐  ┌──────────────┐  ┌─────────────┐  │
│   │  🏠      │  │  🛡️      │  │  💼          │  │  🏦         │  │
│   │Dream Home│  │Secure Fut│  │Business Grow │  │Premium Bank │  │
│   │ Target 1 │  │ Target 2 │  │  Target 3    │  │  Target 4  │  │
│   │ Card [0] │  │ Card [1] │  │  Card [2]    │  │  Card [3]  │  │
│   └──────────┘  └──────────┘  └──────────────┘  └─────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Data Flow

```
Camera Frame
    │
    ▼
[YOLOv8n — bow_detector.py]
    │
    ├── Detect all persons  ──────────────────────────────────────┐
    ├── Detect bow proxy                                          │
    │   (stick-like proxy: COCO class 39, fallback class 34)     │
    └── Compute IoU(person_box, bow_box)                         │
              │                                                   │
              ▼                                                   │
        player_locked?                                            │
         YES │        NO                                          │
             │         └──▶ stage = 'waiting'                    │
             │               show Dhanush overlay                 │
             ▼                                                    │
    Crop frame to player_box (+ 30px padding)                    │
             │                                                    │
             ▼                                                    │
    [MediaPipe Pose — on crop only]                              │
             │                                                    │
             ├── Left wrist  (x, y, visibility)                  │
             ├── Right wrist (x, y, visibility)                  │
             ├── Left shoulder                                    │
             └── Right shoulder                                   │
                      │                                           │
                      ▼                                           │
             Wrist spread distance                                │
             Wrist height check                                   │
                      │                                           │
                      ▼                                           │
             Gesture Classifier                                   │
             ┌────────────────────────────────┐                  │
             │ dist >= 0.22 AND wrists raised │                  │
             │   delta increasing → DRAW      │                  │
             │   delta drops sharply → RELEASE│                  │
             │   else → AIM                   │                  │
             │ else → IDLE                    │                  │
             └────────────────────────────────┘                  │
                      │                                           │
                      ▼                                           │
             Card Targeting                                       │
             (left wrist x mapped to full frame)                  │
             ┌────────────────────────────────┐                  │
             │  x < 0.25  →  Card 0 (Dream Home)      │         │
             │  x < 0.50  →  Card 1 (Secure Future)   │         │
             │  x < 0.75  →  Card 2 (Business Growth) │         │
             │  x >= 0.75 →  Card 3 (Premium Banking) │         │
             └────────────────────────────────┘                  │
                      │                                           │
                      ▼                                           │
             State Dict ◀────────────────────────────────────────┘
    {
      stage, card_index, confidence,
      wrist_dist, player_locked,
      bow_detected, bow_confidence,
      player_count
    }
             │
             ▼
    Flask API → JSON → game.js polls every 100ms
             │
             ├── player_locked = false → show overlay, block firing
             ├── stage = aim/draw     → highlight target card
             └── stage = release      → fireArrow(card_index)
                                             │
                                             ▼
                                     CSS arrow animation
                                             │
                                             ▼
                                     Aspiration modal popup
```

---

## Repository Structure

```
RAMJI/
├── Backend/
│   ├── app.py
│   ├── bow_detector.py
│   ├── gesture_detector.py
│   ├── pose_landmarker_lite.task
│   ├── yolov8n.pt
│   └── requirements.txt
├── Frontend/
│   ├── index.html
│   ├── style.css
│   └── game.js
└── readme.md
```

## Backend Pipeline

1. YOLOv8 (`bow_detector.py`) detects:
   - `person` (COCO class `0`)
   - Bow proxy classes: bottle (`39`), bat (`34`), frisbee (`29`)
2. Player lock is selected by max IoU overlap with bow proxy.
3. `gesture_detector.py` crops to locked player and runs MediaPipe Pose Landmarker (Tasks API).
4. Gesture stage is derived from wrist spread + movement delta.
5. Frontend polls backend every `100ms`.

## API Endpoints

- `GET /health` -> service status
- `GET /gesture-status` -> gesture + lock state JSON
- `GET /video-feed` -> MJPEG annotated stream

Example `/gesture-status` response:

```json
{
  "stage": "draw",
  "card_index": 2,
  "confidence": 0.91,
  "wrist_dist": 0.312,
  "player_locked": true,
  "bow_detected": true,
  "bow_confidence": 0.74,
  "player_count": 3
}
```

## Local Setup


### 2) Install backend dependencies

```bash
cd Backend
pip install -r requirements.txt
```

### 3) Run backend

# or run directly inside Backend/
cd Backend
python app.py
```

Backend runs at `http://localhost:5000`.

### 4) Run frontend (new terminal)

```bash
cd Frontend
python -m http.server 8080
```

Open: `http://localhost:8080/index.html`

## Frontend Notes

- `Frontend/game.js` defaults API base to `http://localhost:5000`.
- API can be overridden with query parameter:
  - `http://localhost:8080/index.html?api=http://localhost:5000`
- Keyboard demo mode:
  - Keys `1-4`: simulate card hits
  - `Esc`: close modal

## Deployment Reality (Webcam)

Current architecture reads webcam in Python/OpenCV on the backend machine.

- If backend is hosted in cloud, it will not access end-user webcam.
- For this version, run backend locally on user machine.
- You may host only frontend separately and point it to a local/tunneled backend.

## Troubleshooting

- Camera feed offline:
  - Verify backend is running on port `5000`.
  - Check camera availability and close other camera apps.
  - In `Backend/app.py`, change `GestureDetector(camera_index=0)` to `1` or `2` if needed.
- Player lock unstable:
  - Use high-contrast, stick-like bow prop.
  - Improve lighting and maintain distance around 1.5 to 2 meters.
- First launch is slow:
  - YOLO and model initialization can take a few seconds.