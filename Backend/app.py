"""
app.py  (v2 — YOLOv8 integrated)
────────────────────────────────────────────────
Flask REST API for Banking Focus Challenge.

Endpoints:
  GET /gesture-status  → Full state JSON
  GET /video-feed      → MJPEG annotated stream
  GET /health          → { status: "ok" }

Run:
  python app.py
"""

from flask import Flask, jsonify, Response
from flask_cors import CORS
from gesture_detector import GestureDetector
import time

app = Flask(__name__)
CORS(app)

# Start the full pipeline (YOLOv8 + MediaPipe)
detector = GestureDetector(camera_index=0)
detector.start()


@app.route('/gesture-status', methods=['GET'])
def gesture_status():
    """
    Returns full gesture + player lock state.

    Response:
    {
      "stage":          "waiting"|"idle"|"aim"|"draw"|"release",
      "card_index":     0-3 or -1,
      "confidence":     0.0-1.0,
      "wrist_dist":     float,
      "player_locked":  bool,
      "bow_detected":   bool,
      "bow_confidence": float,
      "player_count":   int
    }
    """
    state = detector.get_state()
    return jsonify({
        'stage':          state['stage'],
        'card_index':     state['card_index'],
        'confidence':     state['confidence'],
        'wrist_dist':     state['wrist_dist'],
        'player_locked':  state['player_locked'],
        'bow_detected':   state['bow_detected'],
        'bow_confidence': state['bow_confidence'],
        'player_count':   state['player_count']
    })


@app.route('/video-feed', methods=['GET'])
def video_feed():
    """MJPEG stream with YOLO + pose annotations."""
    def generate():
        while True:
            jpeg = detector.get_frame()
            if jpeg:
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n'
                    + jpeg +
                    b'\r\n'
                )
            time.sleep(0.033)

    return Response(
        generate(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'detector': 'running'})


if __name__ == '__main__':
    print("=" * 52)
    print("  🏹  Banking Focus Challenge  —  YOLOv8 + MediaPipe")
    print("  GET /gesture-status   → full state JSON")
    print("  GET /video-feed       → annotated MJPEG")
    print("=" * 52)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)