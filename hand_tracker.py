import cv2
import mediapipe as mp
import numpy as np
import os
from collections import deque
import mediapipe.tasks as _mp_tasks
mp_vision = _mp_tasks.vision
BaseOptions = _mp_tasks.BaseOptions

# Landmark indices
WRIST = 0
THUMB_TIP = 4;  THUMB_MCP = 2
INDEX_TIP = 8;  INDEX_PIP = 6;  INDEX_MCP = 5
MIDDLE_TIP = 12; MIDDLE_PIP = 10; MIDDLE_MCP = 9
RING_TIP = 16;  RING_PIP = 14;  RING_MCP = 13
PINKY_TIP = 20; PINKY_PIP = 18; PINKY_MCP = 17
FINGERTIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

# Hand connections for drawing (subset of standard connections)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


class HandTracker:
    def __init__(self, max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.6):
        options = mp_vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._wrist_history = {0: deque(maxlen=5), 1: deque(maxlen=5)}
        self.hand_data = []
        self._frame_ts = 0

    def process(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._frame_ts += 33  # simulate 30 fps timestamps in ms
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts)

        self.hand_data = []

        if not result.hand_landmarks:
            return self.hand_data

        for i, (hand_lms, hand_world_lms, handedness) in enumerate(
            zip(result.hand_landmarks, result.hand_world_landmarks, result.handedness)
        ):
            lm_norm = [(lm.x, lm.y, lm.z) for lm in hand_lms]
            lm_px = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
            # MediaPipe Tasks returns handedness from the model's perspective
            # "Left" in model space = right hand when mirrored (selfie view)
            label = handedness[0].category_name  # "Left" or "Right"

            wrist_px = lm_px[WRIST]
            self._wrist_history[i].append(wrist_px)

            self.hand_data.append({
                "id": i,
                "label": label,
                "lm_norm": lm_norm,
                "lm_px": lm_px,
            })

        return self.hand_data

    def get_finger_states(self, hand):
        lm = hand["lm_norm"]
        return {
            "thumb":  lm[THUMB_TIP][1]  < lm[THUMB_MCP][1],
            "index":  lm[INDEX_TIP][1]  < lm[INDEX_PIP][1],
            "middle": lm[MIDDLE_TIP][1] < lm[MIDDLE_PIP][1],
            "ring":   lm[RING_TIP][1]   < lm[RING_PIP][1],
            "pinky":  lm[PINKY_TIP][1]  < lm[PINKY_PIP][1],
        }

    def get_wrist_velocity(self, hand_id):
        hist = self._wrist_history.get(hand_id, deque())
        if len(hist) < 2:
            return (0.0, 0.0)
        dx = hist[-1][0] - hist[-2][0]
        dy = hist[-1][1] - hist[-2][1]
        return (float(dx), float(dy))

    def get_hand_spread(self, hand):
        tips = [hand["lm_px"][t] for t in FINGERTIPS]
        dists = []
        for i in range(len(tips)):
            for j in range(i + 1, len(tips)):
                dists.append(np.hypot(tips[i][0] - tips[j][0], tips[i][1] - tips[j][1]))
        return float(np.mean(dists)) if dists else 0.0

    def get_palm_normal(self, hand):
        lm = hand["lm_norm"]
        return lm[WRIST][2] > lm[MIDDLE_MCP][2]

    def get_pinch_distance(self, hand):
        lm = hand["lm_px"]
        return float(np.hypot(lm[THUMB_TIP][0] - lm[INDEX_TIP][0],
                               lm[THUMB_TIP][1] - lm[INDEX_TIP][1]))

    def get_hand_center(self, hand):
        lm = hand["lm_px"]
        return (int(np.mean([p[0] for p in lm])),
                int(np.mean([p[1] for p in lm])))

    def draw_landmarks(self, frame, hand):
        for px, py in hand["lm_px"]:
            cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, hand["lm_px"][a], hand["lm_px"][b],
                     (180, 180, 180), 1, lineType=cv2.LINE_AA)

    def close(self):
        self._landmarker.close()
