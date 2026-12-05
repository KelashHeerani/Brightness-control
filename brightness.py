import cv2
import mediapipe as mp
import numpy as np
import screen_brightness_control as sbc
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# Pycaw setup for volume control
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume_ctrl = cast(interface, POINTER(IAudioEndpointVolume))
vol_range = volume_ctrl.GetVolumeRange()
min_vol, max_vol = vol_range[0], vol_range[1]

# MediaPipe initialization
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.75)

# Open webcam
cap = cv2.VideoCapture(0)

def draw_feedback(img, x1, y1, x2, y2, color):
    cv2.circle(img, (x1, y1), 8, color, cv2.FILLED)
    cv2.circle(img, (x2, y2), 8, color, cv2.FILLED)
    cv2.line(img, (x1, y1), (x2, y2), color, 2)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.circle(img, (cx, cy), 6, (0, 255, 255), cv2.FILLED)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)  # Mirror image
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            label = results.multi_handedness[idx].classification[0].label  # 'Left' or 'Right'
            lm_list = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]

            # Thumb tip (4), Index tip (8)
            x1, y1 = lm_list[4]
            x2, y2 = lm_list[8]
            draw_feedback(img, x1, y1, x2, y2, (0, 255, 0))

            # Calculate pinch distance
            distance = np.hypot(x2 - x1, y2 - y1)

            if label == "Left":
                # Control Brightness
                brightness = int(np.interp(distance, [30, 150], [0, 100]))
                sbc.set_brightness(brightness)
                cv2.putText(img, f"Brightness: {brightness}%", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 255), 2)
            elif label == "Right":
                # Control Volume
                vol = np.interp(distance, [30, 150], [min_vol, max_vol])
                volume_ctrl.SetMasterVolumeLevel(vol, None)
                vol_percent = int(np.interp(distance, [30, 150], [0, 100]))
                cv2.putText(img, f"Volume: {vol_percent}%", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (255, 100, 255), 2)

            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Gesture Controller - Brightness (Left) | Volume (Right)", img)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
