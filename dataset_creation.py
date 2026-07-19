import cv2
import mediapipe as mp
import csv
import os

# ============================================================
# 1. Setup MediaPipe hand detection
# ============================================================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ============================================================
# 2. Config — change GESTURE_NAME each time you record a new gesture
# ============================================================
GESTURE_NAME = "rest"   # <-- first gesture. Next time: "hi_five", then "neutral", etc.
CSV_FILE = "gesture_data.csv"

# ============================================================
# 3. Create the CSV with headers if it doesn't exist yet
#    Columns: position, x0, y0, z0, x1, y1, z1, ... x20, y20, z20
# ============================================================
if not os.path.exists(CSV_FILE):
    header = ["position"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
    with open(CSV_FILE, mode="w", newline="") as f:
        csv.writer(f).writerow(header)

# ============================================================
# 4. Open the webcam
# ============================================================
cap = cv2.VideoCapture(0)
samples_saved = 0

print(f"Recording gesture: {GESTURE_NAME}")
print("Hold the gesture, move your hand slightly, press 's' to save a sample.")
print("Press 'q' to quit when you have enough samples (aim for 50-100).")

# ============================================================
# 5. Main loop — runs continuously, reading one frame at a time
# ============================================================
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)  # mirror view, feels more natural
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe needs RGB, OpenCV gives BGR

    # Ask MediaPipe to detect the hand and its landmarks in this frame
    results = hands.process(rgb_frame)

    hand_landmarks = None
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # On-screen info
    cv2.putText(frame, f"Gesture: {GESTURE_NAME} | Saved: {samples_saved}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, "Press 's' to save, 'q' to quit", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    # ------------------------------------------------------
    # 6. When 's' is pressed AND a hand is currently detected:
    #    flatten the 21 landmarks into one row and save it
    # ------------------------------------------------------
    if key == ord('s') and hand_landmarks is not None:
        row = [GESTURE_NAME]
        for lm in hand_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z])

        with open(CSV_FILE, mode="a", newline="") as f:
            csv.writer(f).writerow(row)

        samples_saved += 1
        print(f"Saved sample #{samples_saved}")

    if key == ord('q'):
        break

# ============================================================
# 7. Cleanup
# ============================================================
cap.release()
cv2.destroyAllWindows()
print(f"Done. Total samples saved this session: {samples_saved}")