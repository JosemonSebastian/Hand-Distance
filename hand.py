import cv2
import mediapipe as mp
import numpy as np
import winsound  # For sound alert

# -----------------------------
# Mediapipe Setup
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# -----------------------------
# Distance Constants
# -----------------------------
KNOWN_WIDTH = 8.0     # cm (average adult palm width)
FOCAL_LENGTH = 500     # Adjust experimentally


def calculate_distance(perceived_width):
    """Calculate the distance from the hand to the camera."""
    if perceived_width == 0:
        return 0
    return (KNOWN_WIDTH * FOCAL_LENGTH) / perceived_width


# -----------------------------
# Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            # Get bounding box of the hand
            x_min, y_min = float('inf'), float('inf')
            x_max, y_max = 0, 0

            for lm in hand_landmarks.landmark:
                x = int(lm.x * frame.shape[1])
                y = int(lm.y * frame.shape[0])
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x)
                y_max = max(y_max, y)

            perceived_width = x_max - x_min
            distance = calculate_distance(perceived_width)

            # Play sound when distance < 20 cm
            if distance < 20:
                winsound.Beep(1000, 200)  # short beep

            # Draw bounding box + text
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            cv2.putText(frame, f'Distance: {distance:.2f} cm', 
                        (x_min, y_min - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                        (0, 255, 0), 2)

    cv2.imshow('Hand Distance Measurement', frame)

   
    if cv2.getWindowProperty('Hand Distance Measurement', cv2.WND_PROP_VISIBLE) < 1:
        break

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()