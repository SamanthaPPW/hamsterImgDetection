import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

base = cv2.imread('normal.jpg')
peace_img = cv2.imread('peace.jpg')
thumbs_up = cv2.imread('thumb.jpg')
hi_img = cv2.imread('Hi.jpg')

if any(img is None for img in [base, peace_img, thumbs_up, hi_img]):
    print("Error: One or more image files could not be loaded.")
    exit()

cap = cv2.VideoCapture(0)

def count_fingers(hand_landmarks):
    tips_ids = [4, 8, 12, 16, 20] 
    fingers_up = 0
    for i, tip in enumerate(tips_ids):
        if i == 0: 
            if hand_landmarks.landmark[tip].x > hand_landmarks.landmark[tip - 1].x:
                fingers_up += 1
            if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
                fingers_up += 1
    return fingers_up

current_image = base.copy()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame from camera.")
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        fingers_up = count_fingers(hand_landmarks)

        if fingers_up == 2:
            current_image = peace_img.copy()
        elif fingers_up == 4:
            current_image = hi_img.copy()
        elif fingers_up == 1:
            current_image = thumbs_up.copy()
        elif fingers_up == 0:
            current_image = base.copy()

        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow('Webcam', frame)
    cv2.imshow('Image Detector', current_image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
