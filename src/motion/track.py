def get_motion_score():
    import cv2
    import mediapipe as mp
    import numpy as np
    import time

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    cap = cv2.VideoCapture(0)

    prev_x, prev_y = None, None
    movement_list = []
    time_stamps = []

    print("Tracking for 10 seconds...")

    start_time = time.time()
    duration = 10

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = time.time()

        if current_time - start_time > duration:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:

                lm = hand_landmarks.landmark[8]  # index finger tip
                h, w, _ = frame.shape
                x, y = int(lm.x * w), int(lm.y * h)

                cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)

                if prev_x is not None:
                    dist = np.sqrt((x - prev_x)**2 + (y - prev_y)**2)

                    # Ignore large intentional movement
                    if 2 < dist < 50:
                        movement_list.append(dist)
                        time_stamps.append(current_time)

                prev_x, prev_y = x, y

                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

        remaining = int(duration - (current_time - start_time))
        cv2.putText(frame, f"Time Left: {remaining}s", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Motion Tracking", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    # ------------------------------
    # 🔥 FEATURE CALCULATION
    # ------------------------------
    if len(movement_list) > 5:

        movement_array = np.array(movement_list)

        # Smooth signal
        smooth = np.convolve(movement_array, np.ones(5)/5, mode='valid')

        variance = np.var(smooth)

        # 🔥 Normalize score (0–1)
        motion_score = min(1.0, variance / 50)

        # ------------------------------
        # 🔥 TREMOR FREQUENCY (KEY FEATURE)
        # ------------------------------
        time_diffs = np.diff(time_stamps)
        if len(time_diffs) > 0:
            avg_time = np.mean(time_diffs)
            tremor_freq = 1 / avg_time   # Hz
        else:
            tremor_freq = 0

        # ------------------------------
        # 🧠 RULE-BASED DETECTION
        # ------------------------------
        motion_pred = 0  # default healthy

# 🔴 1. NO MOVEMENT CHECK (VERY IMPORTANT)
        if np.mean(movement_array) < 2:
            print("🟢 No significant movement (Stable Hand)")
            motion_pred = 0

        else:
    # 🔴 2. REAL TREMOR CHECK (frequency + amplitude)
            if tremor_freq > 5 and variance > 15:
                motion_pred = 1   # strong tremor
            elif tremor_freq > 3 and variance > 10:
                motion_pred = 1   # moderate tremor
            else:
                motion_pred = 0   # normal

        # ------------------------------
        # 📊 DEBUG OUTPUT
        # ------------------------------
        print("\n📊 Motion Analysis:")
        print("Variance:", variance)
        print("Tremor Frequency (Hz):", tremor_freq)
        print("Motion Score:", motion_score)

        if motion_pred == 1:
            print("⚠️ Parkinson's Detected (Motion)")
        else:
            print("✅ Normal Motion")

        # ------------------------------
        # ✅ RETURN FOR FINAL MODEL
        # ------------------------------
        return motion_score, motion_pred, tremor_freq

    else:
        print("No movement detected")
        return 0.0, 0, 0.0

if __name__ == "__main__":
    result = get_motion_score()
    print(result)