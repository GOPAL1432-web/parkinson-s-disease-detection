import cv2
import mediapipe as mp
import numpy as np
import time


def body_move():

    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils

    pose = mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0)

    prev_time = None
    prev_hip = None
    speed_list = []
    step_list = []
    stability_list = []

    print("🚶 Body Movement Analysis Started (10 seconds)...")

    start_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = pose.process(rgb)

        if result.pose_landmarks:
            h, w, _ = frame.shape
            landmarks = result.pose_landmarks.landmark

            left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE]
            right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE]
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]

            lx, ly = int(left_ankle.x * w), int(left_ankle.y * h)
            rx, ry = int(right_ankle.x * w), int(right_ankle.y * h)

            hx = int((left_hip.x + right_hip.x) / 2 * w)
            hy = int((left_hip.y + right_hip.y) / 2 * h)

            # Step length
            step_length = np.sqrt((lx - rx) ** 2 + (ly - ry) ** 2)
            step_list.append(step_length)

            # Speed
            current_time = time.time()
            if prev_hip is not None and prev_time is not None:
                dist = np.sqrt((hx - prev_hip[0]) ** 2 + (hy - prev_hip[1]) ** 2)
                time_diff = current_time - prev_time

                if time_diff > 0:
                    speed = dist / time_diff
                    speed_list.append(speed)

            prev_hip = (hx, hy)
            prev_time = current_time

            # Stability (side sway)
            stability_list.append(hx)

            mp_drawing.draw_landmarks(
                frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS
            )

        cv2.imshow("Body Movement Tracking", frame)

        if time.time() - start_time > 10:
            break

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    # ------------------------------
    # 📊 FINAL ANALYSIS
    # ------------------------------
    if len(speed_list) > 0:

        avg_speed = np.mean(speed_list)
        avg_step = np.mean(step_list)
        stability_var = np.var(stability_list)

        print("\n📊 Final Results:")
        print("Average Speed:", avg_speed)
        print("Average Step Length:", avg_step)
        print("Stability Variance:", stability_var)

        # 🔥 Convert to ML Score (0 to 1)
        if avg_speed < 50 and avg_step < 40 and stability_var > 100:
             return 1
        else:
            return 0

    else:
        print("No movement detected")
        return 0.5   # neutral fallback
if __name__ == "__main__":
    pred= body_move()
    