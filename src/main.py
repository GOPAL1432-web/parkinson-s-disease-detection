import numpy as np
import joblib

# Import modules
from voice.predict import predict_voice
from image.predict import predict_image
from motion.track import get_motion_score
from motion.body_movement import body_move
from mri.predict import predict_mri


# ------------------------------
# LOAD FINAL META MODEL
# ------------------------------
model = joblib.load("D:\ML2_project/parkinsons_detection/models/final_model.pkl")


# ------------------------------
# FINAL PREDICTION USING ML MODEL
# ------------------------------
def final_prediction(voice_result, image_result, motion_score, mri_pred, body_score):

    print("\n--- Individual Results ---")
    print("Voice:", voice_result)
    print("Image:", image_result)
    print("Hand Motion Score:", motion_score)
    print("MRI:", mri_pred)
    print("Body Motion Score:", body_score)

    # Convert inputs
    v = 1 if voice_result == 1 else 0
    i = 1 if image_result == 1 else 0
    m = motion_score
    mr = 1 if mri_pred == 1 else 0
    b = 1 if body_score == 1 else 0

    # Prepare input for model
    X = np.array([[v, i, m, mr, b]])

    # Prediction
    prediction = model.predict(X)[0]

    # Confidence score
    confidence = model.predict_proba(X)[0][prediction] * 100

    if prediction == 1:
        result = "⚠️ Parkinson's Detected"
    else:
        result = "✅ Healthy"

    return result, confidence


# ------------------------------
# RUN SYSTEM
# ------------------------------
if __name__ == "__main__":

    print("🚀 Starting Parkinson's Detection System...\n")

    # 🔹 Voice Input
    voice_result = predict_voice("D:/ML2_project/parkinsons_detection/data/voice/normal/ID03_hc_0_0_2.wav")

    # 🔹 Image Input
    image_result = predict_image(
        "D:/ML2_project/parkinsons_detection/data/image/test2.png"
    )

    # 🔹 MRI Input
    mri_pred = predict_mri(
        "D:/ML2_project/parkinsons_detection/src/mri/test2.png"
    )

    # 🔹 Hand Motion Tracking
    print("\n👉 Starting Hand Motion Tracking...")
    motion_score = get_motion_score()

    # 🔹 Body Movement Tracking
    print("\n👉 Starting Body Movement Tracking...")
    body_score = body_move()

    # 🔹 Final Prediction
    result, confidence = final_prediction(
        voice_result,
        image_result,
        motion_score,
        mri_pred,
        body_score
    )

    print("\n==============================")
    print("FINAL RESULT:", result)
    print(f"Confidence: {confidence:.2f}%")
    print("==============================")