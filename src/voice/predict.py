import sys
import os
import pandas as pd
import joblib

sys.path.append(os.path.dirname(__file__))

from record import record_audio
from feature_extraction import extract_voice_features


def predict_voice(file_path=None):

    # 🎤 If no file → record audio
    if file_path is None:
        file_path = record_audio()

    # 🔹 Load model & scaler
    model = joblib.load("D:/ML2_project/parkinsons_detection/models/voice_model.pkl")
    scaler = joblib.load("D:/ML2_project/parkinsons_detection/models/voice_scaler.pkl")

    # 🔹 Extract features
    features = extract_voice_features(file_path)

    # 🔹 Convert to DataFrame (fix warning)
    try:
        features_df = pd.DataFrame([features], columns=scaler.feature_names_in_)
    except:
        features_df = pd.DataFrame([features])

    # 🔹 Scale
    features_scaled = scaler.transform(features_df)

    # 🔹 Predict
    prediction = model.predict(features_scaled)[0]

    # 🔹 Confidence
    try:
        confidence = model.predict_proba(features_scaled)[0][prediction] * 100
    except:
        confidence = None

    # 🔹 Final Output
    if prediction == 1:
        result = 1
    else:
        result = 0

    # 🔹 Return result + confidence
    if confidence is not None:
        return f"{result} | Confidence: {confidence:.2f}%"
    else:
        return result


# ------------------------------
# TEST RUN
# ------------------------------
if __name__ == "__main__":
    result = predict_voice()
    print(result)