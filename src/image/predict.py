import joblib
from .feature_extraction import extract_features

model = joblib.load("D:/ML2_project/parkinsons_detection/models/image_model.pkl")
scaler = joblib.load("D:/ML2_project/parkinsons_detection/models/image_scaler.pkl")

def predict_image(image_path):
    features = extract_features(image_path)
    
    features = scaler.transform([features])  # normalize
    
    prediction = model.predict(features)
    
    return 1 if prediction[0] == 1 else 0

# Example
# print(predict_image("../../data/image/test2.png"))
# print(predict_image("../../data/image/test3.png"))
# print(predict_image("../../data/image/test1.png"))
# print(predict_image("../../data/image/test4.png"))
# print(predict_image("../../data/image/test5.png"))
# print(predict_image("../../data/image/test6.png"))
# print(predict_image("../../data/image/test7.png"))
