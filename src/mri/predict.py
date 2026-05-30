import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_SIZE = 224

def predict_mri(image_path):
    model = load_model("D:/ML2_project/parkinsons_detection/models/mri_model.keras")

    img = cv2.imread(image_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0

    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    pred = model.predict(img)
    result = np.argmax(pred)

    if result == 1:
        return 1
    else:
        return 0

# Test
# if __name__ == "__main__":
#     print(predict_mri("test2.png"))
#     print(predict_mri("test3.png"))