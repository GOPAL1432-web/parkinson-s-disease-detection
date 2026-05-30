import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

# Preprocess function
def preprocess_image(image_path):
    img = cv2.imread(image_path)

    # Resize
    img = cv2.resize(img, (256, 256))

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    return blur


def extract_features(image_path):
    img = preprocess_image(image_path)

    # -------------------------
    # EDGE FEATURES
    # -------------------------
    edges = cv2.Canny(img, 50, 150)

    edge_density = np.sum(edges) / (256 * 256)
    edge_variance = np.var(edges)

    # -------------------------
    # CONTOUR FEATURES
    # -------------------------
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    num_contours = len(contours)

    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)

        # Circularity = 4π * Area / Perimeter²
        if perimeter != 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)
        else:
            circularity = 0

        # Bounding box ratio
        x, y, w, h = cv2.boundingRect(largest_contour)
        aspect_ratio = float(w) / h if h != 0 else 0

        # -------------------------
        # HU MOMENTS (7 features)
        # -------------------------
        moments = cv2.moments(largest_contour)
        hu_moments = cv2.HuMoments(moments).flatten()

        # Log transform (important for stability)
        hu_moments = [-np.sign(h) * np.log10(abs(h) + 1e-10) for h in hu_moments]

    else:
        area = perimeter = circularity = aspect_ratio = 0
        hu_moments = [0]*7

    # -------------------------
    # TEXTURE FEATURES (GLCM)
    # -------------------------
    glcm = graycomatrix(img, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)

    contrast = graycoprops(glcm, 'contrast')[0][0]
    energy = graycoprops(glcm, 'energy')[0][0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0][0]

    # -------------------------
    # FINAL FEATURE VECTOR
    # -------------------------
    features = [
        num_contours,
        area,
        perimeter,
        circularity,
        aspect_ratio,
        edge_density,
        edge_variance,
        contrast,
        energy,
        homogeneity
    ] + hu_moments   # total ≈ 17 features

    return features