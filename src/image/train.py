import os
import numpy as np
from feature_extraction import extract_features
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib

DATA_PATH = "../../data/image/"

X = []
y = []

# Load Parkinson images
for file in os.listdir(DATA_PATH + "parkinsons"):
    path = DATA_PATH + "parkinsons/" + file
    features = extract_features(path)
    X.append(features)
    y.append(1)

# Load Healthy images
for file in os.listdir(DATA_PATH + "healthy"):
    path = DATA_PATH + "healthy/" + file
    features = extract_features(path)
    X.append(features)
    y.append(0)

X = np.array(X)
y = np.array(y)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🔥 NORMALIZATION
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
# model = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
# model.fit(X_train, y_train)
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

param_grid = {
    'C': [1, 10, 100],
    'gamma': ['scale', 0.1, 0.01],
    'kernel': ['rbf']
}

grid = GridSearchCV(SVC(probability=True), param_grid, cv=5)
grid.fit(X_train, y_train)

model = grid.best_estimator_

print("Best Parameters:", grid.best_params_)
# Evaluate
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model + scaler
joblib.dump(model, "../../models/image_model.pkl")
joblib.dump(scaler, "../../models/image_scaler.pkl")

print("Model + scaler saved!")