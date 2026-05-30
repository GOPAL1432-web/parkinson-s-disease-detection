from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import pandas as pd
import joblib
import os

# ------------------------------
# LOAD CSV DATASET
# ------------------------------
DATA_PATH = "D:/ML2_project/parkinsons_detection/data/voice/voice_dataset.csv"

print("🚀 Loading CSV dataset...")

df = pd.read_csv(DATA_PATH)

# ------------------------------
# FEATURES & LABEL
# ------------------------------
X = df.drop("label", axis=1)
y = df["label"]

print("✅ Dataset shape:", X.shape)

# ------------------------------
# TRAIN TEST SPLIT
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# SCALING
# ------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------------------
# GRID SEARCH (SVM)
# ------------------------------
param_grid = {
    'C': [1, 10, 100],
    'gamma': ['scale', 0.1, 0.01],
    'kernel': ['rbf']
}

print("🔍 Training model with GridSearch...")

grid = GridSearchCV(SVC(probability=True), param_grid, cv=5, verbose=1)
grid.fit(X_train, y_train)

model = grid.best_estimator_

# ------------------------------
# EVALUATION
# ------------------------------
y_pred = model.predict(X_test)

print("\n🎯 Best Parameters:", grid.best_params_)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

# ------------------------------
# SAVE MODEL
# ------------------------------
MODEL_PATH = "D:/ML2_project/parkinsons_detection/models"
os.makedirs(MODEL_PATH, exist_ok=True)

joblib.dump(model, MODEL_PATH + "/voice_model.pkl")
joblib.dump(scaler, MODEL_PATH + "/voice_scaler.pkl")

print("\n💾 Model saved successfully!")