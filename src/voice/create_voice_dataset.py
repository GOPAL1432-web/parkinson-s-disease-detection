import os
import pandas as pd
import sys
sys.path.append(r"D:/ML2_project/parkinsons_detection/src/voice")
from feature_extraction import extract_voice_features

# Folder where your audio files are stored
DATASET_PATH = "D:/ML2_project/parkinsons_detection/data/voice/normal"

data = []

# Loop through all files
for file in os.listdir(DATASET_PATH):

    if file.endswith(".wav"):
        file_path = os.path.join(DATASET_PATH, file)

        # Extract features
        features = extract_voice_features(file_path)

        # 🔹 Labeling logic
        # hc = healthy (0), pd = parkinson (1)
        if "hc" in file:
            label = 0
        elif "pd" in file:
            label = 1
        else:
            continue

        data.append(list(features) + [label])

# Create DataFrame
columns = [f"f{i}" for i in range(len(data[0]) - 1)] + ["label"]
df = pd.DataFrame(data, columns=columns)

# Save CSV
df.to_csv("voice_dataset.csv", index=False)

print("✅ voice_dataset.csv created successfully")