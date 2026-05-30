import pandas as pd
import random

data = []

for _ in range(200):   # generate 200 samples

    voice = random.choice([0, 1])
    image = random.choice([0, 1])
    mri = random.choice([0, 1])
    body = random.choice([0, 1])
    motion = random.randint(10, 100)

    # Smart labeling logic (acts like "doctor knowledge")
    score = 0

    if mri == 1:
        score += 2
    if voice == 1:
        score += 2
    if image == 1:
        score += 1
    if motion > 50:
        score += 1
    if body == 1:
        score += 1

    label = 1 if score >= 4 else 0

    data.append([voice, image, motion, mri, body, label])

df = pd.DataFrame(data, columns=[
    "voice", "image", "motion", "mri", "body", "label"
])

df.to_csv("final_dataset.csv", index=False)

print("✅ Dataset generated: final_dataset.csv")