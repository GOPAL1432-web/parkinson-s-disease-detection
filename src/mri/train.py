import os
import numpy as np
import cv2

from sklearn.model_selection import train_test_split

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D
)

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =====================================================
# SETTINGS
# =====================================================

DATASET_PATH = "D:/ML2_project/parkinsons_detection/data/mri"

IMG_SIZE = 224

BATCH_SIZE = 16

EPOCHS = 30

# =====================================================
# LOAD DATASET
# =====================================================

X = []
y = []

labels = {
    "normal": 0,
    "parkinson": 1
}

print("🚀 Loading MRI dataset...")

for label in labels:

    folder = os.path.join(DATASET_PATH, label)

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        try:
            # -----------------------------------------
            # READ IMAGE
            # -----------------------------------------
            img = cv2.imread(path)

            # Convert BGR → RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Resize
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # Normalize
            img = img / 255.0

            X.append(img)

            y.append(labels[label])

        except:
            continue

# =====================================================
# NUMPY ARRAYS
# =====================================================

X = np.array(X, dtype=np.float32)

y = to_categorical(y)

print("✅ Dataset Shape:", X.shape)

# =====================================================
# SPLIT DATA
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# DATA AUGMENTATION
# =====================================================

train_datagen = ImageDataGenerator(
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

train_datagen.fit(X_train)

# =====================================================
# TRANSFER LEARNING MODEL
# =====================================================

base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# =====================================================
# FINAL MODEL
# =====================================================

model = Sequential([

    base_model,

    GlobalAveragePooling2D(),

    Dropout(0.4),

    Dense(128, activation='relu'),

    Dropout(0.3),

    Dense(2, activation='softmax')
])

# =====================================================
# COMPILE
# =====================================================

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =====================================================
# CALLBACKS
# =====================================================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=2
)

# =====================================================
# TRAIN MODEL
# =====================================================

print("🚀 Training EfficientNet Model...")

history = model.fit(
    train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),

    validation_data=(X_test, y_test),

    epochs=EPOCHS,

    callbacks=[early_stop, reduce_lr]
)

# =====================================================
# SAVE MODEL
# =====================================================

model.save(
    "D:/ML2_project/parkinsons_detection/models/mri_model.keras"
)

print("✅ High Accuracy MRI Model Saved!")