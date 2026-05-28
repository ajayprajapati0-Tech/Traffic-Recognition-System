import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# 📁 dataset path
dataset_path = "dataset"
classes = ["0", "1", "2"]  # 0=STOP, 1=SPEED, 2=NO_ENTRY

data = []
labels = []

# load images
for class_id in classes:
    folder = os.path.join(dataset_path, class_id)

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (32, 32))
        data.append(img)
        labels.append(int(class_id))

data = np.array(data) / 255.0
labels = to_categorical(labels, 3)

# 🧠 model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(256, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.fit(data, labels, epochs=25, batch_size=16)

model.save("traffic_model.h5")

print("✅ FINAL MODEL SAVED")