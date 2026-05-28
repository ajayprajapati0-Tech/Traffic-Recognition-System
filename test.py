import cv2
import numpy as np
from tensorflow.keras.models import load_model

# 🧠 Load model
model = load_model("traffic_model.h5")

# 📷 Image load karo (test image)
img_path = "test.png"   # <-- yaha apni image ka naam rakho

img = cv2.imread(img_path)

if img is None:
    print("❌ Image nahi mili. Path check karo:", img_path)
    exit()

# preprocessing
img_resized = cv2.resize(img, (32, 32))
img_normalized = img_resized / 255.0
img_input = np.reshape(img_normalized, (1, 32, 32, 3))

# prediction
prediction = model.predict(img_input, verbose=0)
classIndex = np.argmax(prediction)
confidence = np.max(prediction)

# labels
labels = ["STOP", "SPEED LIMIT", "NO PARKING"]

print("Predicted Class Index:", classIndex)
print("Prediction Label:", labels[classIndex])
print("Confidence:", confidence)

# show image
cv2.putText(img, labels[classIndex], (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

cv2.imshow("Test Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()