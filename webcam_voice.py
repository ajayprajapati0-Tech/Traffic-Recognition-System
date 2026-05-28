import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pyttsx3
import time

# 🔊 voice
engine = pyttsx3.init()
engine.setProperty('rate', 150)

def speak(text):
    engine.stop()
    engine.say(text)
    engine.runAndWait()

# 🧠 model
model = load_model("traffic_model.h5")

cap = cv2.VideoCapture(0)

labels = ["STOP", "SPEED LIMIT", "NO ENTRY"]

last_class = -1
last_time = 0
cooldown = 2

# 🔥 stability
stable_count = 0
prev_class = -1

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔥 center crop only (background ignore)
    h, w, _ = frame.shape
    crop = frame[int(h*0.2):int(h*0.8), int(w*0.2):int(w*0.8)]

    img = cv2.resize(crop, (32, 32))
    img = img / 255.0
    img = np.reshape(img, (1, 32, 32, 3))

    prediction = model.predict(img, verbose=0)
    classIndex = np.argmax(prediction)  
    confidence = np.max(prediction)

    # 🔥 stability check
    if classIndex == prev_class:
        stable_count += 1
    else:
        stable_count = 0
    prev_class = classIndex

    current_time = time.time()

    # 🔥 VERY STRONG CONDITION
    if confidence > 0.90 and stable_count > 5:

        label = labels[classIndex]

        cv2.putText(frame, label, (50, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.putText(frame, f"{confidence:.2f}", (50, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # 🔊 voice
        if classIndex != last_class and (current_time - last_time) > cooldown:
            speak(label)
            last_class = classIndex
            last_time = current_time

    else:
        # 🔴 scanning mode
        cv2.putText(frame, "Scanning...", (50, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    # 🔥 show crop box
    cv2.rectangle(frame,
                  (int(w*0.2), int(h*0.2)),
                  (int(w*0.8), int(h*0.8)),
                  (255,0,0), 2)

    cv2.imshow("Traffic AI FINAL FIXED", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()