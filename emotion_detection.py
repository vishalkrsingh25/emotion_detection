import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
#step2
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default (1).xml")
MODEL_PATH = os.path.join(BASE_DIR, "emotion_model.hdf5")
# step3
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

if face_cascade.empty():
    raise FileNotFoundError(
        f"Could not load Haar cascade file:\n{CASCADE_PATH}"
    )
#step4
try:
    emotion_model = load_model(MODEL_PATH, compile=False)
except Exception as e:
    raise RuntimeError(
        f"Could not load emotion model file:\n{MODEL_PATH}\n\nError: {e}"
    )
#step5
emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]
#step6
cap = None
backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
backend_names = ["CAP_DSHOW", "CAP_MSMF", "CAP_ANY"]

for backend, backend_name in zip(backends, backend_names):
    for camera_index in [0, 1, 2]:
        print(f"Trying camera {camera_index} with {backend_name}...")
        try:
            cap = cv2.VideoCapture(camera_index, backend)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    print(f"SUCCESS: Camera {camera_index} with {backend_name}!")
                    break
                else:
                    print(f"Camera {camera_index} opened but couldn't read frame, trying next...")
                    cap.release()
                    cap = None
        except Exception as e:
            print(f"Error with camera {camera_index}: {e}")
            if cap:
                cap.release()
                cap = None
    
    if cap and cap.isOpened():
        break

if not cap or not cap.isOpened():
    raise RuntimeError("Could not open webcam. Please check camera permissions and try again.")

print("Emotion Detection System started.")
print("Press 'q' to quit.")

# Configure window
cv2.namedWindow("Emotion Detection System", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Emotion Detection System", 800, 600)

#step7
while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame from webcam.")
        break

    # Optional mirror view for students
    frame = cv2.flip(frame, 1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]

        try:
            roi_gray = cv2.resize(roi_gray, (64, 64))
        except Exception:
            continue

        roi_gray = roi_gray.astype("float32") / 255.0
        roi_gray = np.expand_dims(roi_gray, axis=-1)  # (64, 64, 1)
        roi_gray = np.expand_dims(roi_gray, axis=0)    # (1, 64, 64, 1)

        prediction = emotion_model.predict(roi_gray, verbose=0)
        max_index = int(np.argmax(prediction))
        emotion = emotion_labels[max_index]
        #step8
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            emotion,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Detection System", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        print("Quit requested. Closing...")
        break

cap.release()
cv2.destroyAllWindows()