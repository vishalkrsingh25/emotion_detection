import cv2
import sys

print("Testing camera access...", flush=True)

for camera_index in [0, 1, 2]:
    print(f"Trying camera index {camera_index}...", flush=True)
    cap = cv2.VideoCapture(camera_index)
    
    if cap.isOpened():
        print(f"Camera {camera_index} OPENED successfully!", flush=True)
        ret, frame = cap.read()
        if ret:
            print(f"Successfully read frame: {frame.shape}", flush=True)
            cv2.imwrite(f"test_frame_{camera_index}.jpg", frame)
            print(f"Saved test frame to test_frame_{camera_index}.jpg", flush=True)
        else:
            print(f"Failed to read frame from camera {camera_index}", flush=True)
        cap.release()
        print("SUCCESS! Camera is working.", flush=True)
        sys.exit(0)
    else:
        print(f"Camera {camera_index} failed to open", flush=True)
    
    cap.release()

print("ERROR: No camera available!", flush=True)
sys.exit(1)
