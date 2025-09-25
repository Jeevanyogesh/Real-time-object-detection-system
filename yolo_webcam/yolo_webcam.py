# yolo_webcam.py
from ultralytics import YOLO
import cv2
import time

# Load a small pretrained YOLOv8 model (auto-downloads on first run)
model = YOLO('yolov8n.pt')   # 'n' = nano (fast on CPU)

cap = cv2.VideoCapture(0)  # 0 = default webcam (change to 1,2 if needed)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

prev_time = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't read from camera. Exiting.")
        break

    results = model(frame)[0]  # run inference
    boxes = results.boxes.xyxy.cpu().numpy() if len(results.boxes) else []
    classes = results.boxes.cls.cpu().numpy().astype(int) if len(results.boxes) else []
    confidences = results.boxes.conf.cpu().numpy() if len(results.boxes) else []

    for box, cls, conf in zip(boxes, classes, confidences):
        x1, y1, x2, y2 = map(int, box)
        label = f"{model.names[int(cls)]} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, max(20, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cur_time = time.time()
    fps = 1.0 / (cur_time - prev_time) if cur_time != prev_time else 0.0
    prev_time = cur_time
    cv2.putText(frame, f"FPS: {fps:.1f}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("YOLOv8 Webcam (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
