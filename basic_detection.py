import cv2

from ultralytics import YOLO

print("Loading YOLO model... (first time may take a moment)")
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

print("Camera started. Press 'q' to quit.")

while True:
    # Read one frame from the camera
    ret, frame = cap.read()
    
    if not ret:
        print("Failed to grab frame")
        break
    
    # Run YOLO detection on the frame
    results = model(frame, verbose=False)[0]
    
    annotated_frame = results.plot()
    
    cv2.imshow("YOLO Real-Time Detection", annotated_frame)
    
    # Check if user pressed 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Program finished.")
