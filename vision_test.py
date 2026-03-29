import cv2
from ultralytics import YOLO
import os

# 1. Load the AI
model = YOLO('yolov8n.pt')

# 2. Set the image path
image_path = "my_test.jpg"

if os.path.exists(image_path):
    # 3. Run the AI (it will process the WHOLE image regardless of zoom)
    results = model.predict(source=image_path, save=False, conf=0.25)
    
    # 4. Create the final image with boxes
    annotated_frame = results[0].plot()

    # 5. SAVE THE RESULT TO A FILE
    # This creates 'internship_result.jpg' in your folder
    cv2.imwrite("internship_result.jpg", annotated_frame)
    
    print("\n--- PROCESS COMPLETE ---")
    print(f"✅ AI detected {len(results[0].boxes)} objects.")
    print("📂 LOOK AT YOUR FILE SIDEBAR: Click 'internship_result.jpg' to see it.")
else:
    print(f"❌ Error: {image_path} not found. Ensure your street photo is named exactly 'my_test.jpg'.")