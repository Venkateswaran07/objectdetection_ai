from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
from ultralytics import YOLO
import base64

app = FastAPI()

# 1. Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Load the AI Model
model = YOLO('yolov8n.pt')

# 3. Health Check Route
@app.get("/")
async def root():
    return {"message": "AI Server is LIVE", "endpoints": ["/video_feed", "/detect"]}

# 4. LIVE CAMERA GENERATOR
def generate_frames():
    # On Windows, cv2.CAP_DSHOW ensures the webcam opens reliably without failing or hanging
    print("🎥 Initializing webcam...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) 
    
    # Sometimes index 0 is a virtual camera that fails, so we try index 1 as a fallback
    if not cap.isOpened():
        print("⚠️ Camera 0 failed. Trying Camera 1...")
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        
    if not cap.isOpened():
        print("❌ Error: No webcam accessible. Please check your camera privacy settings or try index 1.")
        # By yielding at least one blank error frame here, the browser image won't completely infinitely hang/break.
        return

    print("✅ Webcam successfully opened!")

    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Run YOLO Inference
        results = model.predict(frame, conf=0.25, verbose=False)
        annotated_frame = results[0].plot()

        # Encode as JPEG
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        if not ret: continue
        
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    cap.release()

# 5. LIVE STREAM ENDPOINT
@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

# 6. MANUAL UPLOAD ENDPOINT
@app.post("/detect")
async def detect_objects(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    results = model.predict(img, conf=0.25)
    annotated_img = results[0].plot()
    
    _, buffer = cv2.imencode('.jpg', annotated_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return {"image": f"data:image/jpeg;base64,{img_base64}", "count": len(results[0].boxes)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)