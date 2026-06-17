import os
import cv2
import numpy as np
import base64
import torch
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

# Initialize FastAPI app
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Load face auth models
try:
    from facenet_pytorch import MTCNN, InceptionResnetV1
except ImportError:
    print("\n" + "="*50)
    print("CRITICAL: 'facenet-pytorch' is required for this face authorization application.")
    print("Please run this command in your terminal first:")
    print("    pip install facenet-pytorch")
    print("="*50 + "\n")
    raise

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Biometric system loaded. Device in use: {device}")

# MTCNN detects faces
mtcnn = MTCNN(keep_all=True, device=device)

# ResNet calculates 512-dimensional face embeddings
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

UPLOAD_DIR = "processed_videos"
if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

EMBEDDINGS_FILE = "registered_embeddings.pt"

# Global dictionary to store reference embeddings
registered_embeddings = {}
if os.path.exists(EMBEDDINGS_FILE):
    try:
        registered_embeddings = torch.load(EMBEDDINGS_FILE)
        print(f"Loaded registered users: {list(registered_embeddings.keys())}")
    except Exception as e:
        print(f"Error loading biometrics database: {e}")

def enroll_users_from_folder():
    base_dir = "authorized_users"
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
        print(f"\n[INFO] Created '{base_dir}' directory.")
        print("[INFO] To authorize users, create a folder for them (e.g. 'authorized_users/Admin')")
        print("[INFO] and place photos inside (e.g. 'left.jpg', 'right.jpg', 'with_glasses.jpg', 'without_glasses.jpg').\n")
        return

    updated = False
    for user_name in os.listdir(base_dir):
        user_dir = os.path.join(base_dir, user_name)
        if not os.path.isdir(user_dir): continue
        
        if user_name not in registered_embeddings:
            registered_embeddings[user_name] = {}
            
        for img_name in os.listdir(user_dir):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')): continue
            angle = os.path.splitext(img_name)[0]
            
            img_path = os.path.join(user_dir, img_name)
            img = cv2.imread(img_path)
            if img is None: continue
            
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            boxes, _ = mtcnn.detect(rgb_img)
            
            if boxes is not None and len(boxes) > 0:
                box = boxes[0]
                x1, y1, x2, y2 = [int(coord) for coord in box]
                face_img = rgb_img[max(0, y1):y2, max(0, x1):x2]
                if face_img.size > 0:
                    face_img_resized = cv2.resize(face_img, (160, 160))
                    face_tensor = torch.tensor(face_img_resized, dtype=torch.float32).permute(2, 0, 1).to(device)
                    face_tensor = (face_tensor - 127.5) / 128.0
                    with torch.no_grad():
                        embedding = resnet(face_tensor.unsqueeze(0)).cpu().numpy()[0]
                    
                    registered_embeddings[user_name][angle] = embedding
                    updated = True
                    print(f"[AUTH] Automatically enrolled: {user_name} -> {angle}")

    if updated:
        torch.save(registered_embeddings, EMBEDDINGS_FILE)
        print("[AUTH] Saved updated biometrics database.")

# Run enrollment on startup
enroll_users_from_folder()

# Global to store latest live camera frame
latest_frame = None

@app.get("/")
async def root():
    return {
        "status": "Biometric Authentication Server Online",
        "modes": ["Live", "Static", "Video"],
        "registered_users": list(registered_embeddings.keys())
    }

# --- CORE BIOMETRIC MATCHING FUNCTION ---
def get_face_labels(frame):
    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detect faces
    boxes, probs = mtcnn.detect(rgb_frame)
    results = []
    
    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = [int(coord) for coord in box]
            
            # Default to Unauthorized
            label = "Unauthorized"
            color = (0, 0, 255) # Red
            
            try:
                # Crop and preprocess face
                face_img = rgb_frame[max(0, y1):y2, max(0, x1):x2]
                if face_img.size > 0:
                    face_img_resized = cv2.resize(face_img, (160, 160))
                    face_tensor = torch.tensor(face_img_resized, dtype=torch.float32).permute(2, 0, 1).to(device)
                    face_tensor = (face_tensor - 127.5) / 128.0
                    
                    with torch.no_grad():
                        embedding = resnet(face_tensor.unsqueeze(0)).cpu().numpy()[0]
                    
                    # Search for best match in database
                    min_dist = 999.0
                    best_match_user = None
                    
                    for user, angles in registered_embeddings.items():
                        for angle, ref_embedding in angles.items():
                            if ref_embedding is not None:
                                dist = np.linalg.norm(embedding - ref_embedding)
                                if dist < min_dist:
                                    min_dist = dist
                                    best_match_user = user
                                    
                    # Authentication threshold (Euclidean distance < 0.8 is standard)
                    if min_dist < 0.8:
                        label = f"Authorized: {best_match_user} ({min_dist:.2f})"
                        color = (0, 255, 0) # Green
                    else:
                        label = f"Unauthorized ({min_dist:.2f})"
            except Exception as e:
                pass
                
            results.append((x1, y1, x2, y2, label, color))
            
    return results

# --- FEATURE 1: LIVE FEED & CAMERA FEED ---
def generate_frames():
    global latest_frame
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    frame_count = 0
    last_results = []
    
    while True:
        success, frame = cap.read()
        if not success: break
        
        latest_frame = frame.copy()
        annotated = frame.copy()
        
        # Run heavy biometric inference every 5 frames for high FPS
        if frame_count % 5 == 0:
            last_results = get_face_labels(frame)
            
        for (x1, y1, x2, y2, label, color) in last_results:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
        _, buffer = cv2.imencode('.jpg', annotated)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
        frame_count += 1
    cap.release()

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

def generate_camera_frames(camera_idx: int):
    global latest_frame
    cap = cv2.VideoCapture(camera_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    frame_count = 0
    last_results = []
    
    try:
        while True:
            success, frame = cap.read()
            if not success: break
            
            latest_frame = frame.copy()
            annotated = frame.copy()
            
            # Run heavy biometric inference every 5 frames for high FPS
            if frame_count % 5 == 0:
                last_results = get_face_labels(frame)
                
            for (x1, y1, x2, y2, label, color) in last_results:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
            _, buffer = cv2.imencode('.jpg', annotated)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            
            frame_count += 1
    except Exception as e:
        print(f"Stream error: {e}")
    finally:
        cap.release()

@app.get("/camera_feed")
async def camera_feed(camera_idx: int = 0):
    return StreamingResponse(generate_camera_frames(camera_idx), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/detect_cameras")
async def detect_cameras():
    cameras = []
    for index in range(5):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                name = "Laptop Camera" if index == 0 else f"DroidCam Camera (Camera {index})"
                cameras.append({"id": index, "name": name})
            cap.release()
    if not cameras:
        cameras = [
            {"id": 0, "name": "Laptop Camera (Camera 0)"},
            {"id": 1, "name": "DroidCam Camera (Camera 1)"}
        ]
    return cameras

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)