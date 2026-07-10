from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import cv2
import numpy as np
import asyncio
import base64
import time
from typing import List, Dict
from ...services.video_processor import VideoProcessor
from ...services.ai_client import AIClient
from ...core.config import settings

router = APIRouter()

# Store active connections
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def send_personal_message(self, message: dict, websocket: WebSocket):
        await websocket.send_json(message)

manager = ConnectionManager()
video_processor = VideoProcessor()
ai_client = AIClient()

@router.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket, camera_id: str = "cam_01", sensitivity: str = "medium"):
    """
    WebSocket endpoint for receiving video stream from mobile UI.
    """
    await manager.connect(websocket)
    frame_buffer = []
    last_process_time = time.time()
    
    try:
        while True:
            # Receive frame as base64 string or binary
            data = await websocket.receive_text()
            
            # Assuming data is base64 encoded jpeg
            if data.startswith("data:image"):
                data = data.split(",")[1]
            
            img_bytes = base64.b64decode(data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is not None:
                frame_buffer.append(frame)
                
            current_time = time.time()
            # Maintain the buffer to only keep the last VIDEO_WINDOW_SECONDS
            # Assuming ~30fps, 6s window = 180 frames. We keep trimming it roughly.
            max_frames = settings.VIDEO_WINDOW_SECONDS * settings.VIDEO_FPS
            if len(frame_buffer) > max_frames:
                frame_buffer = frame_buffer[-max_frames:]

            # Process every PROCESS_INTERVAL_SECONDS
            if current_time - last_process_time >= settings.PROCESS_INTERVAL_SECONDS:
                last_process_time = current_time
                
                # Copy the buffer to process
                process_frames = list(frame_buffer)
                
                # Run YOLO tracking & cropping
                cropped_videos = video_processor.process_window(process_frames, camera_id)
                
                # Send to 3rd party API and return results to UI
                for cv in cropped_videos:
                    person_id = cv["person_id"]
                    video_path = cv["video_path"]
                    bbox = cv["bbox"]
                    
                    # Call AI Client
                    result = ai_client.predict_video(
                        video_path=video_path,
                        person_id=person_id,
                        camera_id=camera_id,
                        sensitivity=sensitivity
                    )
                    
                    # Merge bounding box to result for UI drawing
                    if bbox:
                        result["bounding_box"] = bbox
                        
                    # Send result back to UI
                    await manager.send_personal_message(result, websocket)
                    
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        manager.disconnect(websocket)
        print(f"Error: {e}")
