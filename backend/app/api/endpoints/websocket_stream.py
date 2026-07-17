from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import cv2
import numpy as np
import asyncio
import base64
import time
import uuid
import os
import shutil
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

async def process_segment_task(process_frames, stream_id, sequence_number, seg_start, seg_end, camera_id, sensitivity, websocket):
    try:
        def sync_task():
            video_path = video_processor.create_segment(process_frames)
            res = None
            if video_path:
                shutil.copy(video_path, "debug_last_segment.mp4")
                res = ai_client.predict_segment(
                    video_path=video_path,
                    camera_id=camera_id,
                    stream_id=stream_id,
                    sequence_number=sequence_number,
                    segment_start=seg_start,
                    segment_end=seg_end,
                    sensitivity=sensitivity
                )
                if os.path.exists(video_path):
                    os.remove(video_path)
            return res
            
        result = await asyncio.to_thread(sync_task)
        if result:
            await manager.send_personal_message(result, websocket)
    except Exception as e:
        print(f"Error in background task: {e}")

@router.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket, camera_id: str = "cam_01", sensitivity: str = "medium"):
    """
    WebSocket endpoint for receiving video stream from mobile UI.
    """
    await manager.connect(websocket)
    
    # Khởi tạo tracking state cho mỗi connection (stream)
    stream_id = uuid.uuid4().hex
    sequence_number = 1
    
    frame_buffer = []
    # Lưu thời điểm bắt đầu của segment hiện tại theo thời gian thực (giả định real-time capture)
    stream_start_time = time.time()
    segment_start_time = stream_start_time
    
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
            elapsed = current_time - segment_start_time
            
            # Process every PROCESS_INTERVAL_SECONDS (non-overlapping segments)
            if elapsed >= settings.PROCESS_INTERVAL_SECONDS:
                # Copy the buffer to process
                process_frames = list(frame_buffer)
                # Clear buffer for the next segment
                frame_buffer.clear()
                
                segment_end_time = current_time
                seg_start_sec = segment_start_time - stream_start_time
                seg_end_sec = segment_end_time - stream_start_time
                
                # Cập nhật thời gian bắt đầu cho segment tiếp theo
                segment_start_time = current_time
                
                if not process_frames:
                    continue
                    
                print(f"DEBUG: Processing segment with {len(process_frames)} frames")
                with open("debug_frames.log", "a") as f:
                    f.write(f"Segment processed with {len(process_frames)} frames\n")
                    
                asyncio.create_task(
                    process_segment_task(
                        process_frames, stream_id, sequence_number,
                        seg_start_sec, seg_end_sec, camera_id, sensitivity, websocket
                    )
                )
                
                # Tăng sequence
                sequence_number += 1
                    
    except WebSocketDisconnect as e:
        manager.disconnect(websocket)
        print(f"WebSocketDisconnect: {e.code}")
    except Exception as e:
        manager.disconnect(websocket)
        print(f"Error: {e}")

