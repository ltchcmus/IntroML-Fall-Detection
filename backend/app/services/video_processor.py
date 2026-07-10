import cv2
import os
import tempfile
from .human_tracker import HumanTracker
from ..core.config import settings

class VideoProcessor:
    def __init__(self):
        self.tracker = HumanTracker() if settings.ENABLE_HUMAN_CROP else None
        
    def frames_to_mp4(self, frames, fps, output_path, resolution=(640, 640)):
        if not frames:
            return False
            
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') # using mp4v instead of H264 because of opencv build limitations usually. In production, 'avc1' or x264 via ffmpeg is better.
        out = cv2.VideoWriter(output_path, fourcc, fps, resolution)
        for frame in frames:
            # frame is expected to be resized already or we resize it here
            if frame.shape[:2] != (resolution[1], resolution[0]):
                frame = cv2.resize(frame, resolution)
            out.write(frame)
        out.release()
        return True

    def process_window(self, frames, camera_id="cam_01"):
        """
        Process a 6s window of frames.
        Returns a list of dicts: {"person_id": str, "video_path": str, "bbox": [x1, y1, x2, y2]}
        """
        if not frames:
            return []

        resolution = (settings.VIDEO_RESOLUTION_WIDTH, settings.VIDEO_RESOLUTION_HEIGHT)
        results = []

        if settings.ENABLE_HUMAN_CROP and self.tracker:
            # 1. Track humans
            max_boxes = self.tracker.process_frames(frames)
            
            # 2. For each person, crop and save
            for pid, bbox in max_boxes.items():
                cropped_frames = self.tracker.crop_video_for_person(frames, bbox, target_size=resolution)
                
                if cropped_frames:
                    fd, temp_path = tempfile.mkstemp(suffix=".mp4")
                    os.close(fd)
                    
                    success = self.frames_to_mp4(cropped_frames, settings.VIDEO_FPS, temp_path, resolution=resolution)
                    if success:
                        results.append({
                            "person_id": pid,
                            "video_path": temp_path,
                            "bbox": bbox
                        })
        else:
            # Just save the whole video as person_0
            fd, temp_path = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            success = self.frames_to_mp4(frames, settings.VIDEO_FPS, temp_path, resolution=resolution)
            if success:
                results.append({
                    "person_id": "person_0",
                    "video_path": temp_path,
                    "bbox": None
                })
                
        return results
