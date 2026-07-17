import cv2
import os
import tempfile
from .human_tracker import HumanTracker
from ..core.config import settings

import cv2
import os
import tempfile
from ..core.config import settings

class VideoProcessor:
    def __init__(self):
        pass
        
    def frames_to_mp4(self, frames, fps, output_path, max_edge=640):
        if not frames:
            return False
            
        # Tính toán kích thước mới giữ nguyên aspect ratio
        h, w = frames[0].shape[:2]
        if max(h, w) > max_edge:
            scale = max_edge / float(max(h, w))
            new_w, new_h = int(w * scale), int(h * scale)
            # Yêu cầu kích thước phải là số chẵn cho x264/mp4v codec
            new_w = new_w if new_w % 2 == 0 else new_w - 1
            new_h = new_h if new_h % 2 == 0 else new_h - 1
        else:
            new_w, new_h = w, h
            new_w = new_w if new_w % 2 == 0 else new_w - 1
            new_h = new_h if new_h % 2 == 0 else new_h - 1
            
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (new_w, new_h))
        
        for frame in frames:
            if frame.shape[:2] != (new_h, new_w):
                frame = cv2.resize(frame, (new_w, new_h))
            out.write(frame)
            
        out.release()
        return True

    def create_segment(self, frames):
        """
        Gộp frames thành 1 segment video duy nhất, nén lại sao cho cạnh lớn nhất = 640.
        Trả về đường dẫn tới file mp4.
        """
        if not frames:
            return None

        fd, temp_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        
        success = self.frames_to_mp4(frames, settings.VIDEO_FPS, temp_path, max_edge=settings.VIDEO_RESOLUTION_MAX_EDGE)
        
        if success:
            return temp_path
        
        return None

