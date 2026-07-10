import cv2
import numpy as np
from ultralytics import YOLO

class HumanTracker:
    def __init__(self, model_path="yolov8n.pt"):
        # We use YOLOv8 nano for speed. ultralytics will download it automatically if not present.
        self.model = YOLO(model_path)
    
    def process_frames(self, frames):
        """
        Process a list of frames, detect humans, and return bounding boxes.
        Returns a dict mapping person_id to a list of bounding boxes (one for each frame).
        For simplicity in this skeleton, we just track the max bounding box for each detected person.
        """
        results = self.model.track(frames, persist=True, classes=[0], verbose=False) # class 0 is person
        
        person_boxes = {}
        for i, result in enumerate(results):
            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                track_ids = result.boxes.id.int().cpu().numpy()
                
                for box, track_id in zip(boxes, track_ids):
                    pid = f"person_{track_id}"
                    if pid not in person_boxes:
                        person_boxes[pid] = []
                    # Append (frame_idx, box)
                    person_boxes[pid].append((i, box))
                    
        # Now, calculate the maximum bounding box for each person across all frames they appear in
        max_boxes = {}
        for pid, box_list in person_boxes.items():
            all_boxes = np.array([b[1] for b in box_list])
            x_min = np.min(all_boxes[:, 0])
            y_min = np.min(all_boxes[:, 1])
            x_max = np.max(all_boxes[:, 2])
            y_max = np.max(all_boxes[:, 3])
            max_boxes[pid] = [int(x_min), int(y_min), int(x_max), int(y_max)]
            
        return max_boxes

    def crop_video_for_person(self, frames, bbox, target_size=(640, 640)):
        """
        Crop all frames for a specific person's bounding box and resize to target_size.
        """
        x_min, y_min, x_max, y_max = bbox
        cropped_frames = []
        for frame in frames:
            # Ensure coordinates are within frame bounds
            h, w = frame.shape[:2]
            x1, y1 = max(0, x_min), max(0, y_min)
            x2, y2 = min(w, x_max), min(h, y_max)
            
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                crop = cv2.resize(crop, target_size)
                cropped_frames.append(crop)
        return cropped_frames
