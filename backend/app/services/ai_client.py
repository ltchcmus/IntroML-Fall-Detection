import requests
import os
from ..core.config import settings
from ..core.database import SessionLocal, PredictionLog, cleanup_db_if_needed

class AIClient:
    def __init__(self):
        self.api_url = settings.THIRD_PARTY_API_URL

    def predict_segment(self, video_path: str, camera_id: str, stream_id: str, sequence_number: int, segment_start: float, segment_end: float, sensitivity: str = "medium"):
        """
        Gửi request POST tới AI Backend (segment API) để dự đoán.
        """
        result = None
        
        try:
            with open(video_path, 'rb') as f:
                files = {'file': (os.path.basename(video_path), f, 'video/mp4')}
                data = {
                    'camera_id': camera_id,
                    'stream_id': stream_id,
                    'sequence_number': sequence_number,
                    'segment_start_seconds': segment_start,
                    'segment_end_seconds': segment_end,
                    'sensitivity': sensitivity
                }
                response = requests.post(
                    self.api_url,
                    files=files,
                    data=data,
                    timeout=settings.AI_REQUEST_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                
                result = response.json()
        except Exception as e:
            print(f"Lỗi gọi API AI: {e}")
            result = {
                "error": True,
                "message": str(e)
            }
            
        # Ghi Log vào SQLite cho những track bị fall
        if result and "people" in result:
            for person in result.get("people", []):
                person["person_id"] = f"{camera_id}_track_{person.get('track_id')}"
                self._log_prediction({
                    "person_id": person["person_id"],
                    "prediction": person.get("prediction", "non_fall"),
                    "fall_probability": person.get("fall_probability", 0.0),
                    "fall_detected": person.get("fall_detected", False),
                    "sensitivity_used": sensitivity
                })
        
        return result

    def _log_prediction(self, result: dict):
        # Auto cleanup if DB is too large
        cleanup_db_if_needed()
        
        with SessionLocal() as db:
            log_entry = PredictionLog(
                person_id=result["person_id"],
                prediction=result["prediction"],
                fall_probability=result["fall_probability"],
                fall_detected=result["fall_detected"],
                sensitivity=result.get("sensitivity_used", "medium")
            )
            db.add(log_entry)
            db.commit()
