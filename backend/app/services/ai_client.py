import requests
import os
from ..core.config import settings
from ..core.database import SessionLocal, PredictionLog, cleanup_db_if_needed
from datetime import datetime

class AIClient:
    def __init__(self):
        self.api_url = settings.THIRD_PARTY_API_URL

    def predict_video(self, video_path: str, person_id: str, camera_id: str, sensitivity: str = "medium"):
        """
        Gửi request POST tới 3rd-party API để dự đoán Fall/Non-Fall.
        """
        result = None
        USE_MOCK = True  # TODO: THỊNH - Đổi thành False để gọi API thật
        
        if USE_MOCK:
            # --- MOCK IMPLEMENTATION ĐỂ TEST UI ---
            import time
            import random
            time.sleep(0.5)
            
            is_fall = random.choice([True, False])
            prob = random.uniform(0.8, 1.0) if is_fall else random.uniform(0.0, 0.3)
            
            result = {
                "prediction": "fall" if is_fall else "non_fall",
                "fall_probability": round(prob, 2),
                "fall_detected": is_fall,
                "sensitivity_used": sensitivity,
                "person_id": person_id,
                "timestamp": datetime.utcnow().isoformat()
            }
        else:
            # --- REAL API CALL ---
            # TODO: THỊNH - Uncomment và chỉnh sửa đoạn code dưới đây để gọi API
            """
            try:
                with open(video_path, 'rb') as f:
                    files = {'video': (os.path.basename(video_path), f, 'video/mp4')}
                    data = {
                        'person_id': person_id,
                        'camera_id': camera_id,
                        'sensitivity': sensitivity
                    }
                    response = requests.post(self.api_url, files=files, data=data, timeout=5)
                    response.raise_for_status()
                    
                    api_data = response.json()
                    result = {
                        "prediction": api_data.get("prediction", "non_fall"),
                        "fall_probability": api_data.get("fall_probability", 0.0),
                        "fall_detected": api_data.get("fall_detected", False),
                        "sensitivity_used": api_data.get("sensitivity_used", sensitivity),
                        "person_id": person_id,
                        "timestamp": datetime.utcnow().isoformat()
                    }
            except Exception as e:
                print(f"Lỗi gọi API AI: {e}")
                # Trả về kết quả mặc định nếu lỗi
                result = {
                    "prediction": "non_fall",
                    "fall_probability": 0.0,
                    "fall_detected": False,
                    "sensitivity_used": sensitivity,
                    "person_id": person_id,
                    "timestamp": datetime.utcnow().isoformat()
                }
            """
            pass # Xóa pass khi uncomment đoạn trên
        
        # Ghi Log vào SQLite
        if result:
            self._log_prediction(result)
        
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
