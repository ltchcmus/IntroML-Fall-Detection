import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App Settings
    APP_NAME: str = "Fall Detection API"
    
    # 3rd Party API Settings
    THIRD_PARTY_API_URL: str = os.getenv("THIRD_PARTY_API_URL", "http://localhost:8000/predict/video")
    
    # Video Processing Settings
    VIDEO_FPS: int = int(os.getenv("VIDEO_FPS", "30"))
    PROCESS_INTERVAL_SECONDS: int = int(os.getenv("PROCESS_INTERVAL_SECONDS", "2"))
    VIDEO_WINDOW_SECONDS: int = int(os.getenv("VIDEO_WINDOW_SECONDS", "6"))
    
    # Video Compression Settings
    VIDEO_RESOLUTION_WIDTH: int = int(os.getenv("VIDEO_RESOLUTION_WIDTH", "640"))
    VIDEO_RESOLUTION_HEIGHT: int = int(os.getenv("VIDEO_RESOLUTION_HEIGHT", "640"))
    
    # YOLO Human Crop Toggle
    ENABLE_HUMAN_CROP: bool = os.getenv("ENABLE_HUMAN_CROP", "true").lower() in ("true", "1", "yes")

settings = Settings()
