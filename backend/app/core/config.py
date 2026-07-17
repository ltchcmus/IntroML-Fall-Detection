import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App Settings
    APP_NAME: str = "Fall Detection API"
    
    # 3rd Party API Settings
    THIRD_PARTY_API_URL: str = os.getenv("THIRD_PARTY_API_URL", "http://localhost:8000/api/v1/predictions/segment")
    
    # Video Processing Settings
    VIDEO_FPS: int = int(os.getenv("VIDEO_FPS", "30"))
    PROCESS_INTERVAL_SECONDS: int = int(os.getenv("PROCESS_INTERVAL_SECONDS", "2"))
    
    # Video Compression Settings
    VIDEO_RESOLUTION_MAX_EDGE: int = int(os.getenv("VIDEO_RESOLUTION_MAX_EDGE", "640"))
    
    # YOLO Human Crop Toggle (Legacy)
    ENABLE_HUMAN_CROP: bool = os.getenv("ENABLE_HUMAN_CROP", "false").lower() in ("true", "1", "yes")

settings = Settings()
