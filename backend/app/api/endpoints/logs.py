from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from ...core.database import SessionLocal, PredictionLog
from typing import List
from pydantic import BaseModel
from datetime import datetime

router = APIRouter()

class LogResponse(BaseModel):
    id: int
    person_id: str
    timestamp: datetime
    prediction: str
    fall_probability: float
    fall_detected: bool
    sensitivity: str

    class Config:
        from_attributes = True

# Dependency to get DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@router.get("/", response_model=List[LogResponse])
def get_logs(limit: int = 50, db: Session = Depends(get_db)):
    """
    Fetch the latest prediction logs, ordered by timestamp descending.
    """
    logs = db.query(PredictionLog).order_by(PredictionLog.timestamp.desc()).limit(limit).all()
    return logs
