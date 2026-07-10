import os
import sqlite3
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Boolean, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "logs.db")
MAX_DB_SIZE_MB = 10

engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    person_id = Column(String, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    prediction = Column(String)
    fall_probability = Column(Float)
    fall_detected = Column(Boolean)
    sensitivity = Column(String)

Base.metadata.create_all(bind=engine)

def cleanup_db_if_needed():
    if os.path.exists(DB_PATH):
        size_mb = os.path.getsize(DB_PATH) / (1024 * 1024)
        if size_mb > MAX_DB_SIZE_MB:
            # Simple cleanup: delete oldest 50% of records
            with SessionLocal() as db:
                count = db.query(PredictionLog).count()
                if count > 0:
                    oldest_logs = db.query(PredictionLog).order_by(PredictionLog.timestamp.asc()).limit(count // 2).all()
                    for log in oldest_logs:
                        db.delete(log)
                    db.commit()
                    db.execute("VACUUM") # Reclaim space
                    db.commit()
