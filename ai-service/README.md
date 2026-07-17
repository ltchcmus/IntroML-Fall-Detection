# Backend AI Service

FastAPI service cho fall detection nhiều người từ video độc lập hoặc segment camera realtime.

Tài liệu đầy đủ và được dùng làm nguồn thông tin chung nằm tại [../../docs/backend_ai.md](../../docs/backend_ai.md).

Chạy local:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
uvicorn fall_detection_ai.main:app --host 0.0.0.0 --port 8001 --reload
```

Swagger: `http://127.0.0.1:8001/docs`.

Endpoint realtime: `POST /api/v1/predictions/segment`. Backend Web gửi segment liên tiếp, không chồng lặp, cùng `camera_id`, `stream_id`, sequence và khoảng timestamp; Backend AI giữ ByteTrack và rolling skeleton timeline trong RAM theo camera stream.
