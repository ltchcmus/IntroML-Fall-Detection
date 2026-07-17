from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .api.endpoints import websocket_stream, logs

app = FastAPI(title="Fall Detection Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(websocket_stream.router)
app.include_router(logs.router, prefix="/api/logs", tags=["logs"])

@app.get("/health")
def health_check():
    return {"status": "ok"}
