import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextlib import suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from fall_detection_ai.api.dependencies import (
    get_pipeline_service,
    get_segment_pipeline,
    get_stream_state_registry,
)
from fall_detection_ai.api.routes import router
from fall_detection_ai.core.config import settings
from fall_detection_ai.core.errors import register_exception_handlers


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    get_pipeline_service()
    get_segment_pipeline()
    registry = get_stream_state_registry()

    async def cleanup_stream_states() -> None:
        while True:
            await asyncio.sleep(settings.stream_cleanup_interval_seconds)
            registry.cleanup_expired()

    cleanup_task = asyncio.create_task(cleanup_stream_states())
    try:
        yield
    finally:
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name, lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(router)
    return app


app = create_app()
