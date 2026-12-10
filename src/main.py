import os
from contextlib import asynccontextmanager
from pathlib import Path

from alembic.config import Config
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from alembic import command  # type: ignore
from src.config import settings
from src.database import engine
from src.redis_config import init_cache, shutdown_cache
from src.routers import (
    attendance_router,
    health_router,
    local_ui_router,
    persons_router,
    web_stream,
)
from src.routers.local_ui import SCRIPT_RUNNER
from src.utils.network import is_loopback_host as _is_loopback_host

WEBUI_DIR = Path(__file__).resolve().parent / "webui"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Server starting up... DB URL: {settings.DATABASE_URL.split('@')[-1]}")
    try:
        print(" Checking for database migrations...")
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        alembic_ini_path = os.path.join(root_dir, "alembic.ini")

        alembic_cfg = Config(alembic_ini_path)
        alembic_cfg.set_main_option(
            "script_location", os.path.join(root_dir, "alembic")
        )
        await run_in_threadpool(command.upgrade, alembic_cfg, "head")
        print("Database is up to date.")
    except Exception as e:  # noqa: BLE001 - non-fatal, app continues to start
        print(f" Migration Warning: {e}")
    try:
        async with engine.begin() as conn:
            await conn.execute(text("SELECT 1"))
        print("Database connection established.")
    except Exception as e:  # noqa: BLE001 - logged, app continues to start
        print(f"CRITICAL: Database connection failed! {e}")
    try:
        await init_cache()
        yield
    finally:
        try:
            await run_in_threadpool(SCRIPT_RUNNER.shutdown)
        finally:
            try:
                await shutdown_cache()
            finally:
                await engine.dispose()


app = FastAPI(title=settings.PROJECT_NAME, version=settings.VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def enforce_local_only_mode(request: Request, call_next):
    if settings.LOCAL_ONLY:
        client_host = request.client.host if request.client else None
        if not _is_loopback_host(client_host):
            return JSONResponse(
                status_code=403,
                content={
                    "detail": "Local-only mode is enabled. Access is allowed only from this machine."
                },
            )
    return await call_next(request)


app.mount("/ui/static", StaticFiles(directory=str(WEBUI_DIR)), name="ui-static")

# --- Register Routers ---
app.include_router(attendance_router)
app.include_router(health_router)
app.include_router(web_stream.router)
app.include_router(persons_router)
app.include_router(local_ui_router)


def start():
    import uvicorn

    host = "127.0.0.1" if settings.LOCAL_ONLY else settings.HOST
    uvicorn.run(
        "src.main:app",
        host=host,
        port=settings.PORT,
        reload=settings.DEBUG,
    )


@app.get("/")
async def root():
    return {
        "message": f"Welcome to {settings.PROJECT_NAME}",
        "dashboard": "/ui",
        "docs": "/docs",
        "version": settings.VERSION,
        "local_only": settings.LOCAL_ONLY,
    }
