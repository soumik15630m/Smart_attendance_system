from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "Face Attendance System"
    VERSION: str = "1.0.0"
    DEBUG: bool = True
    SQL_ECHO: bool = False
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    LOCAL_ONLY: bool = True

    # postgresql+asyncpg://user:pass@host:port/db
    DATABASE_URL: str = ""

    # Async connection pool sizing. Defaults match SQLAlchemy's own
    # defaults (5 + 10 overflow); raise these if you see connections
    # queuing under concurrent camera/attendance traffic. Some managed
    # Postgres providers (pgbouncer, Neon, etc.) cap total connections
    # lower than you'd expect, so check that before raising too far.
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_RECYCLE_SECONDS: int = 1800

    # auto -> upstash -> redis (local auto-start)
    CACHE_BACKEND: str = "auto"
    REDIS_URL: str = "redis://localhost:6379/0"
    AUTO_START_LOCAL_REDIS: bool = True
    LOCAL_REDIS_START_CMD: str = ""
    LOCAL_REDIS_START_TIMEOUT_SECONDS: float = 12.0
    PREFER_DOCKER_REDIS: bool = True
    UPSTASH_REDIS_REST_URL: str = ""
    UPSTASH_REDIS_REST_TOKEN: str = ""

    # Static header key required on protected endpoints (X-API-Key).
    # Left empty by default so local/dev usage keeps working without setup;
    # it MUST be set in any deployment reachable outside localhost.
    API_KEY: str = ""

    # Comma-separated list of allowed CORS origins. Wildcard ("*") is only
    # honored when DEBUG is True, since "*" combined with credentials is
    # rejected by browsers and is unsafe in production anyway.
    ALLOWED_ORIGINS: str = "http://localhost:8000,http://127.0.0.1:8000"

    # 0.5 is a good default for InsightFace.
    SIMILARITY_THRESHOLD: float = Field(default=0.5, gt=0, le=2)

    # pgvector HNSW query-time recall knob. Higher = better recall, slightly
    # higher latency. Default (40) is pgvector's own default; 80-120 is a
    # reasonable range once the persons table grows past a few thousand rows.
    HNSW_EF_SEARCH: int = Field(default=80, ge=1, le=1000)
    STREAM_SEND_TIMEOUT_SECONDS: float = Field(default=0.25, gt=0, le=30)
    MAX_VIDEO_FRAME_BYTES: int = Field(default=2_000_000, ge=1)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def cors_origins(self) -> list[str]:
        if self.DEBUG and not self.ALLOWED_ORIGINS.strip():
            return ["*"]
        origins = [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]
        if not self.DEBUG and "*" in origins:
            raise ValueError("Wildcard CORS origins require DEBUG=true")
        return origins


settings = Settings()

if not settings.DEBUG and not settings.API_KEY:
    raise RuntimeError(
        "API_KEY must be set (via .env or environment) when DEBUG is False."
    )
