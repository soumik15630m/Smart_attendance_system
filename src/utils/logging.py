"""Application logger; handlers are owned by the hosting process (e.g. Uvicorn)."""

import logging

logger = logging.getLogger("face_attendance_app")
