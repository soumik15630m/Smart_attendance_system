import datetime

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.attendance import Attendance
from src.redis_config import CacheCircuitOpen, CacheClient
from src.utils.logging import logger


class AttendanceService:
    def __init__(self, db: AsyncSession, cache: CacheClient):
        self.db = db
        self.cache = cache

    async def _is_recently_marked(self, key: str) -> bool:
        try:
            return bool(await self.cache.get(key))
        except CacheCircuitOpen:
            return False
        except Exception:  # noqa: BLE001 - cache outage falls back to DB constraint
            logger.warning(
                "Cache unavailable on cooldown check, falling back to DB "
                "unique constraint for key=%s",
                key,
                exc_info=True,
            )
            return False

    async def _mark_recently_marked(self, key: str) -> None:
        try:
            await self.cache.setex(key, 43200, "marked")
        except CacheCircuitOpen:
            return
        except Exception:  # noqa: BLE001 - cache outage is non-fatal here
            logger.warning(
                "Cache unavailable, could not set cooldown for key=%s",
                key,
                exc_info=True,
            )
            return

    async def mark_attendance(self, person_id: int, confidence_score: float):
        today = datetime.date.today()
        cache_key = f"attendance:{person_id}:{today}"

        if await self._is_recently_marked(cache_key):
            return None, False

        # Only the daily uniqueness conflict is a duplicate. FK failures and
        # other integrity errors must propagate rather than populate the cache.
        statement = (
            insert(Attendance)
            .values(
                person_id=person_id,
                date=today,
                method="face_bio",
                confidence_score=confidence_score,
            )
            .on_conflict_do_nothing(constraint="uq_person_attendance_daily")
            .returning(Attendance)
        )
        result = await self.db.execute(statement)
        record = result.scalar_one_or_none()
        await self.db.commit()
        await self._mark_recently_marked(cache_key)
        return record, record is not None
