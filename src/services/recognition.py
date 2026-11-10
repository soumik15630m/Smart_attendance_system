from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from src.config import settings
from src.models.person import Person


class RecognitionService:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def find_nearest_match(
        self, embedding: list[float]
    ) -> tuple[Person, float] | None:
        """Return (person, distance) for the nearest active match below threshold."""

        query_with_dist = (
            select(
                Person, Person.embedding.cosine_distance(embedding).label("distance")
            )
            .options(defer(Person.embedding))
            .where(Person.is_active.is_(True))
            .order_by("distance")
            .limit(1)
        )

        result = await self.db.execute(query_with_dist)
        match = result.first()

        if not match:
            return None

        person_obj, distance = match

        if distance < settings.SIMILARITY_THRESHOLD:
            return person_obj, distance

        return None
