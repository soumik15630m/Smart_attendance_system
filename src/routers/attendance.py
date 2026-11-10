import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from src.database import get_db
from src.models.attendance import Attendance
from src.models.person import Person
from src.redis_config import get_redis
from src.schemas.attendance import AttendanceRead
from src.schemas.embedding import Embedding
from src.services.attendance import AttendanceService
from src.services.recognition import RecognitionService
from src.utils.security import verify_api_key

router = APIRouter(
    prefix="/attendance", tags=["attendance"], dependencies=[Depends(verify_api_key)]
)


class IdentifyRequest(BaseModel):
    embedding: Embedding
    camera_id: str = Field(min_length=1, max_length=100)


@router.post("/identify")
async def identify_and_mark(
    request: IdentifyRequest,
    db: AsyncSession = Depends(get_db),
    cache=Depends(get_redis),
):
    rec_service = RecognitionService(db)
    att_service = AttendanceService(db, cache)

    match = await rec_service.find_nearest_match(request.embedding)

    if not match:
        return {"status": "unknown", "message": "No matching person found"}

    person, distance = match
    confidence_score = max(0.0, min(1.0, 1.0 - distance))

    # Capture the fields we need before calling mark_attendance: on a
    # cache-outage fallback to the DB's unique constraint, that call
    # rolls back the session, which expires every ORM object bound to
    # it (including `person`, loaded above in this same session).
    # Touching person.name/employee_id afterwards would then trigger an
    # implicit synchronous refresh that SQLAlchemy's async engine can't
    # perform outside of an awaited context, raising MissingGreenlet.
    person_name = person.name
    person_employee_id = person.employee_id

    _record, created = await att_service.mark_attendance(person.id, confidence_score)

    if created:
        return {
            "status": "success",
            "person_name": person_name,
            "employee_id": person_employee_id,
        }
    else:
        return {
            "status": "ignored",
            "message": "Attendance already marked recently",
            "person_name": person_name,
        }


@router.get("/history", response_model=list[AttendanceRead])
async def get_attendance_history(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    date: str | None = Query(None, description="Filter by date (YYYY-MM-DD)"),
    db: AsyncSession = Depends(get_db),
):
    """
    Fetch attendance history with optional date filtering.
    """
    query = select(Attendance).options(
        joinedload(Attendance.person).defer(Person.embedding)
    )

    if date:
        try:
            filter_date = datetime.datetime.strptime(date, "%Y-%m-%d").date()
            query = query.where(Attendance.date == filter_date)
        except ValueError:
            raise HTTPException(
                status_code=400, detail="Invalid date format. Use YYYY-MM-DD"
            )

    query = (
        query.order_by(Attendance.created_at.desc(), Attendance.id.desc())
        .offset(skip)
        .limit(limit)
    )

    result = await db.execute(query)
    return result.scalars().all()
