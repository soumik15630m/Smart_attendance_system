import datetime

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.models import Attendance, Person


def _make_person(name="Alice", employee_id="EMP-001", embedding_value=1.0):
    vec = [0.0] * 512
    vec[0] = embedding_value
    return Person(name=name, employee_id=employee_id, embedding=vec)


@pytest.mark.asyncio
async def test_person_defaults_role_and_active(db_session):
    person = _make_person()
    db_session.add(person)
    await db_session.flush()
    assert person.role == "employee"
    assert person.is_active is True


@pytest.mark.asyncio
async def test_person_repr_includes_id_and_name(db_session):
    person = _make_person()
    db_session.add(person)
    await db_session.flush()
    assert repr(person) == f"<Person(id={person.id}, name='Alice')>"


@pytest.mark.asyncio
async def test_person_sets_timestamps_on_insert(db_session):
    person = _make_person()
    db_session.add(person)
    await db_session.flush()
    await db_session.refresh(person)
    assert person.created_at is not None
    assert person.updated_at is not None


@pytest.mark.asyncio
async def test_person_employee_id_unique_constraint(db_session):
    db_session.add(_make_person(name="Alice", employee_id="EMP-DUP"))
    await db_session.flush()
    db_session.add(_make_person(name="Bob", employee_id="EMP-DUP", embedding_value=0.5))
    with pytest.raises(IntegrityError):
        await db_session.flush()


@pytest.mark.asyncio
async def test_attendance_defaults_method_to_face_bio(db_session):
    person = _make_person()
    db_session.add(person)
    await db_session.flush()

    attendance = Attendance(person_id=person.id, date=datetime.date.today())  # noqa: DTZ011
    db_session.add(attendance)
    await db_session.flush()
    await db_session.refresh(attendance)
    assert attendance.method == "face_bio"


@pytest.mark.asyncio
async def test_attendance_repr_includes_person_id_and_date(db_session):
    person = _make_person()
    db_session.add(person)
    await db_session.flush()

    today = datetime.date.today()  # noqa: DTZ011
    attendance = Attendance(person_id=person.id, date=today)
    db_session.add(attendance)
    await db_session.flush()
    assert repr(attendance) == f"<Attendance(person_id={person.id}, date='{today}')>"


@pytest.mark.asyncio
async def test_attendance_unique_per_person_per_day(db_session):
    person = _make_person()
    db_session.add(person)
    await db_session.flush()

    today = datetime.date.today()  # noqa: DTZ011
    db_session.add(Attendance(person_id=person.id, date=today))
    await db_session.flush()
    db_session.add(Attendance(person_id=person.id, date=today))
    with pytest.raises(IntegrityError):
        await db_session.flush()


@pytest.mark.asyncio
async def test_deleting_person_cascades_to_attendance_logs(db_session):
    person = _make_person()
    db_session.add(person)
    await db_session.flush()

    attendance = Attendance(person_id=person.id, date=datetime.date.today())  # noqa: DTZ011
    db_session.add(attendance)
    await db_session.flush()
    attendance_id = attendance.id

    await db_session.delete(person)
    await db_session.flush()

    remaining = await db_session.execute(
        select(Attendance).where(Attendance.id == attendance_id)
    )
    assert remaining.scalar_one_or_none() is None
