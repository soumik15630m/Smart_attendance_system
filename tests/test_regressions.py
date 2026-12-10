"""Behavioral contracts: malformed clients, races, outages and query budgets."""

import asyncio
import datetime
import math
from contextlib import contextmanager
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, event, func, select
from sqlalchemy.exc import IntegrityError

from src.database import AsyncSessionLocal, engine
from src.models.attendance import Attendance
from src.models.person import Person
from src.redis_config import get_redis
from src.schemas.person import PersonCreate
from src.services.attendance import AttendanceService


@contextmanager
def statements():
    seen = []

    def observe(conn, cursor, statement, parameters, context, executemany):
        if not statement.startswith(
            ("SAVEPOINT", "RELEASE SAVEPOINT", "ROLLBACK TO SAVEPOINT")
        ):
            seen.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", observe)
    try:
        yield seen
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", observe)


@pytest.mark.parametrize("length", [0, 1, 511, 513, 1024])
@pytest.mark.parametrize("path", ["/persons/register", "/attendance/identify"])
async def test_wrong_dimension_is_a_client_error(client, path, length):
    r = await client.post(
        path,
        json={"name": "Bad Vector", "camera_id": "camera", "embedding": [1.0] * length},
    )
    assert r.status_code == 422


@pytest.mark.parametrize("path", ["/persons/register", "/attendance/identify"])
async def test_zero_vector_is_rejected_before_search(client, path):
    with statements() as queries:
        r = await client.post(
            path,
            json={
                "name": "Zero Vector",
                "camera_id": "camera",
                "embedding": [0.0] * 512,
            },
        )
    assert r.status_code == 422
    assert queries == []


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "not-a-float"])
@pytest.mark.parametrize("path", ["/persons/register", "/attendance/identify"])
async def test_nonfinite_vectors_are_client_errors(client, path, value):
    r = await client.post(
        path,
        json={
            "name": "Invalid Vector",
            "camera_id": "camera",
            "embedding": [value] + [0.0] * 511,
        },
    )
    assert r.status_code == 422


@pytest.mark.parametrize("magnitude", [1e-300, 1e300, 1.0, 7.0])
def test_embedding_normalization_preserves_direction_across_float_ranges(magnitude):
    vector = PersonCreate(
        name="Valid Person",
        employee_id=None,
        role="employee",
        embedding=[3 * magnitude, 4 * magnitude] + [0.0] * 510,
    ).embedding
    assert vector[:2] == pytest.approx([0.6, 0.8])
    assert math.hypot(*vector) == pytest.approx(1.0)


async def test_history_has_one_query_and_never_fetches_biometric_vectors(
    client, sample_embedding
):
    r = await client.post(
        "/persons/register", json={"name": "Alice", "embedding": sample_embedding}
    )
    assert r.status_code == 200
    assert (
        await client.post(
            "/attendance/identify",
            json={"embedding": sample_embedding, "camera_id": "cam"},
        )
    ).json()["status"] == "success"
    with statements() as queries:
        r = await client.get("/attendance/history")
    assert r.status_code == 200
    assert r.json()[0]["person"]["name"] == "Alice"
    assert len(queries) == 1
    assert "embedding" not in queries[0]
    with statements() as queries:
        r = await client.get("/ui/api/attendance/recent")
    assert r.json()["records"][0]["person_name"] == "Alice"
    assert len(queries) == 1
    assert "embedding" not in queries[0]


async def test_overview_counts_without_join_multiplication(
    client, db_session, sample_embedding
):
    a = Person(name="Alice", embedding=sample_embedding)
    b = Person(name="Bob", embedding=sample_embedding)
    db_session.add_all([a, b])
    await db_session.flush()
    db_session.add_all(
        [
            Attendance(person_id=a.id, date=datetime.date.today()),
            Attendance(person_id=a.id, date=datetime.date(2000, 1, 1)),
        ]
    )
    await db_session.flush()
    with statements() as queries:
        r = await client.get("/ui/api/overview")
    assert r.json()["people_count"] == 2
    assert r.json()["attendance_today"] == 1
    assert len(queries) == 1


@pytest.fixture
async def committed_person(prepare_database, sample_embedding):
    async with AsyncSessionLocal() as db:
        person = Person(name="Race Person", embedding=sample_embedding)
        db.add(person)
        await db.commit()
        person_id = person.id
    try:
        yield person_id
    finally:
        async with AsyncSessionLocal() as db:
            await db.execute(
                delete(Attendance).where(Attendance.person_id == person_id)
            )
            await db.execute(delete(Person).where(Person.id == person_id))
            await db.commit()


async def test_concurrent_identification_records_exactly_one_checkin(
    committed_person, sample_embedding
):
    from src.routers.attendance import router

    app = FastAPI()
    app.include_router(router)
    cache = AsyncMock()
    cache.get.return_value = None
    app.dependency_overrides[get_redis] = lambda: cache
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        results = await asyncio.gather(
            *(
                c.post(
                    "/attendance/identify",
                    json={"embedding": sample_embedding, "camera_id": f"cam-{i}"},
                )
                for i in range(8)
            )
        )
    assert all(r.status_code == 200 for r in results)
    assert sorted(r.json()["status"] for r in results) == ["ignored"] * 7 + ["success"]
    async with AsyncSessionLocal() as db:
        assert (
            await db.scalar(
                select(func.count())
                .select_from(Attendance)
                .where(Attendance.person_id == committed_person)
            )
            == 1
        )


async def test_deleted_person_is_not_misreported_as_duplicate(db_session, fake_cache):
    with pytest.raises(IntegrityError):
        await AttendanceService(db_session, fake_cache).mark_attendance(-1, 0.9)
    await db_session.rollback()
    assert fake_cache._store == {}


async def test_insert_and_duplicate_use_one_statement_each(committed_person):
    cache = AsyncMock()
    cache.get.return_value = None
    async with AsyncSessionLocal() as db:
        with statements() as queries:
            record, created = await AttendanceService(db, cache).mark_attendance(
                committed_person, 0.8
            )
        assert created and record.confidence_score == pytest.approx(0.8)
        assert len(queries) == 1
        with statements() as queries:
            record, created = await AttendanceService(db, cache).mark_attendance(
                committed_person, 0.9
            )
        assert record is None and not created
        assert len(queries) == 1
        # A duplicate does not roll back or invalidate unrelated ORM objects.
        person = await db.get(Person, committed_person)
        assert person is not None and person.name == "Race Person"


async def test_registration_race_prevents_duplicate_faces(
    prepare_database, sample_embedding, monkeypatch
):
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.routers.persons import router

    original_commit = AsyncSession.commit

    async def delayed_commit(session):
        # A realistic delayed commit makes enrollment overlap deterministic;
        # retain the actual database transaction and uniqueness behavior.
        await asyncio.sleep(0.025)
        await original_commit(session)

    monkeypatch.setattr(AsyncSession, "commit", delayed_commit)
    app = FastAPI()
    app.include_router(router)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        results = await asyncio.gather(
            *(
                c.post(
                    "/persons/register",
                    json={
                        "name": "Race Enrollment",
                        "employee_id": f"race-enroll-{i}",
                        "embedding": sample_embedding,
                    },
                )
                for i in range(5)
            )
        )
    try:
        assert sorted(r.status_code for r in results) == [200] + [400] * 4
        async with AsyncSessionLocal() as db:
            assert (
                await db.scalar(
                    select(func.count())
                    .select_from(Person)
                    .where(Person.name == "Race Enrollment")
                )
                == 1
            )
    finally:
        async with AsyncSessionLocal() as db:
            await db.execute(delete(Person).where(Person.name == "Race Enrollment"))
            await db.commit()


async def test_threshold_equality_is_not_accepted(
    db_session, sample_embedding, monkeypatch
):
    from src.config import settings
    from src.services.recognition import RecognitionService

    # Orthogonal vectors have exactly distance 1 in float32, avoiding fuzzy boundaries.
    person = Person(name="Orthogonal", embedding=[0.0, 1.0] + [0.0] * 510)
    db_session.add(person)
    await db_session.flush()
    monkeypatch.setattr(settings, "SIMILARITY_THRESHOLD", 1.0)
    assert (
        await RecognitionService(db_session).find_nearest_match(sample_embedding)
        is None
    )


async def test_cooldown_cache_hit_never_touches_database(
    db_session, fake_cache, monkeypatch
):
    key = f"attendance:42:{datetime.date.today()}"
    fake_cache._store[key] = "marked"
    with statements() as queries:
        result = await AttendanceService(db_session, fake_cache).mark_attendance(
            42, 0.9
        )
    assert result == (None, False)
    assert queries == []


async def test_partial_face_index_finds_active_match_among_inactive_neighbors(
    db_session, sample_embedding
):
    from sqlalchemy import text

    from src.services.recognition import RecognitionService

    db_session.add_all(
        [
            Person(name=f"Inactive {i}", embedding=sample_embedding, is_active=False)
            for i in range(120)
        ]
    )
    active = Person(name="Active Match", embedding=[0.8, 0.6] + [0.0] * 510)
    db_session.add(active)
    await db_session.flush()
    await db_session.execute(text("SET LOCAL enable_seqscan = off"))
    match = await RecognitionService(db_session).find_nearest_match(sample_embedding)
    assert match is not None and match[0].id == active.id
    plan = await db_session.execute(
        text(
            "EXPLAIN SELECT id FROM persons WHERE is_active IS true ORDER BY embedding <=> CAST(:embedding AS vector) LIMIT 1"
        ),
        {"embedding": str(sample_embedding)},
    )
    assert "ix_persons_embedding_cosine" in "\n".join(plan.scalars())


async def test_confidence_reports_cosine_similarity_not_distance(
    client, db_session, sample_embedding
):
    db_session.add(Person(name="Angled Face", embedding=[0.8, 0.6] + [0.0] * 510))
    await db_session.flush()
    r = await client.post(
        "/attendance/identify", json={"embedding": sample_embedding, "camera_id": "cam"}
    )
    assert r.json()["status"] == "success"
    history = (await client.get("/attendance/history")).json()
    assert history[0]["confidence_score"] == pytest.approx(0.8, abs=1e-6)


async def test_nearest_of_multiple_active_faces_wins(db_session, sample_embedding):
    from src.services.recognition import RecognitionService

    db_session.add_all(
        [
            Person(name="Further", embedding=[0.6, 0.8] + [0.0] * 510),
            Person(name="Nearest", embedding=sample_embedding),
        ]
    )
    await db_session.flush()
    match = await RecognitionService(db_session).find_nearest_match(sample_embedding)
    assert match and match[0].name == "Nearest" and match[1] == pytest.approx(0)


async def test_new_calendar_day_is_not_suppressed_by_previous_days_cache(
    db_session, fake_cache, sample_embedding, monkeypatch
):
    from types import SimpleNamespace

    from src.services import attendance as service

    person = Person(name="Daily Person", embedding=sample_embedding)
    db_session.add(person)
    await db_session.flush()

    class Day(datetime.date):
        current = datetime.date(2026, 1, 1)

        @classmethod
        def today(cls):
            return cls.current

    monkeypatch.setattr(service, "datetime", SimpleNamespace(date=Day))
    assert (
        await AttendanceService(db_session, fake_cache).mark_attendance(person.id, 0.9)
    )[1]
    Day.current = datetime.date(2026, 1, 2)
    assert (
        await AttendanceService(db_session, fake_cache).mark_attendance(person.id, 0.9)
    )[1]
    assert len(fake_cache._store) == 2


async def test_history_ties_have_stable_newest_id_order(
    client, db_session, sample_embedding
):
    person = Person(name="History", embedding=sample_embedding)
    db_session.add(person)
    await db_session.flush()
    timestamp = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    records = [
        Attendance(
            person_id=person.id, date=datetime.date(2026, 1, i), created_at=timestamp
        )
        for i in range(1, 5)
    ]
    db_session.add_all(records)
    await db_session.flush()
    from sqlalchemy import text

    # Exercise an explicit sort, not incidental ordering from a backwards
    # composite-index scan (which can hide a missing tie-breaker).
    await db_session.execute(text("SET LOCAL enable_indexscan = off"))
    response = await client.get("/attendance/history")
    assert [r["id"] for r in response.json()] == sorted(
        [r.id for r in records], reverse=True
    )


async def test_cache_write_uses_twelve_hour_expiry(committed_person):
    cache = AsyncMock()
    cache.get.return_value = None
    async with AsyncSessionLocal() as db:
        await AttendanceService(db, cache).mark_attendance(committed_person, 0.9)
    key, ttl, value = cache.setex.await_args.args
    assert key == f"attendance:{committed_person}:{datetime.date.today()}"
    assert ttl == 12 * 60 * 60 and value == "marked"


async def test_recognition_is_one_query_without_loading_face_template(
    db_session, sample_embedding
):
    from src.services.recognition import RecognitionService

    person = Person(name="Query Budget", embedding=sample_embedding)
    db_session.add(person)
    await db_session.flush()
    with statements() as queries:
        match = await RecognitionService(db_session).find_nearest_match(
            sample_embedding
        )
    assert match is not None
    assert len(queries) == 1
    # The vector distance expression is required, the raw vector column is not.
    assert "persons.embedding," not in queries[0]


async def test_cache_outage_backoff_does_not_flood_logs(
    db_session, sample_embedding, caplog
):
    from src.redis_config import CircuitBreakerCache

    person = Person(name="Outage Test", embedding=sample_embedding)
    db_session.add(person)
    await db_session.flush()
    backend = AsyncMock()
    backend.get.side_effect = TimeoutError("network timeout")
    service = AttendanceService(db_session, CircuitBreakerCache(backend))
    assert (await service.mark_attendance(person.id, 0.9))[1]
    assert not (await service.mark_attendance(person.id, 0.9))[1]
    backend.get.assert_awaited_once()
    backend.setex.assert_not_awaited()
    messages = [
        record for record in caplog.records if record.name == "face_attendance_app"
    ]
    assert len(messages) == 1
