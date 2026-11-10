"""Exercise startup, cleanup, request isolation and the real ASGI lifespan."""

import asyncio
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from httpx import ASGITransport, AsyncClient

from src import main
from src.database import get_db


@pytest.mark.parametrize(
    "migration_fails,db_fails,cache_fails",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ],
)
async def test_startup_and_cleanup_run_even_on_partial_failure(
    monkeypatch, migration_fails, db_fails, cache_fails
):
    upgrade = Mock(
        side_effect=RuntimeError("bad migration") if migration_fails else None
    )
    monkeypatch.setattr(main.command, "upgrade", upgrade)
    conn = AsyncMock()
    conn.execute.side_effect = ConnectionError("db offline") if db_fails else None
    context = AsyncMock()
    context.__aenter__.return_value = conn
    engine = Mock(begin=Mock(return_value=context), dispose=AsyncMock())
    monkeypatch.setattr(main, "engine", engine)
    init = AsyncMock(side_effect=RuntimeError("cache offline") if cache_fails else None)
    close = AsyncMock()
    monkeypatch.setattr(main, "init_cache", init)
    monkeypatch.setattr(main, "shutdown_cache", close)
    if cache_fails:
        with pytest.raises(RuntimeError, match="cache offline"):
            async with main.lifespan(main.app):
                pytest.fail("Startup should fail")
    else:
        async with main.lifespan(main.app):
            init.assert_awaited_once()
            engine.dispose.assert_not_awaited()
    upgrade.assert_called_once()
    close.assert_awaited_once()
    engine.dispose.assert_awaited_once()


async def test_database_disposed_when_cache_shutdown_fails(monkeypatch):
    monkeypatch.setattr(main.command, "upgrade", Mock())
    engine = Mock(begin=Mock(return_value=AsyncMock()), dispose=AsyncMock())
    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(main, "init_cache", AsyncMock())
    monkeypatch.setattr(
        main, "shutdown_cache", AsyncMock(side_effect=RuntimeError("close failed"))
    )
    with pytest.raises(RuntimeError, match="close failed"):
        async with main.lifespan(main.app):
            pass
    engine.dispose.assert_awaited_once()


async def test_migrations_do_not_block_the_event_loop(monkeypatch):
    import threading

    started = threading.Event()
    release = threading.Event()

    completed = []

    def migrate(*args):
        started.set()
        assert release.wait(2), "Event loop did not continue during migration"
        completed.append(True)

    monkeypatch.setattr(main.command, "upgrade", migrate)
    monkeypatch.setattr(
        main, "engine", Mock(begin=Mock(return_value=AsyncMock()), dispose=AsyncMock())
    )
    monkeypatch.setattr(main, "init_cache", AsyncMock())
    monkeypatch.setattr(main, "shutdown_cache", AsyncMock())

    async def unblock():
        while not started.is_set():
            await asyncio.sleep(0.001)
        release.set()

    task = asyncio.create_task(unblock())
    async with main.lifespan(main.app):
        pass
    await task
    assert completed == [True]


async def test_get_db_rolls_back_uncommitted_work_and_releases_connection(
    prepare_database, sample_embedding
):
    from sqlalchemy import select

    from src.database import AsyncSessionLocal
    from src.models.person import Person

    iterator = get_db()
    db = await anext(iterator)
    db.add(
        Person(
            name="Uncommitted",
            employee_id="should-rollback",
            embedding=sample_embedding,
        )
    )
    await db.flush()
    await iterator.aclose()
    async with AsyncSessionLocal() as check:
        assert (
            await check.execute(
                select(Person).where(Person.employee_id == "should-rollback")
            )
        ).scalar_one_or_none() is None


@pytest.mark.parametrize(
    "local,expected_host", [(True, "127.0.0.1"), (False, "0.0.0.0")]
)
def test_entrypoint_respects_binding(monkeypatch, local, expected_host):
    import uvicorn

    monkeypatch.setattr(main.settings, "LOCAL_ONLY", local)
    monkeypatch.setattr(main.settings, "HOST", "0.0.0.0")
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    main.start()
    assert run.call_args.kwargs["host"] == expected_host


async def test_forwarded_header_cannot_bypass_local_access(monkeypatch):
    monkeypatch.setattr(main.settings, "LOCAL_ONLY", True)
    async with AsyncClient(
        transport=ASGITransport(app=main.app, client=("203.0.113.8", 123)),
        base_url="http://test",
    ) as c:
        r = await c.get("/ui", headers={"X-Forwarded-For": "127.0.0.1"})
    assert r.status_code == 403


async def test_missing_peer_is_denied_for_local_requests(monkeypatch):
    monkeypatch.setattr(main.settings, "LOCAL_ONLY", True)
    async with AsyncClient(
        transport=ASGITransport(app=main.app, client=cast(tuple[str, int], None)),
        base_url="http://test",
    ) as c:
        r = await c.get("/")
    assert r.status_code == 403
