import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.pool import QueuePool

from src.config import settings
from src.database import engine, get_db


def test_engine_pool_size_matches_settings():
    assert isinstance(engine.pool, QueuePool)
    assert engine.pool.size() == settings.DB_POOL_SIZE


def test_engine_echo_matches_sql_echo_setting():
    assert engine.echo == settings.SQL_ECHO


@pytest.mark.asyncio
async def test_get_db_yields_an_async_session():
    gen = get_db()
    session = await gen.__anext__()
    try:
        assert isinstance(session, AsyncSession)
    finally:
        await gen.aclose()


@pytest.mark.asyncio
async def test_get_db_yields_exactly_one_session_per_call():
    gen = get_db()
    await gen.__anext__()
    with pytest.raises(StopAsyncIteration):
        await gen.__anext__()
    await gen.aclose()
