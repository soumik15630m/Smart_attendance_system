"""Cache protocol and lifecycle tests with HTTP wire responses and failures."""

import asyncio
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from src import redis_config as rc


@pytest.fixture(autouse=True)
def reset_cache(monkeypatch):
    monkeypatch.setattr(rc, "_cache_client", None)
    monkeypatch.setattr(rc, "_cache_lock", asyncio.Lock())
    monkeypatch.setattr(rc, "_local_redis_start_lock", asyncio.Lock())
    monkeypatch.setattr(rc, "_local_redis_start_attempted", False)


async def rest_cache(payload=None, status=200):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(status, json=payload)

    cache = rc.UpstashRestCache("https://cache.test/", "not-a-real-token")
    await cache.client.aclose()
    cache.client = httpx.AsyncClient(
        base_url="https://cache.test", transport=httpx.MockTransport(respond)
    )
    return cache, requests


async def test_rest_protocol_sends_commands_as_json_not_url_paths():
    cache, requests = await rest_cache({"result": "hello"})
    assert await cache.get("key /?&") == "hello"
    await cache.setex("key /?&", 43200, "marked")
    assert requests[0].url.path == "/"
    assert requests[0].content == b'["GET","key /?&"]'
    assert requests[1].content == b'["SETEX","key /?&","43200","marked"]'
    await cache.close()
    assert cache.client.is_closed


@pytest.mark.parametrize(
    "payload,expected",
    [({"result": None}, None), ({"result": 7}, "7"), ([], None), ({}, None)],
)
async def test_rest_missing_or_numeric_result(payload, expected):
    cache, _ = await rest_cache(payload)
    try:
        assert await cache.get("k") == expected
    finally:
        await cache.close()


@pytest.mark.parametrize(
    "payload,status,error",
    [
        ({"error": "ERR bad command"}, 200, RuntimeError),
        ({"result": None}, 503, httpx.HTTPStatusError),
    ],
)
async def test_rest_errors_do_not_become_cached_values(payload, status, error):
    cache, _ = await rest_cache(payload, status)
    try:
        with pytest.raises(error):
            await cache.get("k")
    finally:
        await cache.close()


@pytest.mark.parametrize(
    "reply,ok", [("PONG", True), ("pong", True), ("not-pong", False), (None, False)]
)
async def test_rest_ping_requires_pong(reply, ok):
    cache, requests = await rest_cache({"result": reply})
    try:
        if ok:
            await cache.ping()
        else:
            with pytest.raises(RuntimeError, match="ping"):
                await cache.ping()
        assert requests[0].content == b'["PING"]'
    finally:
        await cache.close()


@pytest.mark.parametrize("async_close", [True, False])
async def test_tcp_adapter_returns_values_and_closes(async_close):
    redis = Mock()
    redis.get = AsyncMock(return_value="marked")
    redis.setex = AsyncMock()
    redis.close = AsyncMock() if async_close else Mock(return_value=None)
    cache = rc.RedisTcpCache(redis)
    assert await cache.get("k") == "marked"
    await cache.setex("k", 12, "marked")
    redis.setex.assert_awaited_once_with("k", 12, "marked")
    await cache.close()
    redis.close.assert_called_once()


@pytest.mark.parametrize("url", ["redis://localhost:6379/1", ""])
@pytest.mark.parametrize("fail", [True, False])
async def test_tcp_build_probes_and_releases_failed_connection(monkeypatch, url, fail):
    redis = Mock()
    redis.ping = AsyncMock(side_effect=ConnectionError("offline") if fail else None)
    redis.close = AsyncMock()
    factory = Mock(return_value=redis)
    factory.from_url = Mock(return_value=redis)
    monkeypatch.setattr(rc, "Redis", factory)
    monkeypatch.setattr(rc, "REDIS_URL", url)
    if fail:
        with pytest.raises(ConnectionError):
            await rc._build_redis_cache()
        redis.close.assert_awaited_once()
    else:
        cache = await rc._build_redis_cache()
        assert cache.client is redis
    kwargs = factory.from_url.call_args.kwargs if url else factory.call_args.kwargs
    assert kwargs["socket_timeout"] <= 0.5 and kwargs["socket_connect_timeout"] <= 0.5


async def test_readiness_retries_transient_connection_failure(monkeypatch):
    cache = Mock(close=AsyncMock())
    build = AsyncMock(side_effect=[ConnectionError(), cache])
    monkeypatch.setattr(rc, "_build_redis_cache", build)
    monkeypatch.setattr(rc.asyncio, "sleep", AsyncMock())
    assert await rc._wait_for_redis_ready(1.0)
    cache.close.assert_awaited_once()


async def test_readiness_stops_at_deadline(monkeypatch):
    loop = Mock()
    loop.time = Mock(side_effect=[0.0, 0.1, 2.0])
    monkeypatch.setattr(rc.asyncio, "get_running_loop", lambda: loop)
    monkeypatch.setattr(
        rc, "_build_redis_cache", AsyncMock(side_effect=ConnectionError())
    )
    monkeypatch.setattr(rc.asyncio, "sleep", AsyncMock())
    assert not await rc._wait_for_redis_ready(0.1)


@pytest.mark.parametrize(
    "enabled,local,message", [(False, True, "disabled"), (True, False, "not local")]
)
async def test_autostart_does_not_spawn_for_disabled_or_remote(
    monkeypatch, enabled, local, message
):
    monkeypatch.setattr(rc, "AUTO_START_LOCAL_REDIS", enabled)
    monkeypatch.setattr(rc, "_is_local_redis_target", lambda: local)
    spawn = Mock()
    monkeypatch.setattr(rc, "_spawn_detached", spawn)
    with pytest.raises(RuntimeError, match=message):
        await rc._start_local_redis_if_needed(ConnectionError())
    spawn.assert_not_called()


@pytest.mark.parametrize(
    "commands,readiness,spawn_error,ok",
    [
        ([], False, False, False),
        ([(["redis"], "/tmp")], True, False, True),
        ([(["redis"], None)], False, False, False),
        ([(["redis"], None)], False, True, False),
    ],
)
async def test_autostart_reports_failure_or_success(
    monkeypatch, commands, readiness, spawn_error, ok
):
    monkeypatch.setattr(rc, "AUTO_START_LOCAL_REDIS", True)
    monkeypatch.setattr(rc, "_is_local_redis_target", lambda: True)
    monkeypatch.setattr(rc, "_parse_custom_start_command", lambda: None)
    monkeypatch.setattr(rc, "_default_start_commands", lambda: commands)
    monkeypatch.setattr(
        rc,
        "_spawn_detached",
        Mock(side_effect=OSError("not found") if spawn_error else None),
    )
    monkeypatch.setattr(rc, "_wait_for_redis_ready", AsyncMock(return_value=readiness))
    if ok:
        await rc._start_local_redis_if_needed(ConnectionError())
    else:
        with pytest.raises(RuntimeError):
            await rc._start_local_redis_if_needed(ConnectionError())


async def test_autostart_custom_command_is_first_and_not_repeated(monkeypatch):
    monkeypatch.setattr(rc, "AUTO_START_LOCAL_REDIS", True)
    monkeypatch.setattr(rc, "_is_local_redis_target", lambda: True)
    monkeypatch.setattr(rc, "_parse_custom_start_command", lambda: ["custom-redis"])
    monkeypatch.setattr(rc, "_default_start_commands", lambda: [(["fallback"], None)])
    spawn = Mock()
    monkeypatch.setattr(rc, "_spawn_detached", spawn)
    monkeypatch.setattr(rc, "_wait_for_redis_ready", AsyncMock(return_value=True))
    await rc._start_local_redis_if_needed(ConnectionError())
    await rc._start_local_redis_if_needed(ConnectionError())
    spawn.assert_called_once_with(["custom-redis"], rc.PROJECT_ROOT)


@pytest.mark.parametrize(
    "backend,credentials,rest_failure,tcp_failure",
    [
        ("auto", True, False, False),
        ("auto", True, True, False),
        ("upstash_rest", False, False, False),
        ("redis", False, False, True),
        ("typo", False, False, False),
    ],
)
async def test_backend_selection_and_fallback(
    monkeypatch, backend, credentials, rest_failure, tcp_failure
):
    monkeypatch.setattr(rc, "CACHE_BACKEND", backend)
    monkeypatch.setattr(
        rc, "UPSTASH_REDIS_REST_URL", "https://cache.test" if credentials else ""
    )
    monkeypatch.setattr(rc, "UPSTASH_REDIS_REST_TOKEN", "test" if credentials else "")
    rest = Mock(
        ping=AsyncMock(
            side_effect=RuntimeError("rest offline") if rest_failure else None
        ),
        close=AsyncMock(),
    )
    monkeypatch.setattr(rc, "UpstashRestCache", Mock(return_value=rest))
    tcp = Mock()
    build = AsyncMock(
        side_effect=[ConnectionError(), tcp] if tcp_failure else None, return_value=tcp
    )
    monkeypatch.setattr(rc, "_build_redis_cache", build)
    start = AsyncMock()
    monkeypatch.setattr(rc, "_start_local_redis_if_needed", start)
    result = await rc._build_cache_client()
    assert isinstance(result, rc.CircuitBreakerCache)
    assert result.backend is (rest if credentials and not rest_failure else tcp)
    if rest_failure:
        rest.close.assert_awaited_once()
    assert start.await_count == int(tcp_failure)


async def test_concurrent_initialization_builds_once_and_shutdown_releases(monkeypatch):
    cache = Mock(close=AsyncMock())

    async def build():
        await asyncio.sleep(0)
        return cache

    build_mock = AsyncMock(side_effect=build)
    monkeypatch.setattr(rc, "_build_cache_client", build_mock)
    assert all(
        result is cache
        for result in await asyncio.gather(*(rc.get_cache_client() for _ in range(20)))
    )
    build_mock.assert_awaited_once()
    await rc.init_cache()
    iterator = rc.get_redis()
    assert await anext(iterator) is cache
    await iterator.aclose()
    await rc.shutdown_cache()
    await rc.shutdown_cache()
    cache.close.assert_awaited_once()
    assert rc._cache_client is None


@pytest.mark.parametrize("windows", [True, False])
def test_detached_spawn_uses_no_shell_and_disconnected_stdio(monkeypatch, windows):
    popen = Mock()
    monkeypatch.setattr(rc.subprocess, "Popen", popen)
    # Patch just this module's OS facade rather than global os.name (pathlib).
    monkeypatch.setattr(
        rc, "os", __import__("types").SimpleNamespace(name="nt" if windows else "posix")
    )
    rc._spawn_detached(["redis-server", "--port", "6379"], "/tmp")
    assert popen.call_args.args[0] == ["redis-server", "--port", "6379"]
    assert popen.call_args.kwargs["stdin"] == rc.subprocess.DEVNULL
    assert "shell" not in popen.call_args.kwargs
    assert ("creationflags" in popen.call_args.kwargs) == windows


async def test_cache_circuit_skips_repeated_timeouts_then_recovers(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(rc.time, "monotonic", lambda: clock[0])
    backend = Mock(
        get=AsyncMock(side_effect=[TimeoutError("slow"), "marked"]),
        setex=AsyncMock(),
        close=AsyncMock(),
    )
    cache = rc.CircuitBreakerCache(backend)
    with pytest.raises(TimeoutError):
        await cache.get("k")
    with pytest.raises(ConnectionError):
        await cache.get("k")
    with pytest.raises(ConnectionError):
        await cache.setex("k", 20, "marked")
    assert backend.get.await_count == 1 and backend.setex.await_count == 0
    clock[0] = 106.0
    assert await cache.get("k") == "marked"
    await cache.setex("k", 20, "marked")
    backend.setex.assert_awaited_once()
    await cache.close()
    backend.close.assert_awaited_once()


async def test_cache_reference_cleared_even_if_close_fails(monkeypatch):
    monkeypatch.setattr(
        rc,
        "_cache_client",
        Mock(close=AsyncMock(side_effect=RuntimeError("cannot close"))),
    )
    with pytest.raises(RuntimeError):
        await rc.shutdown_cache()
    assert rc._cache_client is None


@pytest.mark.parametrize("system", ["Windows", "Darwin"])
def test_native_start_without_optional_platform_manager(monkeypatch, system):
    monkeypatch.setattr(rc.platform, "system", lambda: system)
    monkeypatch.setattr(
        rc.shutil,
        "which",
        lambda executable: (
            "/bin/redis-server" if executable == "redis-server" else None
        ),
    )
    commands = rc._native_start_commands()
    assert [command[0] for command, cwd in commands] == ["redis-server"]


@pytest.mark.parametrize("failure", [False, True])
async def test_sync_compatible_redis_client_build(monkeypatch, failure):
    redis = Mock(
        ping=Mock(
            side_effect=ConnectionError("offline") if failure else None,
            return_value=True,
        ),
        close=Mock(return_value=None),
    )
    factory = Mock(return_value=redis)
    factory.from_url = Mock(return_value=redis)
    monkeypatch.setattr(rc, "Redis", factory)
    if failure:
        with pytest.raises(ConnectionError):
            await rc._build_redis_cache()
        redis.close.assert_called_once()
    else:
        assert (await rc._build_redis_cache()).client is redis
