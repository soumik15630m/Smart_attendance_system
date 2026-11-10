import pytest


def _reload_config():
    import runpy

    return runpy.run_path("src/config.py", run_name="config_test")


def test_cors_wildcard_when_debug_and_no_origins(monkeypatch):
    from src.config import Settings

    s = Settings(DEBUG=True, ALLOWED_ORIGINS="")
    assert s.cors_origins == ["*"]


def test_cors_parses_comma_separated_origins():
    from src.config import Settings

    s = Settings(ALLOWED_ORIGINS="http://a.com, http://b.com")
    assert s.cors_origins == ["http://a.com", "http://b.com"]


def test_raises_when_debug_false_and_api_key_missing(monkeypatch):
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv("API_KEY", "")
    with pytest.raises(RuntimeError, match="API_KEY"):
        _reload_config()


def test_production_uses_api_key_without_unused_secret(monkeypatch):
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv("API_KEY", "some-key")
    monkeypatch.delenv("SECRET_KEY", raising=False)
    _reload_config()


def test_no_raise_when_debug_true_regardless_of_keys(monkeypatch):
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("API_KEY", "")
    _reload_config()  # should not raise


@pytest.mark.parametrize(
    "debug,origins,expected",
    [
        (True, "*", ["*"]),
        (False, "https://attendance.example", ["https://attendance.example"]),
    ],
)
def test_cors_mode_contract(debug, origins, expected):
    from src.config import Settings

    assert Settings(DEBUG=debug, ALLOWED_ORIGINS=origins).cors_origins == expected


def test_explicit_wildcard_cors_is_rejected_in_production():
    from src.config import Settings

    with pytest.raises(ValueError, match="Wildcard"):
        _ = Settings(
            DEBUG=False, ALLOWED_ORIGINS="https://attendance.example, *"
        ).cors_origins
