"""API key authentication: header parsing, hash lookup, and demo fallback."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline.api.auth import authenticate, issue_api_key
from fairline.db.models import Base


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


async def test_valid_key_returns_principal(session_factory):
    user_id, key = await issue_api_key("alice@example.com", session_factory)
    assert key.startswith("fl_")

    principal = await authenticate(f"Bearer {key}", session_factory)
    assert principal.user_id == user_id
    assert principal.is_pro is False


async def test_missing_header_is_401(session_factory):
    with pytest.raises(HTTPException) as exc:
        await authenticate(None, session_factory)
    assert exc.value.status_code == 401


async def test_malformed_header_is_401(session_factory):
    with pytest.raises(HTTPException) as exc:
        await authenticate("Basic dXNlcjpwYXNz", session_factory)
    assert exc.value.status_code == 401


async def test_unknown_key_is_401(session_factory):
    with pytest.raises(HTTPException) as exc:
        await authenticate("Bearer fl_not-a-real-key", session_factory)
    assert exc.value.status_code == 401


async def test_no_database_falls_back_to_demo_principal():
    principal = await authenticate(None, None)
    assert principal.user_id == "demo"


async def test_reissue_rotates_key(session_factory):
    user_id, old_key = await issue_api_key("alice@example.com", session_factory)
    same_id, new_key = await issue_api_key("alice@example.com", session_factory)

    assert same_id == user_id
    assert new_key != old_key
    with pytest.raises(HTTPException):
        await authenticate(f"Bearer {old_key}", session_factory)
    principal = await authenticate(f"Bearer {new_key}", session_factory)
    assert principal.user_id == user_id


async def test_require_user_resolves_through_the_session_factory(monkeypatch, session_factory):
    from fairline.api.auth import require_user

    user_id, key = await issue_api_key("alice@example.com", session_factory)
    monkeypatch.setattr("fairline.db.session.get_session_factory", lambda: session_factory)

    # require_user is the FastAPI dependency wrapper round authenticate: it
    # exists only to find the factory, and nothing was calling it.
    principal = await require_user(authorization=f"Bearer {key}")

    assert principal.user_id == user_id


async def test_require_user_without_a_database_still_authenticates_the_demo(monkeypatch):
    from fairline.api.auth import require_user

    def no_engine():
        raise RuntimeError("DATABASE_URL is not set")

    monkeypatch.setattr("fairline.db.session.get_session_factory", no_engine)

    # A deployment with no database still serves the recorded demo, so the
    # dependency has to degrade to factory=None rather than 500 on every
    # request that carries a header.
    principal = await require_user(authorization=None)

    assert principal is not None
