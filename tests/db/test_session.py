"""The engine and session factory are process-wide singletons."""

from __future__ import annotations

import pytest

from fairline.db import session as mod


def test_get_engine_requires_a_url(monkeypatch):
    monkeypatch.setattr(mod, "_engine", None)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(RuntimeError):
        mod.get_engine()


def test_get_engine_is_built_once(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.setattr(mod, "_engine", None)

    first = mod.get_engine()
    second = mod.get_engine()

    # Every request handler calls this. A second engine means a second pool,
    # and the in-memory SQLite used by tests would be a different database.
    assert first is second
