"""Stripe webhook verification, pro-flag writes and dedup.

The handler is the only thing that flips is_pro, so both directions matter: a
created event must grant and a deleted event must revoke, and reading only the
grant path would not notice the two converging. The rejection paths are here for
the same reason, a misconfigured secret or a forged signature has to fail loudly
rather than return 200, because a 200 tells Stripe never to retry.

Events are signed and go through Stripe's own verification. Stubbing that with a
dict once hid that the real one returns an Event with no .get(), so every event
Stripe sent would have been a 500.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import fairline.api.main  # noqa: F401 -- defines get_graph before routes import
from fairline.api import routes
from fairline.db.models import Base, User


SECRET = "whsec_test"


class _FakeRequest:
    def __init__(self, body: bytes = b"{}"):
        self._body = body

    async def body(self) -> bytes:
        return self._body


class _FakeSession:
    def __init__(self, state):
        self._state = state

    async def __aenter__(self):
        self._state["opened"] += 1
        return self

    async def __aexit__(self, *args):
        return False

    async def execute(self, *args, **kwargs):
        found = self._state["user"]

        class _Result:
            def scalar_one_or_none(self_inner):
                return found

        return _Result()

    async def commit(self):
        self._state["commits"] += 1


@pytest.fixture(autouse=True)
def clear_events():
    routes._processed_stripe_events.clear()
    yield
    routes._processed_stripe_events.clear()


@pytest.fixture
def stub_stripe_and_db(monkeypatch):
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", SECRET)
    state = {"opened": 0, "commits": 0, "user": None}

    def fake_factory():
        return lambda: _FakeSession(state)

    monkeypatch.setattr(routes, "get_session_factory", fake_factory)
    return state


def _event(event_id: str, event_type: str, customer: str | None = "cus_123", **fields):
    obj = fields if customer is None else {"customer": customer, **fields}
    return {"id": event_id, "object": "event", "type": event_type, "data": {"object": obj}}


def _sign(body: bytes, secret: str = SECRET) -> str:
    stamp = int(time.time())
    digest = hmac.new(secret.encode(), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={stamp},v1={digest}"


async def _deliver(event: dict) -> dict:
    body = json.dumps(event).encode()
    return await routes.stripe_webhook(_FakeRequest(body), stripe_signature=_sign(body))


def _pro_user(is_pro: bool) -> User:
    # is_pro's column default only applies on INSERT, so set it explicitly.
    return User(
        id="u1", email="marcus@example.com", stripe_customer_id="cus_123", is_pro=is_pro
    )


async def test_repeated_event_id_is_ignored(stub_stripe_and_db):
    state = stub_stripe_and_db
    event = _event("evt_1", "customer.subscription.created")

    first = await _deliver(event)
    assert first == {"received": True}
    assert state["opened"] == 1

    second = await _deliver(event)
    assert second == {"received": True, "duplicate": True}
    # DB session must not open again for the redelivered event.
    assert state["opened"] == 1


async def test_missing_customer_field_skips_lookup(stub_stripe_and_db):
    state = stub_stripe_and_db

    result = await _deliver(_event("evt_2", "customer.subscription.created", customer=None))
    assert result == {"received": True}
    # No customer id, so no user lookup should have happened.
    assert state["opened"] == 0


async def test_subscription_created_grants_pro(stub_stripe_and_db):
    state = stub_stripe_and_db
    state["user"] = _pro_user(is_pro=False)

    await _deliver(_event("evt_3", "customer.subscription.created"))

    assert state["user"].is_pro is True
    # Without the commit the flag change dies with the session.
    assert state["commits"] == 1


async def test_subscription_deleted_revokes_pro(stub_stripe_and_db):
    state = stub_stripe_and_db
    state["user"] = _pro_user(is_pro=True)

    await _deliver(_event("evt_4", "customer.subscription.deleted"))

    assert state["user"].is_pro is False
    assert state["commits"] == 1


async def test_unknown_user_is_not_a_failure_and_commits_nothing(stub_stripe_and_db):
    state = stub_stripe_and_db

    result = await _deliver(_event("evt_5", "customer.subscription.deleted"))

    assert result == {"received": True}
    assert state["opened"] == 1
    assert state["commits"] == 0


async def test_unrelated_event_type_touches_no_database(stub_stripe_and_db):
    state = stub_stripe_and_db
    state["user"] = _pro_user(is_pro=True)

    result = await _deliver(_event("evt_6", "invoice.payment_succeeded"))

    assert result == {"received": True}
    assert state["opened"] == 0
    # An unsubscribed event type must not move the flag in either direction.
    assert state["user"].is_pro is True


async def test_unavailable_database_asks_stripe_to_retry(
    stub_stripe_and_db, monkeypatch
):
    def no_engine():
        raise RuntimeError("database not configured")

    monkeypatch.setattr(routes, "get_session_factory", no_engine)

    with pytest.raises(HTTPException) as exc:
        await _deliver(_event("evt_7", "customer.subscription.created"))

    # 200 here would retire the event and the customer would never get pro.
    assert exc.value.status_code == 503


async def test_missing_secret_rejects_without_attempting_verification(
    stub_stripe_and_db, monkeypatch
):
    state = stub_stripe_and_db
    monkeypatch.delenv("STRIPE_WEBHOOK_SECRET", raising=False)

    def not_reached(payload, sig, secret):
        raise AssertionError("verified an event against an unset secret")

    monkeypatch.setattr(routes.stripe.Webhook, "construct_event", not_reached)

    with pytest.raises(HTTPException) as exc:
        await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")

    assert exc.value.status_code == 500
    assert state["opened"] == 0


_BODY = json.dumps(_event("evt_8", "customer.subscription.created")).encode()


@pytest.mark.parametrize(
    "body,signature",
    [
        pytest.param(b"not json", _sign(b"not json"), id="malformed-payload"),
        pytest.param(_BODY, _sign(_BODY, "someone-elses-secret"), id="forged-signature"),
        pytest.param(_BODY, None, id="no-signature"),
    ],
)
async def test_unverifiable_event_never_reaches_the_database(stub_stripe_and_db, body, signature):
    state = stub_stripe_and_db
    state["user"] = _pro_user(is_pro=False)

    with pytest.raises(HTTPException) as exc:
        await routes.stripe_webhook(_FakeRequest(body), stripe_signature=signature)

    assert exc.value.status_code == 400
    assert state["opened"] == 0
    assert state["user"].is_pro is False


async def test_event_without_an_id_is_replayed_rather_than_deduplicated(stub_stripe_and_db):
    state = stub_stripe_and_db
    state["user"] = _pro_user(is_pro=False)
    no_id = _event("", "customer.subscription.created")
    del no_id["id"]

    first = await _deliver(no_id)
    second = await _deliver(no_id)

    # Dedup is keyed on the event id, so an id-less event has nothing to key on
    # and runs twice. Harmless here because the write is idempotent, but the
    # guarantee is narrower than "every event is processed once".
    assert first == second == {"received": True}
    assert state["commits"] == 2
    # The guard exists to keep the set to real ids; the response is identical
    # either way, so this is the only thing that can observe it.
    assert None not in routes._processed_stripe_events


@pytest.fixture
async def users(monkeypatch):
    """A real database holding one user who has never paid."""
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", SECRET)
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        session.add(User(id="u1", email="marcus@example.com"))
        await session.commit()
    monkeypatch.setattr(routes, "get_session_factory", lambda: factory)
    yield factory
    await engine.dispose()


async def _user(factory) -> User:
    async with factory() as session:
        return await session.get(User, "u1")


async def test_paying_links_the_customer_and_cancelling_finds_them_again(users):
    # Stripe promises no order, and here the subscription beats the checkout
    await _deliver(_event("evt_1", "customer.subscription.created"))
    assert (await _user(users)).is_pro is False

    await _deliver(
        _event("evt_2", "checkout.session.completed", mode="subscription", client_reference_id="u1")
    )
    user = await _user(users)
    assert (user.stripe_customer_id, user.is_pro) == ("cus_123", True)

    await _deliver(_event("evt_3", "customer.subscription.deleted"))
    assert (await _user(users)).is_pro is False


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"mode": "payment", "client_reference_id": "u1"}, id="one-off-payment"),
        pytest.param({"mode": "subscription", "client_reference_id": None}, id="link-without-a-user"),
        pytest.param({"mode": "subscription", "client_reference_id": "nobody"}, id="unknown-user"),
    ],
)
async def test_a_checkout_that_names_no_subscriber_changes_nobody(users, fields):
    assert await _deliver(_event("evt_1", "checkout.session.completed", **fields)) == {"received": True}

    user = await _user(users)
    assert (user.stripe_customer_id, user.is_pro) == (None, False)
