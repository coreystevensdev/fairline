"""Stripe webhook verification, pro-flag writes and dedup.

The handler is the only thing that flips is_pro, so both directions matter: a
created event must grant and a deleted event must revoke, and reading only the
grant path would not notice the two converging. The rejection paths are here for
the same reason, a misconfigured secret or a forged signature has to fail loudly
rather than return 200, because a 200 tells Stripe never to retry.

These call the handler directly with stripe verification and the DB session
factory stubbed out.
"""

from __future__ import annotations

import pytest
import stripe
from fastapi import HTTPException

import fairline.api.main  # noqa: F401 -- defines get_graph before routes import
from fairline.api import routes
from fairline.db.models import User


class _FakeRequest:
    async def body(self) -> bytes:
        return b"{}"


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
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", "whsec_test")
    state = {"opened": 0, "commits": 0, "user": None}

    def fake_factory():
        return lambda: _FakeSession(state)

    monkeypatch.setattr(routes, "get_session_factory", fake_factory)
    return state


def _event(event_id: str, event_type: str, customer: str | None = "cus_123"):
    obj = {} if customer is None else {"customer": customer}
    return {"id": event_id, "type": event_type, "data": {"object": obj}}


def _deliver(monkeypatch, event):
    monkeypatch.setattr(
        routes.stripe.Webhook, "construct_event", lambda payload, sig, secret: event
    )


def _pro_user(is_pro: bool) -> User:
    # is_pro's column default only applies on INSERT, so set it explicitly.
    return User(
        id="u1", email="marcus@example.com", stripe_customer_id="cus_123", is_pro=is_pro
    )


async def test_repeated_event_id_is_ignored(stub_stripe_and_db, monkeypatch):
    state = stub_stripe_and_db
    _deliver(monkeypatch, _event("evt_1", "customer.subscription.created"))

    first = await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")
    assert first == {"received": True}
    assert state["opened"] == 1

    second = await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")
    assert second == {"received": True, "duplicate": True}
    # DB session must not open again for the redelivered event.
    assert state["opened"] == 1


async def test_missing_customer_field_skips_lookup(stub_stripe_and_db, monkeypatch):
    state = stub_stripe_and_db
    _deliver(
        monkeypatch, _event("evt_2", "customer.subscription.created", customer=None)
    )

    result = await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")
    assert result == {"received": True}
    # No customer id, so no user lookup should have happened.
    assert state["opened"] == 0


async def test_subscription_created_grants_pro(stub_stripe_and_db, monkeypatch):
    state = stub_stripe_and_db
    state["user"] = _pro_user(is_pro=False)
    _deliver(monkeypatch, _event("evt_3", "customer.subscription.created"))

    await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")

    assert state["user"].is_pro is True
    # Without the commit the flag change dies with the session.
    assert state["commits"] == 1


async def test_subscription_deleted_revokes_pro(stub_stripe_and_db, monkeypatch):
    state = stub_stripe_and_db
    state["user"] = _pro_user(is_pro=True)
    _deliver(monkeypatch, _event("evt_4", "customer.subscription.deleted"))

    await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")

    assert state["user"].is_pro is False
    assert state["commits"] == 1


async def test_unknown_user_is_not_a_failure_and_commits_nothing(
    stub_stripe_and_db, monkeypatch
):
    state = stub_stripe_and_db
    _deliver(monkeypatch, _event("evt_5", "customer.subscription.deleted"))

    result = await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")

    assert result == {"received": True}
    assert state["opened"] == 1
    assert state["commits"] == 0


async def test_unrelated_event_type_touches_no_database(
    stub_stripe_and_db, monkeypatch
):
    state = stub_stripe_and_db
    state["user"] = _pro_user(is_pro=True)
    _deliver(monkeypatch, _event("evt_6", "invoice.payment_succeeded"))

    result = await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")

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
    _deliver(monkeypatch, _event("evt_7", "customer.subscription.created"))

    with pytest.raises(HTTPException) as exc:
        await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")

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


@pytest.mark.parametrize(
    "err",
    [
        pytest.param(ValueError("not json"), id="malformed-payload"),
        pytest.param(
            stripe.error.SignatureVerificationError("bad sig", "t=1,v1=deadbeef"),
            id="forged-signature",
        ),
    ],
)
async def test_unverifiable_event_never_reaches_the_database(
    stub_stripe_and_db, monkeypatch, err
):
    state = stub_stripe_and_db
    state["user"] = _pro_user(is_pro=False)

    def reject(payload, sig, secret):
        raise err

    monkeypatch.setattr(routes.stripe.Webhook, "construct_event", reject)

    with pytest.raises(HTTPException) as exc:
        await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")

    assert exc.value.status_code == 400
    assert state["opened"] == 0
    assert state["user"].is_pro is False


async def test_event_without_an_id_is_replayed_rather_than_deduplicated(
    stub_stripe_and_db, monkeypatch
):
    state = stub_stripe_and_db
    state["user"] = _pro_user(is_pro=False)
    no_id = {
        "type": "customer.subscription.created",
        "data": {"object": {"customer": "cus_123"}},
    }
    _deliver(monkeypatch, no_id)

    first = await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")
    second = await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")

    # Dedup is keyed on the event id, so an id-less event has nothing to key on
    # and runs twice. Harmless here because the write is idempotent, but the
    # guarantee is narrower than "every event is processed once".
    assert first == second == {"received": True}
    assert state["commits"] == 2
    # The guard exists to keep the set to real ids; the response is identical
    # either way, so this is the only thing that can observe it.
    assert None not in routes._processed_stripe_events
