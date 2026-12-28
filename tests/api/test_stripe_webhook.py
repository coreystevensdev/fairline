"""Stripe webhook verification, pro-flag writes and dedup.

The handler is the only thing that flips is_pro. Stripe sends events in any
order and sometimes twice, and the payer picks the user id in the payment link,
so each of those has a test that ends on who has pro. The rejection paths are
here because a 200 tells Stripe never to retry, so a misconfigured secret or a
forged signature has to fail loudly.

Events are signed and go through Stripe's own verification. Stubbing that with a
dict once hid that the real one returns an Event with no .get(), so every event
Stripe sent would have been a 500.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from itertools import count

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import fairline.api.main  # noqa: F401 -- defines get_graph before routes import
from fairline.api import routes
from fairline.db.models import Base, User


SECRET = "whsec_test"
_serial = count(1)


class _FakeRequest:
    def __init__(self, body: bytes = b"{}"):
        self._body = body

    async def body(self) -> bytes:
        return self._body


@pytest.fixture(autouse=True)
def clear_events():
    routes._processed_stripe_events.clear()
    yield
    routes._processed_stripe_events.clear()


@pytest.fixture
async def users(monkeypatch):
    """A real database holding two users who have never paid."""
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", SECRET)
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        session.add(User(id="u1", email="marcus@example.com"))
        session.add(User(id="u2", email="dana@example.com"))
        await session.commit()
    monkeypatch.setattr(routes, "get_session_factory", lambda: factory)
    yield factory
    await engine.dispose()


@pytest.fixture
def no_database(monkeypatch):
    """For events that have to be turned away before a database is opened."""
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", SECRET)

    def opened():
        raise AssertionError("opened the database")

    monkeypatch.setattr(routes, "get_session_factory", opened)


def _event(event_type: str, **obj) -> dict:
    return {
        "id": f"evt_{next(_serial)}",
        "object": "event",
        "type": event_type,
        "data": {"object": obj},
    }


def _checkout(subscription="sub_1", user="u1", customer="cus_1", mode="subscription") -> dict:
    return _event(
        "checkout.session.completed",
        mode=mode,
        subscription=subscription,
        customer=customer,
        client_reference_id=user,
    )


def _subscription(kind, status, subscription="sub_1", customer="cus_1") -> dict:
    return _event(
        f"customer.subscription.{kind}", id=subscription, customer=customer, status=status
    )


def _sign(body: bytes, secret: str = SECRET) -> str:
    stamp = int(time.time())
    digest = hmac.new(secret.encode(), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={stamp},v1={digest}"


async def _deliver(event: dict) -> dict:
    body = json.dumps(event).encode()
    return await routes.stripe_webhook(_FakeRequest(body), stripe_signature=_sign(body))


async def _has_pro(factory, user_id: str = "u1") -> bool:
    async with factory() as session:
        return (await session.get(User, user_id)).is_pro


async def test_paying_grants_pro_and_cancelling_ends_it(users):
    # Stripe promises no order, and here the subscription beats the checkout
    await _deliver(_subscription("created", "active"))
    assert await _has_pro(users) is False

    await _deliver(_checkout())
    assert await _has_pro(users) is True

    await _deliver(_subscription("deleted", "canceled"))
    assert await _has_pro(users) is False


@pytest.mark.parametrize(
    "status, has_pro",
    [
        ("trialing", True),
        ("active", True),
        ("past_due", True),
        ("unpaid", False),
        ("paused", False),
        ("incomplete_expired", False),
    ],
)
async def test_pro_follows_the_subscription_status(users, status, has_pro):
    await _deliver(_checkout())

    await _deliver(_subscription("updated", status))
    assert await _has_pro(users) is has_pro

    # paying what was owed starts it again
    await _deliver(_subscription("updated", "active"))
    assert await _has_pro(users) is True


async def test_a_cancellation_that_beats_its_checkout_still_counts(users):
    await _deliver(_subscription("deleted", "canceled"))
    await _deliver(_checkout())

    assert await _has_pro(users) is False


@pytest.mark.parametrize(
    "newer, late, has_pro",
    [
        pytest.param(("deleted", "canceled"), ("created", "active"), False, id="after-the-end"),
        pytest.param(("updated", "active"), ("created", "incomplete"), True, id="after-paying"),
    ],
)
async def test_a_late_event_does_not_undo_a_newer_one(users, newer, late, has_pro):
    await _deliver(_checkout())
    await _deliver(_subscription(*newer))
    await _deliver(_subscription(*late))

    assert await _has_pro(users) is has_pro


async def test_paying_for_someone_else_cannot_take_their_pro_away(users):
    """The payer picks client_reference_id, so a checkout can name anyone."""
    await _deliver(_checkout())
    await _deliver(_checkout("sub_2", customer="cus_2"))
    await _deliver(_subscription("deleted", "canceled", "sub_2", customer="cus_2"))
    assert await _has_pro(users) is True

    await _deliver(_subscription("deleted", "canceled"))
    assert await _has_pro(users) is False


async def test_one_customer_can_pay_for_two_users(users):
    await _deliver(_checkout())
    await _deliver(_checkout("sub_2", user="u2"))
    await _deliver(_subscription("deleted", "canceled"))

    assert await _has_pro(users, "u1") is False
    assert await _has_pro(users, "u2") is True


async def test_a_redelivered_event_is_not_applied_again(users):
    active = _subscription("updated", "active")
    await _deliver(_checkout())
    await _deliver(active)
    await _deliver(_subscription("updated", "unpaid"))

    assert await _deliver(active) == {"received": True, "duplicate": True}
    assert await _has_pro(users) is False


async def test_event_without_an_id_is_replayed_rather_than_deduplicated(users):
    no_id = _checkout()
    del no_id["id"]

    first = await _deliver(no_id)
    second = await _deliver(no_id)

    # Dedup is keyed on the event id, so an id-less event has nothing to key on
    # and runs twice. Harmless here because the write is idempotent, but the
    # guarantee is narrower than "every event is processed once".
    assert first == second == {"received": True}
    assert await _has_pro(users) is True
    # The guard exists to keep the set to real ids; the response is identical
    # either way, so this is the only thing that can observe it.
    assert None not in routes._processed_stripe_events


@pytest.mark.parametrize(
    "user", [pytest.param(None, id="link-without-a-user"), pytest.param("nobody", id="unknown-user")]
)
async def test_a_checkout_that_names_no_user_changes_nobody(users, caplog, user):
    assert await _deliver(_checkout(user=user)) == {"received": True}

    assert await _has_pro(users, "u1") is False
    assert await _has_pro(users, "u2") is False
    # someone has paid and got nothing, and this line is the only sign of it
    assert "subscription='sub_1' names no user" in caplog.text


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(_event("invoice.payment_succeeded", customer="cus_1"), id="another-event"),
        pytest.param(_checkout(mode="payment"), id="one-off-payment"),
        pytest.param(_subscription("created", "incomplete"), id="first-payment-still-owed"),
    ],
)
async def test_an_event_that_settles_nothing_touches_no_database(no_database, event):
    assert await _deliver(event) == {"received": True}


async def test_unavailable_database_asks_stripe_to_retry(monkeypatch):
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", SECRET)

    def no_engine():
        raise RuntimeError("database not configured")

    monkeypatch.setattr(routes, "get_session_factory", no_engine)

    with pytest.raises(HTTPException) as exc:
        await _deliver(_subscription("created", "active"))

    # 200 here would retire the event and the customer would never get pro.
    assert exc.value.status_code == 503


async def test_missing_secret_rejects_without_attempting_verification(
    no_database, monkeypatch
):
    monkeypatch.delenv("STRIPE_WEBHOOK_SECRET", raising=False)

    def not_reached(payload, sig, secret):
        raise AssertionError("verified an event against an unset secret")

    monkeypatch.setattr(routes.stripe.Webhook, "construct_event", not_reached)

    with pytest.raises(HTTPException) as exc:
        await routes.stripe_webhook(_FakeRequest(), stripe_signature="sig")

    assert exc.value.status_code == 500


_BODY = json.dumps(_checkout()).encode()
_BAD_SIGNATURE = routes.stripe.error.SignatureVerificationError


@pytest.mark.parametrize(
    "body,signature,cause",
    [
        pytest.param(b"not json", _sign(b"not json"), json.JSONDecodeError, id="malformed-payload"),
        pytest.param(_BODY, _sign(_BODY, "someone-elses-secret"), _BAD_SIGNATURE, id="forged-signature"),
        pytest.param(_BODY, None, _BAD_SIGNATURE, id="no-signature"),
    ],
)
async def test_unverifiable_event_never_reaches_the_database(no_database, body, signature, cause):
    with pytest.raises(HTTPException) as exc:
        await routes.stripe_webhook(_FakeRequest(body), stripe_signature=signature)

    assert exc.value.status_code == 400
    # every refusal is a 400, so only the cause shows which check made it
    assert type(exc.value.__context__) is cause
