"""get_http_client and get_graph are module globals the lifespan fills in.

Both are reached from request handlers, so the failure mode worth naming is
being called before startup ran: in a test that forgot the context manager, or
in a script that imported the app and called a handler directly.
"""

from __future__ import annotations

import pytest

from fairline.api import main


def test_the_http_client_is_not_available_before_startup(monkeypatch):
    monkeypatch.setattr(main, "_http_client", None)

    with pytest.raises(RuntimeError, match="is the app running"):
        main.get_http_client()


def test_the_graph_is_not_available_before_startup(monkeypatch):
    monkeypatch.setattr(main, "_graph", None)

    with pytest.raises(RuntimeError, match="is the app running"):
        main.get_graph()


def test_both_hand_back_what_the_lifespan_set(monkeypatch):
    monkeypatch.setattr(main, "_http_client", "a-client")
    monkeypatch.setattr(main, "_graph", "a-graph")

    assert main.get_http_client() == "a-client"
    assert main.get_graph() == "a-graph"
