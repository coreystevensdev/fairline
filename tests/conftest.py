import pytest
import httpx

from fairline import cost


@pytest.fixture
def http_client():
    return httpx.AsyncClient()


@pytest.fixture
def fresh_cap(monkeypatch):
    monkeypatch.setattr(cost, "generation_cap", cost.build_cap(monthly_budget=1.00))
