import pytest

from backend import dashboard, guard, openalex, reader, search
from backend.store import Store


@pytest.fixture(autouse=True)
def private_store(monkeypatch, tmp_path):
    """Searches made by tests never reach the real history or cache."""
    store = Store(tmp_path / "history.db")
    monkeypatch.setattr(search, "store", store)
    monkeypatch.setattr(dashboard, "store", store)
    monkeypatch.setattr(reader, "store", store)


@pytest.fixture(autouse=True)
def fresh_limits(monkeypatch):
    monkeypatch.setattr(guard, "limiter", guard.Limiter())


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    """Papers count as not free unless a test says otherwise."""
    async def none(*_a, **_k):
        return {}
    monkeypatch.setattr(openalex, "full_text_links", none)
    monkeypatch.setattr(reader, "fetch_pdf", none)
