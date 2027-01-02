"""Tests for the WebRouter web searcher."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from graphgen.models import WebRouterSearch


class FakeRouter:
    instances = []

    def __init__(self, provider, **kwargs):
        self.provider = provider
        self.kwargs = kwargs
        self.search_calls = []
        FakeRouter.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def search(self, query, **kwargs):
        self.search_calls.append((query, kwargs))
        if query == "fail":
            raise RuntimeError("all backends failed")
        results = [
            SimpleNamespace(title="A", url="https://a.example", description="a", content=None),
            SimpleNamespace(title=None, url="https://b.example", description=None, content="b"),
            SimpleNamespace(title="C", url="https://c.example", description="c", content=None),
        ]
        return SimpleNamespace(results=results[: kwargs["max_results"]])


@pytest.fixture(name="router")
def fixture_router(monkeypatch):
    FakeRouter.instances = []
    monkeypatch.setitem(sys.modules, "web_router", SimpleNamespace(WebRouter=FakeRouter))
    return FakeRouter


def test_webrouter_search_is_keyless_by_default(router):
    results = WebRouterSearch().search("query", num_results=2)

    assert results == [
        {"title": "A", "link": "https://a.example", "snippet": "a"},
        {"title": "", "link": "https://b.example", "snippet": "b"},
    ]
    instance = router.instances[0]
    assert instance.provider == "auto"
    assert instance.kwargs == {"provider_config": {}, "use_environment": False}
    assert instance.search_calls == [("query", {"max_results": 2, "data_apis": False})]


def test_webrouter_search_passes_key_to_named_backend(router):
    WebRouterSearch(provider="brave", api_key="key").search("query")

    instance = router.instances[0]
    assert instance.provider == "brave"
    assert instance.kwargs["provider_config"] == {"brave": {"api_key": "key"}}
    assert instance.kwargs["use_environment"] is False


def test_webrouter_search_needs_backend_name_with_key():
    with pytest.raises(ValueError):
        WebRouterSearch(api_key="key")


def test_webrouter_search_raises_on_engine_error(router):
    with pytest.raises(HTTPException):
        WebRouterSearch().search("fail")
