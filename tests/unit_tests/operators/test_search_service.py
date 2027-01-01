"""Tests for how SearchService handles one or several results per seed."""

from __future__ import annotations

import importlib
import json

import pytest

import graphgen.models
from graphgen.operators.search import search_service
from graphgen.operators.search.search_service import SearchService

SEEDS = [
    {"_trace_id": "read-1", "type": "text", "content": "first"},
    {"_trace_id": "read-2", "type": "text", "content": "second"},
]


@pytest.fixture(name="make_service")
def fixture_make_service(monkeypatch, tmp_path):
    monkeypatch.setattr(search_service, "init_storage", lambda **_: None)
    storage_module = importlib.import_module("graphgen.common.init_storage")
    monkeypatch.setattr(storage_module, "init_storage", lambda **_: None)
    return lambda **kwargs: SearchService(
        working_dir=str(tmp_path), kv_backend="json_kv", **kwargs
    )


class FakeWebRouterSearch:
    created = []

    def __init__(self, **kwargs):
        FakeWebRouterSearch.created.append(kwargs)

    def search(self, query, num_results=1):
        if query == "broken":
            raise RuntimeError("all backends failed")
        return [
            {
                "title": f"{query} {i}",
                "link": f"https://example.com/{i}",
                "snippet": "text",
            }
            for i in range(num_results)
        ] + [{"title": "no text", "link": "https://example.com/x", "snippet": ""}]


@pytest.fixture(name="webrouter")
def fixture_webrouter(monkeypatch):
    FakeWebRouterSearch.created = []
    monkeypatch.setattr(
        graphgen.models, "WebRouterSearch", FakeWebRouterSearch, raising=False
    )
    return FakeWebRouterSearch


def test_web_search_gives_several_results_per_seed(make_service, webrouter):
    params = {"provider": "tavily", "num_results": 2}
    service = make_service(data_source="webrouter", webrouter_params=params)

    results, meta_updates = service.process(SEEDS)

    assert webrouter.created == [{"provider": "tavily"}]
    assert params == {"provider": "tavily", "num_results": 2}
    assert [r["content"] for r in results] == [
        "first 0\ntext",
        "first 1\ntext",
        "second 0\ntext",
        "second 1\ntext",
    ]
    assert all(r["data_source"] == "webrouter" and r["type"] == "text" for r in results)
    ids = [r["_trace_id"] for r in results]
    assert len(set(ids)) == 4
    assert meta_updates == {"read-1": ids[:2], "read-2": ids[2:]}


def test_failed_web_search_skips_only_that_seed(make_service, webrouter):
    service = make_service(data_source="webrouter")
    broken = {"_trace_id": "read-3", "type": "text", "content": "broken"}

    results, meta_updates = service.process([broken, SEEDS[0]])

    assert len(results) == 5
    assert list(meta_updates) == ["read-1"]


def test_database_search_still_gives_one_result_per_seed(make_service, monkeypatch):
    class FakeUniProtSearch:
        def search(self, query):
            return {"id": query} if query == "first" else None

    monkeypatch.setattr(
        graphgen.models, "UniProtSearch", FakeUniProtSearch, raising=False
    )

    results, meta_updates = make_service(data_source="uniprot").process(SEEDS)

    assert len(results) == 1
    assert results[0]["id"] == "first"
    assert results[0]["data_source"] == "uniprot"
    assert meta_updates == {"read-1": [results[0]["_trace_id"]]}


@pytest.fixture(name="searchapi")
def fixture_searchapi(monkeypatch):
    """Answers the HTTP calls of the real SearchApiSearch."""
    module = importlib.import_module("graphgen.models.searcher.web.searchapi_search")
    calls = []

    class FakeResponse:
        def __init__(self, query):
            self.status_code = 429 if query == "broken" else 200
            image = "data:image/png;base64,iVBORw0KGgo="
            rows = [
                {
                    "title": f"{query} {i}",
                    "link": f"https://example.com/{i}",
                    "snippet": "text",
                    "favicon": image,
                    "thumbnail": image,
                }
                for i in range(10)
            ]
            self.body = json.dumps({"organic_results": rows}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_content(self, _size):
            return [self.body]

    def fake_get(_url, **kwargs):
        calls.append(kwargs)
        return FakeResponse(kwargs["params"]["q"])

    monkeypatch.setattr(module.requests, "get", fake_get)
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    return calls


def test_searchapi_results_reach_the_next_step(make_service, searchapi, monkeypatch):
    monkeypatch.setenv("SEARCHAPI_API_KEY", "env-key")
    service = make_service(data_source="searchapi", searchapi_params={"num_results": 2})
    broken = {"_trace_id": "read-3", "type": "text", "content": "broken"}

    results, meta_updates = service.process([broken, *SEEDS])

    assert [r["content"] for r in results] == [
        "first 0\ntext",
        "first 1\ntext",
        "second 0\ntext",
        "second 1\ntext",
    ]
    assert all(r["data_source"] == "searchapi" for r in results)
    assert list(meta_updates) == ["read-1", "read-2"]
    assert "data:image" not in json.dumps(results)
    assert {c["headers"]["Authorization"] for c in searchapi} == {"Bearer env-key"}


def test_searchapi_without_a_key_stops_the_step(make_service, searchapi):
    with pytest.raises(ValueError, match="SEARCHAPI_API_KEY"):
        make_service(data_source="searchapi").process(SEEDS)

    assert not searchapi
