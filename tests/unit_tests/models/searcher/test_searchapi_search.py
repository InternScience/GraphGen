"""Tests for the SearchApi web searcher, against a local HTTP server."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi import HTTPException

from graphgen.models import SearchApiSearch
from graphgen.models.searcher.web import searchapi_search

KEY = "test-key"
IMAGE = "data:image/png;base64,iVBORw0KGgo="
ROWS = [
    {
        "position": 1,
        "title": "A",
        "link": "https://a.example/page",
        "domain": "a.example",
        "snippet": "text a",
        "date": "2 days ago",
        "favicon": IMAGE,
        "thumbnail": IMAGE,
    },
    "not a row",
    {"title": "no link", "snippet": "text"},
    {"link": "https://b.example", "snippet": "text b", "title": None},
    {
        "title": "C",
        "link": "https://www.google.com/goto?url=token",
        "domain": "c.example",
        "snippet": "text c",
    },
]
SUCCESS = {"search_metadata": {"status": "Success"}}


@pytest.fixture(name="api")
def fixture_api(monkeypatch):
    """A fake API: set `status`, `body` and `delay`, read `requests`."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # pylint: disable=invalid-name
            server = self.server
            query = parse_qs(urlsplit(self.path).query)
            server.requests.append((query, self.headers["Authorization"]))
            body = server.body
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(server.status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                for start in range(0, len(body), 1024):
                    time.sleep(server.delay)
                    self.wfile.write(body[start : start + 1024])
            except OSError:
                pass  # the client gave up

        def log_message(self, *args):  # pylint: disable=arguments-differ
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.status, server.delay = [], 200, 0
    server.body = {**SUCCESS, "organic_results": ROWS}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(
        searchapi_search,
        "SEARCHAPI_ENDPOINT",
        f"http://127.0.0.1:{server.server_port}/api/v1/search",
    )
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    yield server
    server.shutdown()
    server.server_close()


def test_searchapi_search_sends_query_and_maps_results(api):
    results = SearchApiSearch(KEY).search("knowledge graph", num_results=3)

    assert api.requests == [
        ({"engine": ["google"], "q": ["knowledge graph"]}, f"Bearer {KEY}")
    ]
    assert results == [
        {
            "title": "A",
            "link": "https://a.example/page",
            "snippet": "text a",
            "date": "2 days ago",
            "domain": "a.example",
        },
        {
            "title": "",
            "link": "https://b.example",
            "snippet": "text b",
            "date": "",
            "domain": "",
        },
        {
            "title": "C",
            "link": "https://www.google.com/goto?url=token",
            "snippet": "text c",
            "date": "",
            "domain": "c.example",
        },
    ]


def test_searchapi_search_never_returns_inline_images(api):
    assert "data:image" in json.dumps(api.body)
    assert "data:image" not in json.dumps(SearchApiSearch(KEY).search("q", 10))


def test_searchapi_search_trims_to_num_results(api):
    assert [r["title"] for r in SearchApiSearch(KEY).search("q")] == ["A"]


def test_searchapi_search_says_when_it_has_fewer_results(api, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        searchapi_search.logger, "warning", lambda msg, *args: warnings.append(args)
    )

    SearchApiSearch(KEY).search("q", num_results=3)
    assert not warnings
    SearchApiSearch(KEY).search("q", num_results=20)
    assert warnings == [(3, 20)]


def test_searchapi_search_key_order(api, monkeypatch):
    monkeypatch.setenv("SEARCHAPI_API_KEY", "env-key\n")

    SearchApiSearch().search("q")
    SearchApiSearch(api_key=KEY).search("q")

    assert [auth for _, auth in api.requests] == ["Bearer env-key", f"Bearer {KEY}"]


@pytest.mark.parametrize("key", [None, "", "  ", "sécret", "sec\nret"])
def test_searchapi_search_refuses_a_missing_or_malformed_key(api, key):
    with pytest.raises(ValueError) as error:
        SearchApiSearch(api_key=key)

    assert "ret" not in str(error.value)
    assert not api.requests


@pytest.mark.parametrize(
    "body",
    [
        {**SUCCESS, "error": "Google didn't return any results."},
        SUCCESS,
        {**SUCCESS, "organic_results": []},
    ],
)
def test_searchapi_search_without_matches_is_empty(api, body):
    api.body = body

    assert SearchApiSearch(KEY).search("q") == []


@pytest.mark.parametrize(
    "status, body, code, text",
    [
        (401, {"error": "Invalid API key."}, 401, "SEARCHAPI_API_KEY"),
        (429, {"error": "Too many requests"}, 429, "quota"),
        (503, b"<html>", 502, "503"),
        (200, {"error": f"Unsupported value {KEY}"}, 502, "Unsupported value ***"),
        (200, b"<html>", 502, "unexpected"),
        (200, [], 502, "unexpected"),
        (200, {}, 502, "unexpected"),
        (200, {**SUCCESS, "organic_results": "x"}, 502, "unexpected"),
    ],
)
def test_searchapi_search_raises_on_failure(api, status, body, code, text):
    api.status, api.body = status, body

    with pytest.raises(HTTPException) as error:
        SearchApiSearch(KEY).search("q")

    assert error.value.status_code == code
    assert text in error.value.detail
    assert KEY not in error.value.detail


@pytest.mark.parametrize("delay", [0.2, 3])
def test_searchapi_search_time_limit_covers_the_body(api, delay):
    """0.2 keeps the body dripping under the read timeout, 3 stalls it."""
    api.delay = delay
    api.body = {**SUCCESS, "organic_results": [{"snippet": "x" * 20000}]}

    start = time.monotonic()
    with pytest.raises(HTTPException) as error:
        SearchApiSearch(KEY, api_timeout=1).search("q")

    assert error.value.status_code == 504
    assert time.monotonic() - start < 2.5


def test_searchapi_search_raises_when_unreachable(monkeypatch):
    monkeypatch.setattr(
        searchapi_search, "SEARCHAPI_ENDPOINT", "http://127.0.0.1:1/search"
    )

    with pytest.raises(HTTPException) as error:
        SearchApiSearch(KEY).search("q")

    assert error.value.status_code == 502
    assert error.value.__cause__ is None
