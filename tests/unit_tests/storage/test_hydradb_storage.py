"""Unit tests for the HydraDB graph backend, against an in-memory fake driver."""

# Fixture arguments share the fixture's name. That is how pytest injects them.
# pylint: disable=redefined-outer-name

import hashlib
import os

import pytest

from graphgen.storage.graph import hydradb_storage as backend
from graphgen.storage.graph.hydradb_storage import (
    CYPHER_STATEMENTS,
    HydraDBStorage,
    isolation_namespace,
)

_BANNED = (
    "RETURN *",
    "]-(",
    ")--(",
    "ON CREATE",
    "ON MATCH",
    "CONTAINS",
    "ENDS WITH",
    "CREATE CONSTRAINT",
    "count(DISTINCT",
    "MATCH (n) DETACH DELETE",
)


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)


class FakeSession:
    def __init__(self, store):
        self.store = store
        self.calls = []
        self.closed = False

    def run(self, query, parameters=None, **kwargs):
        params = dict(parameters or {})
        params.update(kwargs)
        self.calls.append((query, params))
        return FakeResult(self.store.execute(query, params))

    def close(self):
        self.closed = True


class FakeDriver:
    def __init__(self):
        self.store = GraphStore()
        self.sessions = []
        self.databases = []
        self.closed = False

    def session(self, database=None, **kwargs):
        del kwargs
        self.databases.append(database)
        session = FakeSession(self.store)
        self.sessions.append(session)
        return session

    def close(self):
        self.closed = True

    def calls(self):
        found = []
        for session in self.sessions:
            found.extend(session.calls)
        return found


class GraphStore:
    """Enough of a graph to answer the statements this backend sends."""

    def __init__(self):
        self.nodes = {}
        self.edges = {}

    def execute(self, query, params):
        compact = " ".join(query.split())
        if self._is_write(compact):
            return self._execute_write(compact, params)
        return self._execute_read(compact, params)

    @staticmethod
    def _is_write(compact):
        if compact.startswith("UNWIND ") or compact.startswith("MERGE "):
            return True
        return "DETACH DELETE" in compact or " SET " in compact

    def _execute_write(self, compact, params):
        if compact.startswith("UNWIND "):
            for row in params["rows"]:
                self.nodes[row["id"]] = {
                    "node_id": row["node_id"],
                    "ns": row["ns"],
                    "data": row["data"],
                }
            return []
        if compact.startswith("MERGE "):
            self.edges.setdefault((params["src"], params["dst"]), None)
            return []
        if "DETACH DELETE" in compact:
            self._delete(compact, params)
            return []
        if "SET n.data" in compact:
            node = self.nodes[params["id"]]
            assert node["ns"] == params["ns"]
            node["data"] = params["data"]
            return []
        assert self._edge_in_ns(params["src"], params["dst"], params["ns"])
        self.edges[(params["src"], params["dst"])] = params["data"]
        return []

    def _execute_read(self, compact, params):
        if "RETURN count" in compact or self._is_scalar_property(compact):
            return self._execute_scalar(compact, params)
        return self._execute_listing(compact, params)

    @staticmethod
    def _is_scalar_property(compact):
        if "RETURN n.data AS data" in compact:
            return True
        return "RETURN r.data AS data" in compact and "AS src" not in compact

    def _execute_scalar(self, compact, params):
        if "RETURN count" in compact:
            return [{"c": self._count(compact, params)}]
        if "RETURN n.data AS data" in compact:
            return self._node_data(params)
        return self._edge_data(params)

    def _execute_listing(self, compact, params):
        if "RETURN b.node_id AS node_id" in compact:
            return self._neighbors(compact, params)
        if "RETURN a.node_id AS src" in compact and "{id:" in compact:
            return self._node_edges(params)
        if "RETURN a.node_id AS src" in compact:
            return self._all_edges(params)
        if "RETURN n.node_id AS node_id, n.data AS data" in compact:
            return self._all_nodes(params)
        raise AssertionError(f"unexpected query: {compact}")

    def _delete(self, query, params):
        if "$id" in query:
            node = self.nodes.get(params["id"])
            if node is None or node["ns"] != params["ns"]:
                return
            removed = {params["id"]}
        else:
            removed = {
                key for key, node in self.nodes.items() if node["ns"] == params["ns"]
            }
        self.nodes = {
            key: node for key, node in self.nodes.items() if key not in removed
        }
        self.edges = {
            key: value
            for key, value in self.edges.items()
            if key[0] not in removed and key[1] not in removed
        }

    def _edge_in_ns(self, src, dst, namespace):
        if (src, dst) not in self.edges:
            return False
        left = self.nodes.get(src)
        right = self.nodes.get(dst)
        return bool(
            left and right and left["ns"] == namespace and right["ns"] == namespace
        )

    def _count(self, query, params):
        if "count(b.id)" in query and "]->(b:Entity" in query:
            return self._degree(params["id"], params["ns"], outbound=True)
        if "count(b.id)" in query:
            return self._degree(params["id"], params["ns"], outbound=False)
        if "$src" in query:
            present = self._edge_in_ns(params["src"], params["dst"], params["ns"])
            return 1 if present else 0
        if "MATCH (n:Entity {id:" in query:
            node = self.nodes.get(params["id"])
            return 1 if node and node["ns"] == params["ns"] else 0
        if "MATCH (n:Entity {ns:" in query:
            return sum(1 for node in self.nodes.values() if node["ns"] == params["ns"])
        return sum(
            1 for src, dst in self.edges if self._edge_in_ns(src, dst, params["ns"])
        )

    def _degree(self, node_id, namespace, outbound):
        total = 0
        for src, dst in self.edges:
            if not self._edge_in_ns(src, dst, namespace):
                continue
            if outbound and src == node_id:
                total += 1
            if (not outbound) and dst == node_id:
                total += 1
        return total

    def _node_data(self, params):
        node = self.nodes.get(params["id"])
        if node is None or node["ns"] != params["ns"]:
            return []
        return [{"data": node["data"]}]

    def _edge_data(self, params):
        if not self._edge_in_ns(params["src"], params["dst"], params["ns"]):
            return []
        return [{"data": self.edges[(params["src"], params["dst"])]}]

    def _neighbors(self, query, params):
        outbound = "]->(b:Entity" in query
        rows = []
        for src, dst in self.edges:
            if not self._edge_in_ns(src, dst, params["ns"]):
                continue
            if outbound and src == params["id"]:
                rows.append({"node_id": self.nodes[dst]["node_id"]})
            if (not outbound) and dst == params["id"]:
                rows.append({"node_id": self.nodes[src]["node_id"]})
        return rows

    def _node_edges(self, params):
        rows = []
        for src, dst in self.edges:
            if src != params["id"]:
                continue
            if not self._edge_in_ns(src, dst, params["ns"]):
                continue
            rows.append(
                {
                    "src": self.nodes[src]["node_id"],
                    "dst": self.nodes[dst]["node_id"],
                    "data": self.edges[(src, dst)],
                }
            )
        return rows

    def _all_edges(self, params):
        rows = []
        for src, dst in self.edges:
            if not self._edge_in_ns(src, dst, params["ns"]):
                continue
            rows.append(
                {
                    "src": self.nodes[src]["node_id"],
                    "dst": self.nodes[dst]["node_id"],
                    "data": self.edges[(src, dst)],
                }
            )
        return rows

    def _all_nodes(self, params):
        return [
            {"node_id": node["node_id"], "data": node["data"]}
            for node in self.nodes.values()
            if node["ns"] == params["ns"]
        ]


def _assert_allowed(statement):
    for banned in _BANNED:
        assert banned not in statement, banned


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setenv("HYDRADB_TOKEN", "local-development-token-32-bytes")
    monkeypatch.delenv("HYDRADB_URI", raising=False)
    monkeypatch.delenv("HYDRADB_DATABASE", raising=False)
    holder = {}

    class _GraphDatabase:
        @staticmethod
        def driver(uri, auth=None, **kwargs):
            driver = FakeDriver()
            holder["driver"] = driver
            holder["uri"] = uri
            holder["auth"] = auth
            holder["kwargs"] = kwargs
            return driver

    monkeypatch.setattr(backend, "GraphDatabase", _GraphDatabase)
    store = HydraDBStorage(working_dir="cache", namespace="graph")
    yield store, holder
    store.close()


def test_node_key_is_deterministic_namespaced_and_63bit():
    material = "graph\x00Apple".encode()
    digest = hashlib.blake2b(material, digest_size=8).digest()
    expected = int.from_bytes(digest, "big") & ((1 << 63) - 1)

    assert HydraDBStorage.node_key("graph", "Apple") == expected
    assert HydraDBStorage.node_key("graph", "Apple") == expected
    assert 0 <= expected < 2**63
    assert expected != HydraDBStorage.node_key("other", "Apple")
    assert expected != HydraDBStorage.node_key("graph", "Orange")
    for index in range(50):
        key = HydraDBStorage.node_key(f"ns-{index}", f"node-{index}")
        assert 0 <= key < 2**63


def test_import_error_names_the_driver(monkeypatch):
    monkeypatch.setattr(backend, "GraphDatabase", None)
    monkeypatch.setenv("HYDRADB_TOKEN", "token")
    with pytest.raises(ImportError, match=r"graphg\[hydradb\]"):
        HydraDBStorage(working_dir="cache", namespace="graph")


def test_token_is_required(monkeypatch):
    monkeypatch.setattr(backend, "GraphDatabase", FakeDriver)
    monkeypatch.delenv("HYDRADB_TOKEN", raising=False)
    with pytest.raises(ValueError, match="HYDRADB_TOKEN"):
        HydraDBStorage(working_dir="cache", namespace="graph")

    monkeypatch.setenv("HYDRADB_TOKEN", "   ")
    with pytest.raises(ValueError, match="HYDRADB_TOKEN"):
        HydraDBStorage(working_dir="cache", namespace="graph")


def test_connection_settings_come_from_the_environment(monkeypatch):
    holder = {}

    class _GraphDatabase:
        @staticmethod
        def driver(uri, auth=None, **kwargs):
            driver = FakeDriver()
            holder["driver"] = driver
            holder["uri"] = uri
            holder["auth"] = auth
            return driver

    monkeypatch.setattr(backend, "GraphDatabase", _GraphDatabase)
    monkeypatch.setenv("HYDRADB_TOKEN", "  secret-token  ")
    monkeypatch.setenv("HYDRADB_URI", "bolt://127.0.0.1:7687")
    monkeypatch.setenv("HYDRADB_DATABASE", "graphs")

    store = HydraDBStorage(working_dir="cache", namespace="graph")
    try:
        assert holder["uri"] == "bolt://127.0.0.1:7687"
        assert holder["auth"] == ("graphgen", "secret-token")
        assert holder["driver"].databases == ["graphs"]
        assert store.is_directed() is True
    finally:
        store.close()
        assert holder["driver"].closed is True
        assert holder["driver"].sessions[0].closed is True


def test_default_connection_settings(opened):
    store, holder = opened
    assert holder["uri"] == "bolt://localhost:7687"
    assert holder["auth"] == ("graphgen", "local-development-token-32-bytes")
    assert holder["driver"].databases == ["default"]
    assert store.is_directed() is True


def test_json_round_trip_and_idempotent_upsert(opened):
    store, holder = opened
    store.upsert_node("Apple", {"name": "苹果", "kind": "fruit"})
    store.upsert_node("Apple", {"name": "雪"})

    assert store.get_node("Apple") == {"name": "雪"}
    assert store.has_node("Apple") is True
    assert store.get_node("missing") is None
    assert store.has_node("missing") is False

    upserts = [
        params["rows"][0]
        for query, params in holder["driver"].calls()
        if query.startswith("UNWIND ")
    ]
    assert len(upserts) == 2
    assert upserts[0]["id"] == upserts[1]["id"]
    expected_ns = isolation_namespace("cache", "graph")
    assert upserts[0]["id"] == HydraDBStorage.node_key(expected_ns, "Apple")
    assert upserts[1]["node_id"] == "Apple"
    assert upserts[1]["ns"] == expected_ns
    assert "雪" in upserts[1]["data"]
    assert "\\u" not in upserts[1]["data"]
    assert store.get_node_count() == 1


def test_update_node_merges_and_upsert_replaces(opened):
    store, _holder = opened
    store.upsert_node("Apple", {"a": 1, "b": 2})
    store.upsert_node("Apple", {"b": 9})
    assert store.get_node("Apple") == {"b": 9}

    store.update_node("Apple", {"c": 3, "b": 4})
    assert store.get_node("Apple") == {"b": 4, "c": 3}

    store.update_node("missing", {"a": 1})
    assert store.get_node("missing") is None


def test_edge_upsert_is_idempotent_and_needs_both_nodes(opened):
    store, holder = opened
    store.upsert_node("A", {"n": "A"})
    store.upsert_edge("A", "B", {"w": 1})
    assert store.has_edge("A", "B") is False
    assert store.get_edge_count() == 0

    before = len(holder["driver"].calls())
    store.upsert_node("B", {"n": "B"})
    store.upsert_edge("A", "B", {"w": 1})
    store.upsert_edge("A", "B", {"w": 2})

    assert store.has_edge("A", "B") is True
    assert store.get_edge("A", "B") == {"w": 2}
    assert store.get_edge_count() == 1
    assert store.edge_degree("A", "B") == 1
    assert store.get_node_edges("A") == [("A", "B", {"w": 2})]
    assert store.get_node_edges("B") == []

    merges = [
        query
        for query, _params in holder["driver"].calls()[before:]
        if query.startswith("MERGE ")
    ]
    assert len(merges) == 2
    store.update_edge("A", "B", {"k": "雪"})
    assert store.get_edge("A", "B") == {"w": 2, "k": "雪"}


def test_degrees_isolated_nodes_and_components(opened):
    store, _holder = opened
    store.upsert_node("A", {})
    store.upsert_node("B", {})
    store.upsert_node("C", {})
    store.upsert_node("D", {})
    store.upsert_edge("B", "A", {"via": "in"})
    store.upsert_edge("A", "C", {"via": "out"})
    store.upsert_edge("C", "A", {"via": "back"})

    assert store.node_degree("A") == 3
    assert store.node_degree("D") == 0
    degrees = store.get_all_node_degrees()
    assert degrees["D"] == 0
    assert degrees["A"] == store.node_degree("A")
    assert degrees["B"] == 1
    assert set(store.get_isolated_nodes()) == {"D"}
    assert store.get_neighbors("A") == ["C", "B"]
    assert store.get_node_count() == 4
    assert store.get_edge_count() == 3

    expected = {frozenset({"A", "B", "C"}), frozenset({"D"})}
    assert {frozenset(item) for item in store.get_connected_components()} == expected
    assert {
        frozenset(item) for item in store.get_connected_components(undirected=False)
    } == expected


def test_working_dir_isolation_and_clear(monkeypatch, tmp_path):
    monkeypatch.setenv("HYDRADB_TOKEN", "token")
    shared = FakeDriver()

    class _GraphDatabase:
        @staticmethod
        def driver(uri, auth=None, **kwargs):
            del uri, auth, kwargs
            return shared

    monkeypatch.setattr(backend, "GraphDatabase", _GraphDatabase)
    left_dir = tmp_path / "project-a"
    right_dir = tmp_path / "project-b"
    left_dir.mkdir()
    right_dir.mkdir()
    left = HydraDBStorage(working_dir=str(left_dir), namespace="graph")
    right = HydraDBStorage(working_dir=str(right_dir), namespace="graph")
    try:
        left.upsert_node("Apple", {"side": "left"})
        left.upsert_node("OnlyLeft", {})
        right.upsert_node("Apple", {"side": "right"})
        assert left.get_node("Apple") == {"side": "left"}
        assert right.get_node("Apple") == {"side": "right"}
        assert left.has_node("OnlyLeft") is True
        assert right.has_node("OnlyLeft") is False
        assert left.get_node_count() == 2
        assert right.get_node_count() == 1

        right.clear()
        assert right.get_node("Apple") is None
        assert right.get_node_count() == 0
        assert left.get_node("Apple") == {"side": "left"}
        assert left.has_node("OnlyLeft") is True
        assert left.get_node_count() == 2
    finally:
        left.close()
        right.close()


def test_relative_and_absolute_working_dir_share_namespace(monkeypatch, tmp_path):
    monkeypatch.setenv("HYDRADB_TOKEN", "token")
    shared = FakeDriver()

    class _GraphDatabase:
        @staticmethod
        def driver(uri, auth=None, **kwargs):
            del uri, auth, kwargs
            return shared

    monkeypatch.setattr(backend, "GraphDatabase", _GraphDatabase)
    project = tmp_path / "project"
    project.mkdir()
    relative = os.path.relpath(project)
    absolute = os.path.abspath(project)
    messy = os.path.join(absolute, ".", "nested", "..")

    assert isolation_namespace(relative, "graph") == isolation_namespace(
        absolute, "graph"
    )
    assert isolation_namespace(messy, "graph") == isolation_namespace(absolute, "graph")

    first = HydraDBStorage(working_dir=relative, namespace="graph")
    try:
        first.upsert_node("Apple", {"name": "雪"})
        first.close()
        reopened = HydraDBStorage(working_dir=absolute, namespace="graph")
        try:
            assert reopened.get_node("Apple") == {"name": "雪"}
            assert reopened.get_node_count() == 1
        finally:
            reopened.close()
    finally:
        first.close()


def test_namespace_isolation_and_clear(monkeypatch):
    monkeypatch.setenv("HYDRADB_TOKEN", "token")
    shared = FakeDriver()

    class _GraphDatabase:
        @staticmethod
        def driver(uri, auth=None, **kwargs):
            del uri, auth, kwargs
            return shared

    monkeypatch.setattr(backend, "GraphDatabase", _GraphDatabase)
    left = HydraDBStorage(working_dir="cache", namespace="left")
    right = HydraDBStorage(working_dir="cache", namespace="right")
    try:
        left.upsert_node("Apple", {"side": "left"})
        right.upsert_node("Apple", {"side": "right"})
        assert left.node_key("left", "Apple") != right.node_key("right", "Apple")
        assert left.get_node("Apple") == {"side": "left"}
        assert right.get_node("Apple") == {"side": "right"}
        assert left.get_node_count() == 1
        assert right.get_node_count() == 1

        left.clear()
        assert left.get_node("Apple") is None
        assert left.get_node_count() == 0
        assert right.get_node("Apple") == {"side": "right"}
        assert right.get_node_count() == 1
    finally:
        left.close()
        right.close()


def test_delete_node_removes_incident_edges(opened):
    store, _holder = opened
    store.upsert_node("A", {"n": "A"})
    store.upsert_node("B", {"n": "B"})
    store.upsert_edge("A", "B", {"w": 1})
    store.upsert_edge("B", "A", {"w": 2})

    store.delete_node("A")
    assert store.has_node("A") is False
    assert store.has_edge("A", "B") is False
    assert store.has_edge("B", "A") is False
    assert store.has_node("B") is True
    assert store.get_edge_count() == 0
    assert store.get_all_nodes() == [("B", {"n": "B"})]


def test_generated_cypher_stays_in_the_supported_subset(opened):
    store, holder = opened
    for statement in CYPHER_STATEMENTS:
        _assert_allowed(statement)

    store.upsert_node("A", {"n": "A"})
    store.upsert_node("B", {"n": "B"})
    store.upsert_edge("A", "B", {"w": 1})
    store.update_node("A", {"extra": 1})
    store.update_edge("A", "B", {"k": 2})
    store.has_node("A")
    store.has_edge("A", "B")
    store.get_node("A")
    store.node_degree("A")
    store.edge_degree("A", "B")
    store.get_edge("A", "B")
    store.get_node_edges("A")
    store.get_neighbors("A")
    store.get_all_nodes()
    store.get_all_edges()
    store.get_node_count()
    store.get_edge_count()
    store.get_all_node_degrees()
    store.get_isolated_nodes()
    store.get_connected_components()
    store.delete_node("A")
    store.clear()
    store.index_done_callback()
    store.reload()

    sent = [query for query, _params in holder["driver"].calls()]
    assert set(sent) == set(CYPHER_STATEMENTS)
    for query in sent:
        _assert_allowed(query)
        assert query in CYPHER_STATEMENTS


def test_unserializable_payload_is_not_written(opened):
    store, holder = opened
    store.upsert_node("A", {"bad": {1, 2}})
    assert holder["driver"].calls() == []
    assert store.has_node("A") is False


def test_actor_constructs_hydradb_storage(monkeypatch):
    monkeypatch.setenv("HYDRADB_TOKEN", "token")
    monkeypatch.setattr(
        backend,
        "GraphDatabase",
        type("GD", (), {"driver": staticmethod(lambda *args, **kwargs: FakeDriver())}),
    )
    from graphgen.common.init_storage import GraphStorageActor

    actor = GraphStorageActor("hydradb", "cache", "ns-actor")
    assert isinstance(actor.graph, HydraDBStorage)
    assert actor.graph.has_node("nothing") is False
    actor.graph.close()


def test_package_exports_hydradb_storage():
    from graphgen.storage import HydraDBStorage as exported

    assert exported is HydraDBStorage
