import hashlib
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

from graphgen.bases.base_storage import BaseGraphStorage

# Filled on first HydraDB use. Tests patch this name to inject a fake driver
# or to simulate a missing install. ``_DRIVER_UNSET`` means "not imported yet".
_DRIVER_UNSET = object()
GraphDatabase = _DRIVER_UNSET

# Statements stay inside the Cypher subset shared by HydraDB's default
# (experimental) engine and GRAPH_CYPHER_ENGINE=legacy. See
# https://github.com/hydra-db/hydradb/blob/v0.6.0/USING-HYDRADB.md

_UPSERT_NODE = """
UNWIND $rows AS row
MERGE (n {id: row.id})
SET n:Entity, n.node_id = row.node_id, n.ns = row.ns, n.data = row.data
""".strip()

_MERGE_EDGE = "MERGE (a {id: $src})-[:Relation]->(b {id: $dst})"

_SET_EDGE_DATA = """
MATCH (a:Entity {id: $src, ns: $ns})-[r:Relation]->(b:Entity {id: $dst, ns: $ns})
SET r.data = $data
""".strip()

_SET_NODE_DATA = """
MATCH (n:Entity {id: $id, ns: $ns})
SET n.data = $data
""".strip()

_HAS_NODE = """
MATCH (n:Entity {id: $id, ns: $ns})
RETURN count(*) AS c
""".strip()

_HAS_EDGE = """
MATCH (a:Entity {id: $src, ns: $ns})-[r:Relation]->(b:Entity {id: $dst, ns: $ns})
RETURN count(*) AS c
""".strip()

_GET_NODE = """
MATCH (n:Entity {id: $id, ns: $ns})
RETURN n.data AS data
""".strip()

_DEGREE_OUT = """
MATCH (a:Entity {id: $id, ns: $ns})-[r:Relation]->(b:Entity {ns: $ns})
RETURN count(b.id) AS c
""".strip()

_DEGREE_IN = """
MATCH (b:Entity {ns: $ns})-[r:Relation]->(a:Entity {id: $id, ns: $ns})
RETURN count(b.id) AS c
""".strip()

_GET_EDGE = """
MATCH (a:Entity {id: $src, ns: $ns})-[r:Relation]->(b:Entity {id: $dst, ns: $ns})
RETURN r.data AS data
""".strip()

_NODE_EDGES = """
MATCH (a:Entity {id: $id, ns: $ns})-[r:Relation]->(b:Entity {ns: $ns})
RETURN a.node_id AS src, b.node_id AS dst, r.data AS data
""".strip()

_NEIGHBORS_OUT = """
MATCH (a:Entity {id: $id, ns: $ns})-[r:Relation]->(b:Entity {ns: $ns})
RETURN b.node_id AS node_id
""".strip()

_NEIGHBORS_IN = """
MATCH (b:Entity {ns: $ns})-[r:Relation]->(a:Entity {id: $id, ns: $ns})
RETURN b.node_id AS node_id
""".strip()

_ALL_NODES = """
MATCH (n:Entity {ns: $ns})
RETURN n.node_id AS node_id, n.data AS data
""".strip()

_ALL_EDGES = """
MATCH (a:Entity {ns: $ns})-[r:Relation]->(b:Entity {ns: $ns})
RETURN a.node_id AS src, b.node_id AS dst, r.data AS data
""".strip()

_NODE_COUNT = """
MATCH (n:Entity {ns: $ns})
RETURN count(*) AS c
""".strip()

_EDGE_COUNT = """
MATCH (a:Entity {ns: $ns})-[r:Relation]->(b:Entity {ns: $ns})
RETURN count(*) AS c
""".strip()

_DELETE_NODE = """
MATCH (n:Entity {id: $id, ns: $ns})
DETACH DELETE n
""".strip()

_CLEAR_NAMESPACE = """
MATCH (n:Entity {ns: $ns})
DETACH DELETE n
""".strip()

CYPHER_STATEMENTS = (
    _UPSERT_NODE,
    _MERGE_EDGE,
    _SET_EDGE_DATA,
    _SET_NODE_DATA,
    _HAS_NODE,
    _HAS_EDGE,
    _GET_NODE,
    _DEGREE_OUT,
    _DEGREE_IN,
    _GET_EDGE,
    _NODE_EDGES,
    _NEIGHBORS_OUT,
    _NEIGHBORS_IN,
    _ALL_NODES,
    _ALL_EDGES,
    _NODE_COUNT,
    _EDGE_COUNT,
    _DELETE_NODE,
    _CLEAR_NAMESPACE,
)

_DEFAULT_URI = "bolt://localhost:7687"
_DEFAULT_DATABASE = "default"
_ID_MASK = (1 << 63) - 1


def _namespace_of(namespace: Optional[str]) -> str:
    if namespace is None:
        return ""
    return str(namespace)


def isolation_namespace(working_dir: Optional[str], namespace: Optional[str]) -> str:
    """Return the HydraDB namespace for one GraphGen project.

    GraphGen always uses the graph namespace ``graph``. ``working_dir`` is
    what separates projects, so the absolute, normalized path is mixed in.
    Relative and absolute paths to the same directory produce the same value.
    """

    name = _namespace_of(namespace)
    if not working_dir:
        return name
    root = os.path.normpath(os.path.abspath(working_dir))
    if name:
        return f"{root}\0{name}"
    return root


def _driver_class():
    """Import the Neo4j driver on first use. Return None if it is missing."""

    loaded = globals()["GraphDatabase"]
    if loaded is not _DRIVER_UNSET:
        return loaded
    try:
        from neo4j import GraphDatabase as imported
    except ImportError:
        globals()["GraphDatabase"] = None
        return None
    globals()["GraphDatabase"] = imported
    return imported


@dataclass
class HydraDBStorage(BaseGraphStorage):
    """Graph storage backed by HydraDB over the Bolt protocol.

    The graph model matches KuzuStorage: one node label (``Entity``) and one
    directed relationship type (``Relation``). Node and edge payloads are JSON
    text in a ``data`` property. GraphGen string ids are kept on ``node_id``.

    HydraDB node ids are caller-supplied non-negative integers and ``id`` is
    the upsert key. :meth:`node_key` hashes the isolation namespace and the
    string id into a 63-bit integer. The isolation namespace is the absolute
    ``working_dir`` plus GraphGen's ``namespace``, stored as ``ns`` and
    included in every ``MATCH``. Two projects on one server stay apart even
    when both use the namespace ``graph``.

    Writes use auto-commit ``session.run``. One session is kept open so the
    driver can pass bookmarks between statements. Do not wrap a multi-statement
    change in ``execute_write``: a HydraDB transaction accepts one statement,
    and ``ROLLBACK`` cannot undo a write that already committed.

    An edge upsert is two statements (``MERGE`` the relationship, then
    ``MATCH``/``SET`` its ``data``). A single-statement ``MERGE`` cannot be
    followed by ``SET``. Both statements are idempotent, so retrying the
    upsert is safe. Plain ``CREATE`` is not used, because running it again
    would insert another relationship.

    ``DETACH DELETE`` is how nodes are removed. The default image engine and
    ``GRAPH_CYPHER_ENGINE=legacy`` accept it. ``GRAPH_CYPHER_ENGINE=datafusion``
    rejects it, so this backend expects the default image engine or legacy.
    """

    working_dir: str = None
    namespace: str = None
    _driver: Any = None
    _session: Any = None
    _database: str = _DEFAULT_DATABASE
    _uri: str = _DEFAULT_URI

    def __post_init__(self):
        driver_cls = _driver_class()
        if driver_cls is None:
            raise ImportError(
                "The neo4j driver is not installed. Install it with "
                "`pip install graphg[hydradb]`."
            )

        token = os.environ.get("HYDRADB_TOKEN", "")
        if not token.strip():
            raise ValueError(
                "HYDRADB_TOKEN is required for the hydradb graph backend. "
                "Set it to the HydraDB bearer token (sent as the Bolt password)."
            )

        self._uri = os.environ.get("HYDRADB_URI") or _DEFAULT_URI
        self._database = os.environ.get("HYDRADB_DATABASE") or _DEFAULT_DATABASE
        self._driver = driver_cls.driver(self._uri, auth=("graphgen", token.strip()))
        self._session = self._driver.session(database=self._database)
        print(
            f"HydraDB storage ready for namespace {self._namespace()} "
            f"at {self._uri} database {self._database}"
        )

    @staticmethod
    def node_key(namespace: Optional[str], node_id: str) -> int:
        """Return the HydraDB integer id for a GraphGen node.

        The value is deterministic, mixes in the namespace, and lies in
        ``0 <= id < 2**63``.
        """

        material = f"{_namespace_of(namespace)}\x00{node_id}".encode()
        digest = hashlib.blake2b(material, digest_size=8).digest()
        return int.from_bytes(digest, "big") & _ID_MASK

    def _namespace(self) -> str:
        return isolation_namespace(self.working_dir, self.namespace)

    def _node_params(self, node_id: str) -> Dict[str, Any]:
        ns = self._namespace()
        return {"id": self.node_key(ns, node_id), "ns": ns}

    def _edge_params(self, source_node_id: str, target_node_id: str) -> Dict[str, Any]:
        ns = self._namespace()
        return {
            "src": self.node_key(ns, source_node_id),
            "dst": self.node_key(ns, target_node_id),
            "ns": ns,
        }

    def _run(
        self, query: str, parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        result = self._session.run(query, parameters or {})
        rows: List[Dict[str, Any]] = []
        for record in result:
            if callable(getattr(record, "data", None)):
                rows.append(record.data())
            else:
                rows.append(dict(record))
        return rows

    def _count(self, query: str, parameters: Dict[str, Any]) -> int:
        rows = self._run(query, parameters)
        if not rows:
            return 0
        value = rows[0].get("c", 0)
        if value is None:
            return 0
        return int(value)

    @staticmethod
    def _safe_json_loads(data_str: Any) -> dict:
        if not isinstance(data_str, str) or not data_str.strip():
            return {}
        try:
            loaded = json.loads(data_str)
        except json.JSONDecodeError as exc:
            print(f"Error decoding JSON: {exc}")
            return {}
        if isinstance(loaded, dict):
            return loaded
        return {}

    @staticmethod
    def _dump_json(payload: dict, label: str) -> Optional[str]:
        try:
            return json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            print(f"Error serializing JSON for {label}: {exc}")
            return None

    def close(self):
        """Close the Bolt session and driver."""

        if self._session is not None:
            self._session.close()
            self._session = None
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def index_done_callback(self):
        """Writes already commit on each auto-commit statement."""

    def is_directed(self) -> bool:
        return True

    def reload(self):
        """Reopen the Bolt session. The graph itself lives on the server."""

        if self._driver is None:
            self.__post_init__()
            return
        if self._session is not None:
            self._session.close()
        self._session = self._driver.session(database=self._database)

    def has_node(self, node_id: str) -> bool:
        return self._count(_HAS_NODE, self._node_params(node_id)) > 0

    def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        params = self._edge_params(source_node_id, target_node_id)
        return self._count(_HAS_EDGE, params) > 0

    def node_degree(self, node_id: str) -> int:
        params = self._node_params(node_id)
        return self._count(_DEGREE_OUT, params) + self._count(_DEGREE_IN, params)

    def edge_degree(self, src_id: str, tgt_id: str) -> int:
        return self._count(_HAS_EDGE, self._edge_params(src_id, tgt_id))

    def get_node(self, node_id: str) -> Any:
        rows = self._run(_GET_NODE, self._node_params(node_id))
        if not rows:
            return None
        return self._safe_json_loads(rows[0].get("data"))

    def update_node(self, node_id: str, node_data: dict[str, any]):
        current_data = self.get_node(node_id)
        if current_data is None:
            print(f"Node {node_id} not found for update.")
            return

        current_data.update(node_data)
        json_data = self._dump_json(current_data, f"node {node_id}")
        if json_data is None:
            return

        params = self._node_params(node_id)
        params["data"] = json_data
        self._run(_SET_NODE_DATA, params)

    def get_all_nodes(self) -> Any:
        rows = self._run(_ALL_NODES, {"ns": self._namespace()})
        nodes = []
        for row in rows:
            node_id = row.get("node_id")
            if node_id is None:
                continue
            nodes.append((node_id, self._safe_json_loads(row.get("data"))))
        return nodes

    def get_node_count(self) -> int:
        return self._count(_NODE_COUNT, {"ns": self._namespace()})

    def get_edge(self, source_node_id: str, target_node_id: str):
        rows = self._run(_GET_EDGE, self._edge_params(source_node_id, target_node_id))
        if not rows:
            return None
        return self._safe_json_loads(rows[0].get("data"))

    def update_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, any]
    ):
        current_data = self.get_edge(source_node_id, target_node_id)
        if current_data is None:
            print(f"Edge {source_node_id}->{target_node_id} not found for update.")
            return

        current_data.update(edge_data)
        label = f"edge {source_node_id}->{target_node_id}"
        json_data = self._dump_json(current_data, label)
        if json_data is None:
            return

        params = self._edge_params(source_node_id, target_node_id)
        params["data"] = json_data
        self._run(_SET_EDGE_DATA, params)

    def get_all_edges(self) -> Any:
        rows = self._run(_ALL_EDGES, {"ns": self._namespace()})
        edges = []
        for row in rows:
            src = row.get("src")
            dst = row.get("dst")
            if src is None or dst is None:
                continue
            edges.append((src, dst, self._safe_json_loads(row.get("data"))))
        return edges

    def get_edge_count(self) -> int:
        return self._count(_EDGE_COUNT, {"ns": self._namespace()})

    def get_node_edges(self, source_node_id: str) -> Any:
        rows = self._run(_NODE_EDGES, self._node_params(source_node_id))
        edges = []
        for row in rows:
            src = row.get("src")
            dst = row.get("dst")
            if src is None or dst is None:
                continue
            edges.append((src, dst, self._safe_json_loads(row.get("data"))))
        return edges

    def upsert_node(self, node_id: str, node_data: dict[str, any]):
        json_data = self._dump_json(node_data, f"node {node_id}")
        if json_data is None:
            return
        row = {
            "id": self.node_key(self._namespace(), node_id),
            "node_id": node_id,
            "ns": self._namespace(),
            "data": json_data,
        }
        self._run(_UPSERT_NODE, {"rows": [row]})

    def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, any]
    ):
        """Insert or replace one directed edge.

        Sends two auto-commit statements: ``MERGE`` the relationship, then
        ``MATCH`` and ``SET`` ``data``. Both are idempotent, so repeating the
        call leaves a single edge. Both endpoints must already exist.
        """

        if not self.has_node(source_node_id) or not self.has_node(target_node_id):
            print(
                f"Cannot upsert edge {source_node_id}->{target_node_id} "
                "as one or both nodes do not exist."
            )
            return

        label = f"edge {source_node_id}->{target_node_id}"
        json_data = self._dump_json(edge_data, label)
        if json_data is None:
            return

        params = self._edge_params(source_node_id, target_node_id)
        self._run(_MERGE_EDGE, {"src": params["src"], "dst": params["dst"]})
        params["data"] = json_data
        self._run(_SET_EDGE_DATA, params)

    def delete_node(self, node_id: str):
        self._run(_DELETE_NODE, self._node_params(node_id))
        print(f"Node {node_id} deleted from HydraDB.")

    def get_neighbors(self, node_id: str) -> List[str]:
        params = self._node_params(node_id)
        neighbors: List[str] = []
        for query in (_NEIGHBORS_OUT, _NEIGHBORS_IN):
            for row in self._run(query, params):
                name = row.get("node_id")
                if name is not None and name not in neighbors:
                    neighbors.append(name)
        return neighbors

    def get_all_node_degrees(self) -> Dict[str, int]:
        degrees = {node_id: 0 for node_id, _data in self.get_all_nodes()}
        for src, dst, _data in self.get_all_edges():
            if src in degrees:
                degrees[src] += 1
            if dst in degrees:
                degrees[dst] += 1
        return degrees

    def get_isolated_nodes(self) -> List[str]:
        return [
            node_id
            for node_id, degree in self.get_all_node_degrees().items()
            if degree == 0
        ]

    def get_connected_components(self, undirected: bool = True) -> List[Set[str]]:
        """Return connected components computed with union-find.

        Stored relationships are directed. Union-find links both ends of each
        stored edge, matching KuzuStorage for either value of ``undirected``
        (that backend also feeds a symmetric union). The flag is part of the
        storage interface.
        """

        parent: Dict[str, str] = {}
        rank: Dict[str, int] = {}

        def find(node: str) -> str:
            if parent[node] != node:
                parent[node] = find(parent[node])
            return parent[node]

        def union(left: str, right: str):
            root_left, root_right = find(left), find(right)
            if root_left == root_right:
                return
            if rank[root_left] < rank[root_right]:
                parent[root_left] = root_right
            elif rank[root_left] > rank[root_right]:
                parent[root_right] = root_left
            else:
                parent[root_right] = root_left
                rank[root_left] += 1

        for node_id, _data in self.get_all_nodes():
            parent[node_id] = node_id
            rank[node_id] = 0

        # ``undirected`` selects the same stored edges either way: each
        # relationship is one directed hop, and union-find is symmetric.
        _ = undirected
        for src, dst, _data in self.get_all_edges():
            if src in parent and dst in parent:
                union(src, dst)

        components: Dict[str, Set[str]] = defaultdict(set)
        for node_id in parent:
            components[find(node_id)].add(node_id)
        return list(components.values())

    def clear(self):
        """Delete nodes and edges in this namespace only."""

        self._run(_CLEAR_NAMESPACE, {"ns": self._namespace()})
        print(f"Graph {self.namespace} cleared.")
