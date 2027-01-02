from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sized
from typing import Any, List, Optional

from graphgen.bases.base_storage import BaseGraphStorage
from graphgen.bases.datatypes import Community


class BasePartitioner(ABC):
    @abstractmethod
    def partition(
        self,
        g: BaseGraphStorage,
        **kwargs: Any,
    ) -> List[Community]:
        """
        Graph -> Communities
        :param g: Graph storage instance
        :param kwargs: Additional parameters for partitioning
        :return: List of communities
        """

    @staticmethod
    def community2batch(
        comm: Community, g: BaseGraphStorage
    ) -> tuple[
        list[tuple[str, dict]], list[tuple[Any, Any, dict] | tuple[Any, Any, Any]]
    ]:
        """
        Convert a single community to a batch of nodes and edges.
        :param comm: Community
        :param g: Graph storage instance
        :return: Tuple of (nodes_data, edges_data)
        """
        get_node = g.get_node
        nodes_data = [
            (node, node_data) for node in comm.nodes if (node_data := get_node(node))
        ]
        get_edge = g.get_edge
        edges_data = []
        for edge in comm.edges:
            # Filter out self-loops and invalid edges
            if not isinstance(edge, tuple) or len(edge) != 2:
                continue
            u, v = edge
            if u == v:
                continue

            edge_data = get_edge(u, v) or get_edge(v, u)
            if edge_data:
                edges_data.append((u, v, edge_data))
        return nodes_data, edges_data

    @staticmethod
    def _build_graph_lookup(
        g: BaseGraphStorage,
    ) -> tuple[Optional[dict[str, dict]], Optional[dict[tuple[Any, Any], dict]]]:
        """Bulk-load node and bidirectional edge maps for O(1) batch resolution."""
        try:
            all_nodes = g.get_all_nodes()
            all_edges = g.get_all_edges()
        except NotImplementedError:
            return None, None
        if all_nodes is None or all_edges is None:
            return None, None

        node_map: dict[str, dict] = {nid: ndata for nid, ndata in all_nodes if ndata}
        edge_map: dict[tuple[Any, Any], dict] = {}
        for u, v, edata in all_edges:
            if u == v or not edata:
                continue
            edge_map[(u, v)] = edata
            edge_map.setdefault((v, u), edata)
        return node_map, edge_map

    @staticmethod
    def _community2batch_from_maps(
        comm: Community,
        node_map: dict[str, dict],
        edge_map: dict[tuple[Any, Any], dict],
    ) -> tuple[
        list[tuple[str, dict]], list[tuple[Any, Any, dict] | tuple[Any, Any, Any]]
    ]:
        node_get = node_map.get
        nodes_data = [
            (node, node_data) for node in comm.nodes if (node_data := node_get(node))
        ]
        edge_get = edge_map.get
        edges_data = []
        for edge in comm.edges:
            if not isinstance(edge, tuple) or len(edge) != 2:
                continue
            u, v = edge
            if u == v:
                continue
            edge_data = edge_get((u, v))
            if edge_data:
                edges_data.append((u, v, edge_data))
        return nodes_data, edges_data

    @classmethod
    def communities2batches(
        cls,
        communities: Iterable[Community],
        g: BaseGraphStorage,
        *,
        batch_fetch: Optional[bool] = None,
    ) -> Iterator[
        tuple[
            list[tuple[str, dict]], list[tuple[Any, Any, dict] | tuple[Any, Any, Any]]
        ]
    ]:
        """
        Convert an iterable of communities into (nodes_data, edges_data) batches,
        avoiding N+1 storage lookups when converting multiple communities.
        """
        if batch_fetch is False:
            for comm in communities:
                yield cls.community2batch(comm, g)
            return

        if isinstance(communities, Sized):
            if len(communities) == 0:
                return
            total_units = sum(len(c.nodes) + len(c.edges) for c in communities)
            if total_units <= 4:
                for comm in communities:
                    yield cls.community2batch(comm, g)
                return

        node_map, edge_map = cls._build_graph_lookup(g)
        if node_map is None or edge_map is None:
            for comm in communities:
                yield cls.community2batch(comm, g)
            return

        for comm in communities:
            yield cls._community2batch_from_maps(comm, node_map, edge_map)
