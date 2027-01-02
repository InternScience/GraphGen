import random
from collections import deque
from typing import Any, Iterable, Optional, Set

from graphgen.bases import BaseGraphStorage, BasePartitioner
from graphgen.bases.datatypes import Community


class TriplePartitioner(BasePartitioner):
    """
    Triple Partitioner that partitions the graph into multiple distinct triples (node, edge, node).
    1. Automatically ignore isolated points.
    2. In each connected component, yield triples in the order of BFS.
    """

    def __init__(self, seed: Optional[int] = 42) -> None:
        self._seed = seed

    def partition(
        self,
        g: BaseGraphStorage,
        **kwargs: Any,
    ) -> Iterable[Community]:
        all_nodes = g.get_all_nodes() or []
        nodes = [n[0] for n in all_nodes]
        rng = random.Random(self._seed)
        rng.shuffle(nodes)

        adj: Optional[dict[str, list[str]]] = None
        try:
            all_edges = g.get_all_edges()
        except NotImplementedError:
            all_edges = None
        if all_edges is not None:
            adj = {}
            for u, v, _ in all_edges:
                if u == v:
                    continue
                adj.setdefault(u, []).append(v)
                adj.setdefault(v, []).append(u)

        visited_nodes: Set[str] = set()
        used_edges: Set[tuple[str, str]] = set()
        get_neighbors = g.get_neighbors

        for seed in nodes:
            if seed in visited_nodes:
                continue

            # start BFS in a connected component
            queue = deque([seed])
            visited_nodes.add(seed)

            while queue:
                u = queue.popleft()
                neighbors = adj.get(u, ()) if adj is not None else get_neighbors(u)

                for v in neighbors:
                    edge_key = (u, v) if u < v else (v, u)

                    # if this edge has not been used, a new triple has been found
                    if edge_key not in used_edges:
                        used_edges.add(edge_key)

                        # use the edge name to ensure the uniqueness of the ID
                        u_sorted, v_sorted = edge_key
                        yield Community(
                            id=f"{u_sorted}-{v_sorted}",
                            nodes=[u_sorted, v_sorted],
                            edges=[edge_key],
                        )

                    # continue to BFS
                    if v not in visited_nodes:
                        visited_nodes.add(v)
                        queue.append(v)
