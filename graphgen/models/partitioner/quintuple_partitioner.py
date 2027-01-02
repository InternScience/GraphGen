import random
from collections import deque
from typing import Any, Iterable, Optional, Set

from graphgen.bases import BaseGraphStorage, BasePartitioner
from graphgen.bases.datatypes import Community


class QuintuplePartitioner(BasePartitioner):
    """
    quintuple Partitioner that partitions the graph into multiple distinct quintuple (node, edge, node, edge, node).
    1. Automatically ignore isolated points.
    2. In each connected component, yield quintuples in the order of BFS.
    """

    def partition(
        self,
        g: BaseGraphStorage,
        **kwargs: Any,
    ) -> Iterable[Community]:
        all_nodes = g.get_all_nodes() or []
        nodes = [n[0] for n in all_nodes]
        random.shuffle(nodes)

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

                # collect all neighbors connected to node u via unused edges
                available_neighbors = []
                for v in neighbors:
                    edge_key = (u, v) if u < v else (v, u)
                    if edge_key not in used_edges:
                        available_neighbors.append(v)

                    # standard BFS queue maintenance
                    if v not in visited_nodes:
                        visited_nodes.add(v)
                        queue.append(v)

                random.shuffle(available_neighbors)

                # every two neighbors paired with the center node u creates one quintuple
                # Note: If available_neighbors has an odd length, the remaining edge
                # stays unused for now. It may be matched into a quintuple later
                # when its other endpoint is processed as a center node.
                for i in range(0, len(available_neighbors) // 2 * 2, 2):
                    v1 = available_neighbors[i]
                    v2 = available_neighbors[i + 1]

                    used_edges.add((u, v1) if u < v1 else (v1, u))
                    used_edges.add((u, v2) if u < v2 else (v2, u))

                    v1_s, v2_s = (v1, v2) if v1 < v2 else (v2, v1)
                    edge1 = (v1_s, u) if v1_s < u else (u, v1_s)
                    edge2 = (u, v2_s) if u < v2_s else (v2_s, u)

                    yield Community(
                        id=f"{v1_s}-{u}-{v2_s}",
                        nodes=[v1_s, u, v2_s],
                        edges=[edge1, edge2],
                    )
