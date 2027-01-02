import math
import random
from collections import deque
from typing import Any, Iterable, List, Tuple

from tqdm import tqdm

from graphgen.bases import BaseGraphStorage
from graphgen.bases.datatypes import Community
from graphgen.models.partitioner.bfs_partitioner import BFSPartitioner

NODE_UNIT: str = "n"
EDGE_UNIT: str = "e"
_VALID_SAMPLING = ("random", "min_loss", "max_loss")
_PROGRESS_UPDATE_MASK = 4095


class ECEPartitioner(BFSPartitioner):
    """
    ECE partitioner that partitions the graph into communities based on Expected Calibration Error (ECE).
    We calculate ECE for units in KG (represented as 'comprehension loss')
    and group units with similar ECE values into the same community.
    1. Select a sampling strategy.
    2. Choose a unit based on the sampling strategy.
    2. Expand the community using BFS.
    3. When expending, prefer to add units with the sampling strategy.
    4. Stop when the max unit size is reached or the max input length is reached.
    (A unit is a node or an edge.)
    """

    @staticmethod
    def _sort_units(units: list, edge_sampling: str) -> list:
        """
        Sort units with edge sampling strategy

        :param units: total units
        :param edge_sampling: edge sampling strategy (random, min_loss, max_loss)
        :return: sorted units
        """
        default_loss = -math.log(0.1)
        if edge_sampling == "random":
            random.shuffle(units)
        elif edge_sampling == "min_loss":
            units = sorted(
                units,
                key=lambda x: x[-1].get("loss", default_loss),
            )
        elif edge_sampling == "max_loss":
            units = sorted(
                units,
                key=lambda x: x[-1].get("loss", default_loss),
                reverse=True,
            )
        else:
            raise ValueError(f"Invalid edge sampling: {edge_sampling}")
        return units

    @staticmethod
    def _build_graph_index(
        nodes: List[Tuple[str, dict]],
        edges: List[Tuple[str, str, dict]],
        need_loss: bool,
    ) -> tuple[
        List[str],
        List[int],
        List[float] | None,
        List[Tuple[int, int]],
        List[int],
        List[float] | None,
        List[List[Tuple[int, int]]],
    ]:
        default_loss = -math.log(0.1)
        node_ids = [nid for nid, _ in nodes]
        node_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
        node_lengths = [int(d.get("length", 0)) for _, d in nodes]
        node_losses = (
            [float(d.get("loss", default_loss)) for _, d in nodes]
            if need_loss
            else None
        )

        edge_pairs: List[Tuple[int, int]] = []
        edge_lengths: List[int] = []
        edge_losses: List[float] | None = [] if need_loss else None
        adj: List[List[Tuple[int, int]]] = [[] for _ in range(len(nodes))]

        for u, v, d in edges:
            u_idx = node_to_idx.get(u)
            if u_idx is None:
                continue
            v_idx = node_to_idx.get(v)
            if v_idx is None:
                continue
            e_idx = len(edge_pairs)
            edge_pairs.append((u_idx, v_idx) if u_idx <= v_idx else (v_idx, u_idx))
            edge_lengths.append(int(d.get("length", 0)))
            if edge_losses is not None:
                edge_losses.append(float(d.get("loss", default_loss)))
            adj[u_idx].append((v_idx, e_idx))
            if v_idx != u_idx:
                adj[v_idx].append((u_idx, e_idx))

        return (
            node_ids,
            node_lengths,
            node_losses,
            edge_pairs,
            edge_lengths,
            edge_losses,
            adj,
        )

    @staticmethod
    def _order_units_and_adj(
        all_units: List[Tuple[int, int]],
        adj: List[List[Tuple[int, int]]],
        unit_sampling: str,
        node_losses: List[float] | None,
        edge_losses: List[float] | None,
    ) -> None:
        if unit_sampling == "random":
            for nbrs in adj:
                if len(nbrs) > 1:
                    random.shuffle(nbrs)
            random.shuffle(all_units)
            return

        assert node_losses is not None and edge_losses is not None
        reverse = unit_sampling == "max_loss"
        for nbrs in adj:
            if len(nbrs) > 1:
                nbrs.sort(key=lambda pair: edge_losses[pair[1]], reverse=reverse)
        all_units.sort(
            key=lambda unit: (
                node_losses[unit[1]] if unit[0] == 0 else edge_losses[unit[1]]
            ),
            reverse=reverse,
        )

    @staticmethod
    def _expand_edge_endpoints(
        edge_idx: int,
        edge_pairs: List[Tuple[int, int]],
        node_lengths: List[int],
        node_losses: List[float] | None,
        used_n: bytearray,
        seen_n: List[int],
        stamp: int,
        comm_nodes: List[int],
        queue: deque[Tuple[int, int]],
        comm_size: int,
        token_sum: int,
        max_units: int,
        max_tokens: int,
        unit_sampling: str,
        getrandbits: Any,
    ) -> tuple[int, int, bool]:
        budget_blocked = False
        u_idx, v_idx = edge_pairs[edge_idx]
        if u_idx != v_idx:
            if unit_sampling == "min_loss":
                assert node_losses is not None
                if node_losses[v_idx] < node_losses[u_idx]:
                    u_idx, v_idx = v_idx, u_idx
            elif unit_sampling == "max_loss":
                assert node_losses is not None
                if node_losses[v_idx] > node_losses[u_idx]:
                    u_idx, v_idx = v_idx, u_idx
            elif getrandbits(1):
                u_idx, v_idx = v_idx, u_idx

        endpoints = (u_idx,) if u_idx == v_idx else (u_idx, v_idx)
        for n_idx in endpoints:
            if comm_size >= max_units:
                break
            if used_n[n_idx] or seen_n[n_idx] == stamp:
                continue
            next_tokens = token_sum + node_lengths[n_idx]
            if next_tokens > max_tokens:
                budget_blocked = True
                continue
            seen_n[n_idx] = stamp
            comm_nodes.append(n_idx)
            token_sum = next_tokens
            comm_size += 1
            queue.append((0, n_idx))
        return comm_size, token_sum, budget_blocked

    @classmethod
    def _grow_community(
        cls,
        seed_type: int,
        seed_idx: int,
        *,
        adj: List[List[Tuple[int, int]]],
        edge_pairs: List[Tuple[int, int]],
        node_lengths: List[int],
        edge_lengths: List[int],
        node_losses: List[float] | None,
        used_n: bytearray,
        used_e: bytearray,
        seen_n: List[int],
        seen_e: List[int],
        stamp: int,
        queue: deque[Tuple[int, int]],
        max_units: int,
        max_tokens: int,
        unit_sampling: str,
        getrandbits: Any,
    ) -> tuple[List[int], List[int], bool]:
        comm_nodes: List[int] = []
        comm_edges: List[int] = []
        queue.clear()

        if seed_type == 0:
            seen_n[seed_idx] = stamp
            comm_nodes.append(seed_idx)
            token_sum = node_lengths[seed_idx]
        else:
            seen_e[seed_idx] = stamp
            comm_edges.append(seed_idx)
            token_sum = edge_lengths[seed_idx]

        comm_size = 1
        if token_sum >= max_tokens:
            return comm_nodes, comm_edges, True

        budget_blocked = False
        queue.append((seed_type, seed_idx))
        while queue and comm_size < max_units:
            cur_type, cur_idx = queue.popleft()
            if cur_type == 0:
                for _, e_idx in adj[cur_idx]:
                    if comm_size >= max_units:
                        break
                    if used_e[e_idx] or seen_e[e_idx] == stamp:
                        continue
                    next_tokens = token_sum + edge_lengths[e_idx]
                    if next_tokens > max_tokens:
                        budget_blocked = True
                        continue
                    seen_e[e_idx] = stamp
                    comm_edges.append(e_idx)
                    token_sum = next_tokens
                    comm_size += 1
                    queue.append((1, e_idx))
            else:
                comm_size, token_sum, blocked = cls._expand_edge_endpoints(
                    cur_idx,
                    edge_pairs,
                    node_lengths,
                    node_losses,
                    used_n,
                    seen_n,
                    stamp,
                    comm_nodes,
                    queue,
                    comm_size,
                    token_sum,
                    max_units,
                    max_tokens,
                    unit_sampling,
                    getrandbits,
                )
                budget_blocked = budget_blocked or blocked

        return comm_nodes, comm_edges, budget_blocked

    @staticmethod
    def _mark_used(
        comm_nodes: List[int],
        comm_edges: List[int],
        used_n: bytearray,
        used_e: bytearray,
    ) -> None:
        for n_idx in comm_nodes:
            used_n[n_idx] = 1
        for e_idx in comm_edges:
            used_e[e_idx] = 1

    @staticmethod
    def _build_community(
        seed_type: int,
        seed_idx: int,
        comm_nodes: List[int],
        comm_edges: List[int],
        node_ids: List[str],
        edge_pairs: List[Tuple[int, int]],
    ) -> Community:
        comm_edges_out = []
        for i in comm_edges:
            eu_s = node_ids[edge_pairs[i][0]]
            ev_s = node_ids[edge_pairs[i][1]]
            comm_edges_out.append((eu_s, ev_s) if eu_s <= ev_s else (ev_s, eu_s))

        if seed_type == 0:
            comm_id: Any = node_ids[seed_idx]
        else:
            su_s = node_ids[edge_pairs[seed_idx][0]]
            sv_s = node_ids[edge_pairs[seed_idx][1]]
            comm_id = frozenset((su_s, sv_s))

        return Community(
            id=comm_id,
            nodes=[node_ids[i] for i in comm_nodes],
            edges=comm_edges_out,
        )

    def partition(
        self,
        g: BaseGraphStorage,
        max_units_per_community: int = 10,
        min_units_per_community: int = 1,
        max_tokens_per_community: int = 10240,
        unit_sampling: str = "random",
        **kwargs: Any,
    ) -> Iterable[Community]:
        if unit_sampling not in _VALID_SAMPLING:
            raise ValueError(f"Invalid edge sampling: {unit_sampling}")
        if max_units_per_community <= 0:
            return

        nodes: List[Tuple[str, dict]] = g.get_all_nodes() or []
        edges: List[Tuple[str, str, dict]] = g.get_all_edges() or []
        if not nodes and not edges:
            return
        if len(nodes) + len(edges) < min_units_per_community:
            return

        (
            node_ids,
            node_lengths,
            node_losses,
            edge_pairs,
            edge_lengths,
            edge_losses,
            adj,
        ) = self._build_graph_index(nodes, edges, unit_sampling != "random")

        num_nodes = len(node_ids)
        num_edges = len(edge_pairs)
        total_units_count = num_nodes + num_edges
        if total_units_count == 0 or total_units_count < min_units_per_community:
            return

        all_units: List[Tuple[int, int]] = [(0, i) for i in range(num_nodes)] + [
            (1, i) for i in range(num_edges)
        ]
        self._order_units_and_adj(
            all_units, adj, unit_sampling, node_losses, edge_losses
        )

        used_n = bytearray(num_nodes)
        used_e = bytearray(num_edges)
        seen_n = [0] * num_nodes
        seen_e = [0] * num_edges
        queue: deque[Tuple[int, int]] = deque()
        getrandbits = random.getrandbits
        stamp = 0

        with tqdm(
            total=total_units_count, desc="ECE partition", mininterval=0.1
        ) as pbar:
            scanned = 0
            reported = 0
            for seed_type, seed_idx in all_units:
                scanned += 1
                if (seed_type == 0 and used_n[seed_idx]) or (
                    seed_type == 1 and used_e[seed_idx]
                ):
                    if (scanned & _PROGRESS_UPDATE_MASK) == 0:
                        pbar.update(scanned - reported)
                        reported = scanned
                    continue

                stamp += 1
                comm_nodes, comm_edges, budget_blocked = self._grow_community(
                    seed_type,
                    seed_idx,
                    adj=adj,
                    edge_pairs=edge_pairs,
                    node_lengths=node_lengths,
                    edge_lengths=edge_lengths,
                    node_losses=node_losses,
                    used_n=used_n,
                    used_e=used_e,
                    seen_n=seen_n,
                    seen_e=seen_e,
                    stamp=stamp,
                    queue=queue,
                    max_units=max_units_per_community,
                    max_tokens=max_tokens_per_community,
                    unit_sampling=unit_sampling,
                    getrandbits=getrandbits,
                )

                if len(comm_nodes) + len(comm_edges) < min_units_per_community:
                    if not budget_blocked:
                        self._mark_used(comm_nodes, comm_edges, used_n, used_e)
                    continue

                self._mark_used(comm_nodes, comm_edges, used_n, used_e)
                yield self._build_community(
                    seed_type,
                    seed_idx,
                    comm_nodes,
                    comm_edges,
                    node_ids,
                    edge_pairs,
                )

            if scanned != reported:
                pbar.update(scanned - reported)
