import math
from typing import Dict, List
import numpy as np
from src.env.network_entities import Station, TransitLine


class BaseRoutingPolicy:
    name: str = "BasePolicy"

    def __init__(self, max_lines: int = 3):
        self.max_lines = max_lines

    def plan_routes(self, stations: Dict[int, Station]) -> List[TransitLine]:
        raise NotImplementedError


class GreedyNearestNeighborPolicy(BaseRoutingPolicy):
    """
    Baseline Heuristic:
    Partitions stations into up to `max_lines` spatial clusters via angular sweep
    and connects each cluster using a greedy nearest-neighbor open chain.
    """

    name = "Greedy Nearest-Neighbor"

    def plan_routes(self, stations: Dict[int, Station]) -> List[TransitLine]:
        sids = list(stations.keys())
        if len(sids) < 2:
            return []

        coords = np.array([[stations[i].x, stations[i].y] for i in sids])
        centroid = coords.mean(axis=0)
        angles = np.arctan2(coords[:, 1] - centroid[1], coords[:, 0] - centroid[0])
        sorted_sids = [sids[i] for i in np.argsort(angles)]

        k = min(self.max_lines, max(1, len(sorted_sids) // 2))
        chunks = np.array_split(sorted_sids, k)

        lines: List[TransitLine] = []
        for lid, chunk in enumerate(chunks):
            chunk_list = list(map(int, chunk))
            if len(chunk_list) < 2:
                continue
            # Greedy nearest-neighbor ordering inside chunk
            unvisited = set(chunk_list[1:])
            ordered = [chunk_list[0]]
            while unvisited:
                curr = ordered[-1]
                nxt = min(
                    unvisited,
                    key=lambda u: math.hypot(
                        stations[curr].x - stations[u].x,
                        stations[curr].y - stations[u].y,
                    ),
                )
                ordered.append(nxt)
                unvisited.remove(nxt)
            lines.append(TransitLine(id=lid, station_ids=ordered, is_loop=False))
        return lines


class HubAndSpokePolicy(BaseRoutingPolicy):
    """
    Topological Heuristic:
    Identifies the central hub station (minimum sum of Euclidean distances to all nodes)
    and routes all lines through this central transfer hub, forming closed loops when >= 3 nodes.
    """

    name = "Hub-and-Spoke Topology"

    def plan_routes(self, stations: Dict[int, Station]) -> List[TransitLine]:
        sids = list(stations.keys())
        if len(sids) < 2:
            return []

        # Identify central hub
        hub_id = min(
            sids,
            key=lambda u: sum(
                math.hypot(
                    stations[u].x - stations[v].x, stations[u].y - stations[v].y
                )
                for v in sids
            ),
        )
        non_hub = [s for s in sids if s != hub_id]
        coords = np.array([[stations[i].x, stations[i].y] for i in non_hub])
        hub_coord = np.array([stations[hub_id].x, stations[hub_id].y])
        angles = np.arctan2(coords[:, 1] - hub_coord[1], coords[:, 0] - hub_coord[0])
        sorted_non_hub = [non_hub[i] for i in np.argsort(angles)]

        k = min(self.max_lines, len(sorted_non_hub))
        chunks = np.array_split(sorted_non_hub, k)

        lines: List[TransitLine] = []
        for lid, chunk in enumerate(chunks):
            spoke = [hub_id] + list(map(int, chunk))
            if len(spoke) >= 2:
                lines.append(
                    TransitLine(id=lid, station_ids=spoke, is_loop=(len(spoke) >= 4))
                )
        return lines


class SimulatedAnnealingCVRPPolicy(BaseRoutingPolicy):
    """
    Operations Research / Metaheuristic Optimizer:
    Solves a rolling-horizon Capacitated Vehicle Routing / Network Design objective
    via Simulated Annealing (SA) to minimize:
        J(L) = alpha * Total_Route_Length
             + beta * Type_Diversity_Penalty
             + gamma * Queue_Congestion_Exposure
    """

    name = "Simulated Annealing (Rolling CVRP)"

    def __init__(
        self,
        max_lines: int = 3,
        iterations: int = 350,
        t_start: float = 5.0,
        cooling_rate: float = 0.985,
        seed: int = 123,
    ):
        super().__init__(max_lines=max_lines)
        self.iterations = iterations
        self.t_start = t_start
        self.cooling_rate = cooling_rate
        self.rng = np.random.default_rng(seed)

    def _objective(
        self, routes: List[List[int]], stations: Dict[int, Station]
    ) -> float:
        total_dist = 0.0
        diversity_penalty = 0.0
        unserved_penalty = 0.0
        served_stations = set()

        for route in routes:
            if len(route) < 2:
                continue
            served_stations.update(route)
            types_on_line = {stations[s].station_type for s in route}
            # Penalize lines that fail to connect all 3 passenger destination classes
            diversity_penalty += 18.0 * (3 - len(types_on_line))

            for i in range(len(route) - 1):
                u, v = route[i], route[i + 1]
                d = math.hypot(
                    stations[u].x - stations[v].x, stations[u].y - stations[v].y
                )
                # Weight distance by current queue congestion at endpoints
                congestion_weight = 1.0 + 0.12 * (
                    len(stations[u].queue) + len(stations[v].queue)
                )
                total_dist += d * congestion_weight

        # Ensure graph connectivity via shared transfer stations
        if len(routes) > 1:
            overlap = len(
                set.intersection(*(set(r) for r in routes if len(r) >= 2))
            )
            if overlap == 0:
                diversity_penalty += 25.0

        unserved = set(stations.keys()) - served_stations
        unserved_penalty += 100.0 * len(unserved)

        return total_dist + diversity_penalty + unserved_penalty

    def plan_routes(self, stations: Dict[int, Station]) -> List[TransitLine]:
        sids = list(stations.keys())
        if len(sids) < 2:
            return []

        # Start from Hub-and-Spoke initial feasible solution
        init_lines = HubAndSpokePolicy(max_lines=self.max_lines).plan_routes(stations)
        current_routes = [list(l.station_ids) for l in init_lines]
        if not current_routes:
            current_routes = [sids[:]]

        best_routes = [r[:] for r in current_routes]
        current_cost = self._objective(current_routes, stations)
        best_cost = current_cost
        temp = self.t_start

        for _ in range(self.iterations):
            candidate = [r[:] for r in current_routes]
            op = int(self.rng.integers(0, 3))

            if op == 0 and len(candidate) > 0:
                # Intra-route 2-opt swap
                r_idx = int(self.rng.integers(0, len(candidate)))
                if len(candidate[r_idx]) >= 3:
                    i, j = sorted(
                        self.rng.choice(len(candidate[r_idx]), size=2, replace=False)
                    )
                    candidate[r_idx][i : j + 1] = reversed(candidate[r_idx][i : j + 1])

            elif op == 1 and len(candidate) >= 2:
                # Inter-route node transfer / share
                r1, r2 = self.rng.choice(len(candidate), size=2, replace=False)
                if len(candidate[r1]) > 2:
                    node = candidate[r1].pop(
                        int(self.rng.integers(0, len(candidate[r1])))
                    )
                    if node not in candidate[r2]:
                        insert_pos = int(self.rng.integers(0, len(candidate[r2]) + 1))
                        candidate[r2].insert(insert_pos, node)

            else:
                # Add a high-queue station onto an existing line as an express stop
                high_q_sid = max(sids, key=lambda s: len(stations[s].queue))
                r_idx = int(self.rng.integers(0, len(candidate)))
                if high_q_sid not in candidate[r_idx]:
                    insert_pos = int(self.rng.integers(0, len(candidate[r_idx]) + 1))
                    candidate[r_idx].insert(insert_pos, high_q_sid)

            cand_cost = self._objective(candidate, stations)
            delta = cand_cost - current_cost
            if delta < 0 or self.rng.random() < math.exp(-delta / max(temp, 1e-6)):
                current_routes = candidate
                current_cost = cand_cost
                if cand_cost < best_cost:
                    best_cost = cand_cost
                    best_routes = [r[:] for r in candidate]

            temp *= self.cooling_rate

        lines: List[TransitLine] = []
        for lid, route in enumerate(best_routes):
            if len(route) >= 2:
                lines.append(
                    TransitLine(id=lid, station_ids=route, is_loop=(len(route) >= 4))
                )
        return lines
