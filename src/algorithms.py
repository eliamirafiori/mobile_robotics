"""
algorithms.py — Decentralized Swarm Coverage Algorithm Registry
===============================================================
Use this file purely to select existing algorithms and implement new ones.
Register any new algorithm with `@register_algorithm("name")`:

    @register_algorithm("my_algo")
    def my_algo(ego: DroneState, peers: List[DroneState], grid: CoverageGrid) -> np.ndarray:
        ...
        return np.array([x, y, 2.4])
"""

import heapq
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from sim_core import CoverageGrid, DroneState, apply_obstacle_clearance

AlgoFn = Callable[[DroneState, List[DroneState], CoverageGrid], np.ndarray]
ALGORITHMS: Dict[str, AlgoFn] = {}


def register_algorithm(name: str):
    """Registers a coverage planning function under `name`."""

    def decorator(fn: AlgoFn) -> AlgoFn:
        ALGORITHMS[name] = fn
        return fn

    return decorator


def list_algorithms() -> List[str]:
    """Returns all registered algorithm names."""
    return list(ALGORITHMS.keys())


def get_algorithm(name: str) -> AlgoFn:
    """Fetches a registered algorithm function by name."""
    if name not in ALGORITHMS:
        raise KeyError(
            f"Unknown algorithm '{name}'. Available: {', '.join(list_algorithms())}"
        )
    return ALGORITHMS[name]


def select_algorithms(names: Optional[List[str]] = None) -> Dict[str, AlgoFn]:
    """Returns a subset of registered algorithms (or all coverage algorithms if `None`)."""
    if not names:
        return {k: v for k, v in ALGORITHMS.items() if k != "charge_test"}
    return {name: get_algorithm(name) for name in names}


# =====================================================================
# SHARED COOPERATIVE & DISTANCE-AWARE BATTERY CONTROLLER
# =====================================================================

# Persistent per-drone memory across simulation ticks (auto-resets per episode)
_BATTERY_MEMORY: Dict[int, dict] = {}

# Cached obstacle-aware path distance fields from every free cell to each charging pad
_PAD_DIST_CACHE: Dict[tuple, np.ndarray] = {}

_CARDINAL_AND_DIAG = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 1.41421356),
    (-1, 1, 1.41421356),
    (1, -1, 1.41421356),
    (1, 1, 1.41421356),
)


def _get_pad_distance_field(grid: CoverageGrid) -> np.ndarray:
    """
    Computes and caches an `(num_pads, num_cells)` matrix of shortest navigable
    path distances (in meters) around walls and obstacles to each charging station.
    """
    pads = grid.charging_stations
    n_pads = len(pads)
    if n_pads == 0:
        return np.empty((0, grid.num_cells), dtype=np.float64)

    cache_key = (
        round(float(grid.size), 3),
        int(grid.resolution),
        int(np.sum(grid.free_cells)),
        tuple(np.round(pads.ravel(), 3).tolist()),
    )
    cached = _PAD_DIST_CACHE.get(cache_key)
    if cached is not None:
        return cached

    res = grid.resolution
    cell_size = float(grid.cell_size)
    walkable = grid.free_cells.reshape(res, res)
    euclid_all = np.linalg.norm(
        pads[:, None, :] - grid.cell_centers[None, :, :], axis=2
    )
    dist_field = np.full((n_pads, grid.num_cells), np.inf, dtype=np.float64)

    for p_idx in range(n_pads):
        seed_cells = np.where(
            grid.free_cells
            & (euclid_all[p_idx] <= max(grid.pad_radius, cell_size * 1.2))
        )[0]
        if len(seed_cells) == 0:
            seed_cells = np.array([int(np.argmin(euclid_all[p_idx]))], dtype=np.int64)

        heap: List[Tuple[float, int, int]] = []
        for idx in seed_cells:
            d0 = float(euclid_all[p_idx, idx])
            dist_field[p_idx, idx] = d0
            heapq.heappush(heap, (d0, int(idx // res), int(idx % res)))

        while heap:
            cur_d, r, c = heapq.heappop(heap)
            flat_idx = r * res + c
            if cur_d > dist_field[p_idx, flat_idx]:
                continue
            for dr, dc, step_mult in _CARDINAL_AND_DIAG:
                nr, nc = r + dr, c + dc
                if 0 <= nr < res and 0 <= nc < res and walkable[nr, nc]:
                    if (
                        dr != 0
                        and dc != 0
                        and not (walkable[r + dr, c] and walkable[r, c + dc])
                    ):
                        continue
                    n_flat = nr * res + nc
                    nd = cur_d + step_mult * cell_size
                    if nd < dist_field[p_idx, n_flat]:
                        dist_field[p_idx, n_flat] = nd
                        heapq.heappush(heap, (nd, nr, nc))

        # Fallback for any isolated cell
        unreachable = ~np.isfinite(dist_field[p_idx])
        if np.any(unreachable):
            dist_field[p_idx, unreachable] = euclid_all[p_idx, unreachable] * 1.35

    if len(_PAD_DIST_CACHE) > 32:
        _PAD_DIST_CACHE.clear()
    _PAD_DIST_CACHE[cache_key] = dist_field
    return dist_field


def _query_pad_path_distances(xy: np.ndarray, grid: CoverageGrid) -> np.ndarray:
    """Returns navigable path distances (m) from `xy` to all charging stations."""
    dist_field = _get_pad_distance_field(grid)
    if dist_field.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    r, c = grid.xy_to_rc(xy)
    cell_idx = r * grid.resolution + c
    if grid.free_cells[cell_idx]:
        offset = float(np.linalg.norm(grid.cell_centers[cell_idx] - xy))
        return dist_field[:, cell_idx] + offset

    free_idx = np.where(grid.free_cells)[0]
    if len(free_idx) == 0:
        return np.linalg.norm(grid.charging_stations - xy, axis=1)
    dists_to_free = np.linalg.norm(grid.cell_centers[free_idx] - xy, axis=1)
    best_k = int(np.argmin(dists_to_free))
    return dist_field[:, free_idx[best_k]] + float(dists_to_free[best_k])


def _compute_rtb_energy_required(
    path_dist_m: float, grid: CoverageGrid, pad_contention: int = 0
) -> float:
    """
    Estimates battery % needed to travel `path_dist_m` to a pad, descend, and land
    safely without depleting in mid-air.
    Matches `sim_core.py` physics: v_cruise ~ 1.35 m/s, drain ~ 5.2%/s / scale.
    """
    scale = max(1.0, float(grid.size) / 16.0)
    drain_per_sec = 5.2 / scale
    transit_and_landing_sec = (path_dist_m / 1.35) + 1.85
    # Extra hover buffer if multiple drones are sharing or queued for the same pad
    queue_buffer = 3.5 * max(0, pad_contention)
    safety_margin = 8.5 + queue_buffer
    return float(transit_and_landing_sec * drain_per_sec + safety_margin)


def _get_or_reset_battery_memory(ego: DroneState, grid: CoverageGrid) -> dict:
    """Fetches per-drone RTB memory, resetting cleanly whenever a new episode starts."""
    grid_sig = (
        round(float(grid.size), 3),
        int(grid.resolution),
        int(grid.total_free_cells),
        tuple(np.round(grid.charging_stations.ravel(), 3).tolist()),
    )
    mem = _BATTERY_MEMORY.get(ego.id)
    new_episode = (
        mem is None
        or mem["grid_sig"] != grid_sig
        or ego.energy_used < 0.25
        or (not ego.is_charging and ego.battery > mem["last_battery"] + 10.0)
    )
    if new_episode:
        mem = {
            "grid_sig": grid_sig,
            "last_battery": float(ego.battery),
            "assigned_pad_idx": None,
            "remembered_pad_dist": 0.0,
            "remembered_rtb_energy": 30.0,
            "rtb_committed": False,
            "target_charge_pct": 92.0,
            "mode": "explore",
        }
        _BATTERY_MEMORY[ego.id] = mem
    mem["last_battery"] = float(ego.battery)
    return mem


def manage_battery_rtb(
    ego: DroneState,
    peers_or_grid,
    grid: Optional[CoverageGrid] = None,
    low_thresh: float = 25.0,
    resume_thresh: float = 92.0,
) -> Optional[np.ndarray]:
    """
    Cooperative, Distance-Aware Return-To-Base (RTB) Battery Manager:
    1. Remembers navigable path distance and required transit energy to the chosen pad
       so drones never die while rushing back to recharge.
    2. Compares active swarm battery margins (`battery - rtb_energy_needed`) and
       proactively staggers charging onto free pads before multiple drones deplete
       simultaneously and compete for limited pads.
    3. Uses hysteresis latching, early pad yielding for critical peers, and
       deconflicted pad landing slots to eliminate docking chattering.
    """
    # Support both (ego, peers, grid, ...) and legacy (ego, grid, ...) call signatures
    if isinstance(peers_or_grid, CoverageGrid) and grid is None:
        grid = peers_or_grid
        peers: List[DroneState] = []
    else:
        peers = list(peers_or_grid) if peers_or_grid is not None else []

    if grid is None or not grid.battery_enabled or len(grid.charging_stations) == 0:
        return None
    if not ego.active:
        return None

    mem = _get_or_reset_battery_memory(ego, grid)
    n_pads = len(grid.charging_stations)
    active_drones = [ego] + [p for p in peers if p.active and p.id != ego.id]
    n_active = len(active_drones)

    # 1. Compute obstacle-aware path distances to all charging pads for every active drone
    all_path_dists: Dict[int, np.ndarray] = {
        d.id: _query_pad_path_distances(d.pos[:2], grid) for d in active_drones
    }
    ego_path_dists = all_path_dists[ego.id]

    # Estimate current pad occupancy/commitments from known peer states & memory
    pad_load = np.zeros(n_pads, dtype=int)
    busy_drone_ids = set()
    for p in active_drones:
        if p.id == ego.id:
            continue
        p_mem = _BATTERY_MEMORY.get(p.id)
        p_nearest_pad = int(np.argmin(all_path_dists[p.id]))
        p_rtb_req = _compute_rtb_energy_required(
            float(all_path_dists[p.id][p_nearest_pad]), grid
        )
        p_is_busy = (
            p.is_charging
            or (p.pos[2] < 1.0 and p.battery < 90.0)
            or (p_mem is not None and p_mem.get("rtb_committed", False))
            or (p.battery <= p_rtb_req + 2.0)
        )
        if p_is_busy:
            busy_drone_ids.add(p.id)
            chosen_p = (
                p_mem["assigned_pad_idx"]
                if (p_mem is not None and p_mem.get("assigned_pad_idx") is not None)
                else p_nearest_pad
            )
            if 0 <= chosen_p < n_pads:
                pad_load[chosen_p] += 1

    # 2. Select & remember the optimal charging pad (balancing path distance & queue load)
    euclid_dists = np.linalg.norm(grid.charging_stations - ego.pos[:2], axis=1)
    nearest_euclid_idx = int(np.argmin(euclid_dists))
    already_docking = (
        (float(euclid_dists[nearest_euclid_idx]) < grid.pad_radius + 0.15)
        and (ego.pos[2] < 1.0)
        and (ego.battery < mem["target_charge_pct"])
    )

    if ego.is_charging or already_docking:
        pad_idx = nearest_euclid_idx
    else:
        pad_costs = ego_path_dists + 6.5 * pad_load
        best_pad_idx = int(np.argmin(pad_costs))
        prev_pad = mem["assigned_pad_idx"]
        if (
            mem["rtb_committed"]
            and prev_pad is not None
            and 0 <= prev_pad < n_pads
            and pad_costs[prev_pad] <= pad_costs[best_pad_idx] + 5.0
        ):
            pad_idx = prev_pad
        else:
            pad_idx = best_pad_idx

    mem["assigned_pad_idx"] = pad_idx
    remembered_dist = float(ego_path_dists[pad_idx])
    rtb_energy_needed = max(
        low_thresh * 0.65,
        _compute_rtb_energy_required(
            remembered_dist, grid, pad_contention=int(pad_load[pad_idx])
        ),
    )
    mem["remembered_pad_dist"] = remembered_dist
    mem["remembered_rtb_energy"] = rtb_energy_needed

    # 3. Compare battery margins across all active drones to decide critical vs proactive RTB
    surpluses: Dict[int, float] = {}
    for d in active_drones:
        if d.id == ego.id:
            surpluses[d.id] = float(d.battery) - rtb_energy_needed
        else:
            d_min_dist = float(np.min(all_path_dists[d.id]))
            d_req = max(
                low_thresh * 0.65, _compute_rtb_energy_required(d_min_dist, grid)
            )
            surpluses[d.id] = float(d.battery) - d_req

    my_surplus = surpluses[ego.id]
    n_busy_chargers = len(busy_drone_ids)

    # Check if any active teammate is critically low while all pads are currently full
    peer_critical_waiting = any(
        (d.id != ego.id) and (d.id not in busy_drone_ids) and (surpluses[d.id] <= 3.0)
        for d in active_drones
    )

    # Dynamic release threshold: release early if yielding to a dying peer or finishing map
    cov_pct = grid.combined_coverage_pct
    if ego.is_charging or already_docking:
        if peer_critical_waiting and n_busy_chargers >= n_pads and ego.battery >= 68.0:
            mem["target_charge_pct"] = 68.0
        elif cov_pct >= 95.0 and ego.battery >= max(62.0, rtb_energy_needed + 22.0):
            mem["target_charge_pct"] = max(62.0, rtb_energy_needed + 22.0)
    else:
        mem["target_charge_pct"] = (
            max(65.0, rtb_energy_needed + 25.0) if cov_pct >= 94.0 else resume_thresh
        )

    # Evaluate whether `ego` should initiate RTB now
    critical_rtb = my_surplus <= 0.0

    proactive_rtb = False
    if (
        not critical_rtb
        and n_active > 1
        and n_busy_chargers < n_pads
        and cov_pct < 96.0
    ):
        # Measure fleet congestion and how tightly clustered peer battery levels are
        congestion_ratio = n_active / max(1, n_pads)
        close_battery_peers = sum(
            1
            for d in active_drones
            if d.id != ego.id
            and d.id not in busy_drone_ids
            and abs(float(d.battery) - float(ego.battery)) <= 16.0
        )
        proactive_window = min(
            28.0,
            9.0 * max(0.0, congestion_ratio - 1.0) + 5.5 * close_battery_peers,
        )

        # Rank non-charging active drones by battery margin (lowest surplus goes first)
        uncommitted = [
            d for d in active_drones if d.id == ego.id or d.id not in busy_drone_ids
        ]
        uncommitted.sort(key=lambda d: (surpluses[d.id], float(d.battery), d.id))
        my_urgency_rank = next(
            (idx for idx, d in enumerate(uncommitted) if d.id == ego.id),
            len(uncommitted),
        )
        free_pad_slots = max(0, n_pads - n_busy_chargers)

        if my_surplus <= proactive_window and my_urgency_rank < free_pad_slots:
            proactive_rtb = True

    # 4. Hysteresis latch: stay committed until target_charge_pct is reached
    if (
        ego.is_charging
        or already_docking
        or critical_rtb
        or proactive_rtb
        or (mem["rtb_committed"] and ego.battery < mem["target_charge_pct"])
    ):
        mem["rtb_committed"] = True
        if ego.is_charging or already_docking:
            mem["mode"] = "charging"
        elif critical_rtb:
            mem["mode"] = "critical_rtb"
        elif proactive_rtb:
            mem["mode"] = "proactive_stagger"
    else:
        mem["rtb_committed"] = False
        mem["assigned_pad_idx"] = None
        mem["mode"] = "explore"
        return None

    # 5. Compute deconflicted landing slot on the chosen pad so drones never collide on pad
    pad_xy = grid.charging_stations[pad_idx]
    slot_offsets = np.array(
        [[0.0, 0.0], [0.34, 0.0], [-0.34, 0.0], [0.0, 0.34], [0.0, -0.34]],
        dtype=np.float64,
    )
    if pad_load[pad_idx] == 0 and not (ego.is_charging or already_docking):
        slot_xy = pad_xy
    else:
        slot_xy = pad_xy + slot_offsets[(ego.id % 4) + 1]

    horiz_dist = float(np.linalg.norm(slot_xy - ego.pos[:2]))
    target_z = 0.08 if horiz_dist < 0.72 else 2.4
    return np.array([float(slot_xy[0]), float(slot_xy[1]), target_z])


def _active_exploring_peers(peers: List[DroneState]) -> List[DroneState]:
    """Filters out docked/charging peers so airborne drones cover their territory."""
    return [
        p for p in peers if p.active and not p.is_charging and float(p.pos[2]) >= 0.85
    ]


# =====================================================================
# REGISTERED COVERAGE ALGORITHMS
# =====================================================================


@register_algorithm("voronoi")
def voronoi_coverage(
    ego: DroneState, peers: List[DroneState], grid: CoverageGrid
) -> np.ndarray:
    """
    Scale-Invariant Dynamic Voronoi Partitioning + Local Sweep:
    1. Claims all traversable cells closer to `ego` than to any active peer.
    2. Caps centroid pull to <= 0.5m so drones can reach outer walls on any arena size.
    """
    pts = grid.cell_centers
    unc = grid.drone_belief_uncertainty[ego.id]

    ego_dists = np.linalg.norm(pts - ego.pos[:2], axis=1)
    my_zone = grid.free_cells.copy()
    for p in peers:
        if p.active and p.id != ego.id:
            peer_dists = np.linalg.norm(pts - p.pos[:2], axis=1)
            my_zone &= ego_dists <= peer_dists

    if not np.any(my_zone):
        my_zone = grid.free_cells.copy()

    zone_pts = pts[my_zone]
    zone_unc = unc[my_zone]
    zone_dists = ego_dists[my_zone]

    centroid = np.average(zone_pts, axis=0, weights=(zone_unc**3) + 1e-5)
    prev_dist = np.linalg.norm(zone_pts - ego.target[:2], axis=1)
    hysteresis = 0.35 * np.exp(-prev_dist / max(1.5, grid.cell_size * 2.0))
    scores = (zone_unc**2) / (0.35 * zone_dists + 1.0) + hysteresis
    sweep_pt = zone_pts[int(np.argmax(scores))]

    pull_vec = centroid - sweep_pt
    pull_norm = float(np.linalg.norm(pull_vec))
    if pull_norm > 0.5:
        pull_vec = pull_vec * (0.5 / pull_norm)

    target_xy = apply_obstacle_clearance(sweep_pt + pull_vec, grid)
    return np.array([float(target_xy[0]), float(target_xy[1]), 2.4])


@register_algorithm("frontier")
def frontier_coverage(
    ego: DroneState, peers: List[DroneState], grid: CoverageGrid
) -> np.ndarray:
    """
    Scale-Invariant Cooperative Information-Gain Frontier Exploration:
    Breaks uncertainty ties across the arena before subsampling 80 frontier candidates.
    """
    pts = grid.cell_centers
    unc = grid.drone_belief_uncertainty[ego.id]
    free = grid.free_cells

    unvisited = (unc > 0.25) & free
    if not np.any(unvisited):
        unvisited = free.copy()

    cand_idx = np.where(unvisited)[0]
    if len(cand_idx) > 80:
        rng = np.random.default_rng(seed=ego.id + int(np.sum(unvisited)))
        jittered_unc = unc[cand_idx] + rng.uniform(0.0, 1e-3, size=len(cand_idx))
        cand_idx = cand_idx[np.argsort(jittered_unc)[-80:]]

    cands = pts[cand_idx]
    free_pts = pts[free]
    free_unc = unc[free]

    dists_matrix = np.linalg.norm(cands[:, None, :] - free_pts[None, :, :], axis=2)
    info_gain = np.sum((dists_matrix <= 2.0) * free_unc[None, :], axis=1)

    ego_dists = np.linalg.norm(cands - ego.pos[:2], axis=1)
    prev_dists = np.linalg.norm(cands - ego.target[:2], axis=1)
    momentum = 2.0 * np.exp(-prev_dists / max(1.5, grid.cell_size * 2.0))

    repel_sigma_sq = max(5.0, (grid.size * 0.15) ** 2)
    penalty = np.zeros(len(cands))
    for p in peers:
        if p.active and p.id != ego.id:
            p_dists = np.linalg.norm(cands - p.pos[:2], axis=1)
            t_dists = np.linalg.norm(cands - p.target[:2], axis=1)
            penalty += np.where(p_dists < ego_dists, 6.0, 0.0)
            penalty += 12.0 * np.exp(-(t_dists**2) / repel_sigma_sq)

    utility = (1.5 * info_gain) - (0.85 * ego_dists) + momentum - penalty
    best_xy = apply_obstacle_clearance(cands[int(np.argmax(utility))], grid)
    return np.array([float(best_xy[0]), float(best_xy[1]), 2.4])


@register_algorithm("patrol")
def sector_patrol_coverage(
    ego: DroneState, peers: List[DroneState], grid: CoverageGrid
) -> np.ndarray:
    """
    Scale-Invariant Minimalist Decentralized Patrol:
    1. Locks onto current target while farther than `step_radius` and unvisited.
    2. Filters unvisited free cells beyond `step_radius`.
    3. Scores by negative distance + tiny sweep tie-breaker.
    4. Repels from active peers within 25% of arena width.
    """
    pts = grid.cell_centers
    unc = grid.drone_belief_uncertainty[ego.id]
    step_radius = max(0.8, grid.cell_size * 1.2)

    dist_to_target = float(np.linalg.norm(ego.target[:2] - ego.pos[:2]))
    nearest_cell = int(np.argmin(np.linalg.norm(pts - ego.target[:2], axis=1)))
    if (
        dist_to_target > step_radius
        and grid.free_cells[nearest_cell]
        and unc[nearest_cell] > 0.25
    ):
        return np.array([float(ego.target[0]), float(ego.target[1]), 2.4])

    ego_dists_all = np.linalg.norm(pts - ego.pos[:2], axis=1)
    unvisited = (unc > 0.25) & grid.free_cells & (ego_dists_all > step_radius)
    if not np.any(unvisited):
        unvisited = (unc > 0.25) & grid.free_cells
    if not np.any(unvisited):
        return np.array([float(ego.pos[0]), float(ego.pos[1]), 2.4])

    cands = pts[unvisited]
    ego_dists = ego_dists_all[unvisited]

    tie_breaker = 1e-2 * (cands[:, 0] + 0.1 * cands[:, 1])
    score = -ego_dists + tie_breaker

    repel_radius = max(4.0, grid.size * 0.25)
    for p in peers:
        if p.active and p.id != ego.id:
            peer_dists = np.linalg.norm(cands - p.pos[:2], axis=1)
            score -= 8.0 * np.maximum(0.0, 1.0 - (peer_dists / repel_radius))

    best_xy = apply_obstacle_clearance(cands[int(np.argmax(score))], grid)
    return np.array([float(best_xy[0]), float(best_xy[1]), 2.4])


# =====================================================================
# ERGODIC SPECTRAL & INFORMATION-GAIN CACHE HELPERS
# =====================================================================

# Stores each drone's running Fourier trajectory statistics across ticks.
_DRONE_ERGODIC_MEMORY: Dict[int, dict] = {}


def _build_fourier_basis(
    num_modes: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create 2D frequency pairs (k1, k2), Sobolev weights, and norm scales."""
    grid_k1, grid_k2 = np.meshgrid(
        np.arange(num_modes), np.arange(num_modes), indexing="ij"
    )
    mode_x = grid_k1.ravel().astype(np.float64)
    mode_y = grid_k2.ravel().astype(np.float64)

    # Low frequencies get higher weights so drones cover large regions first.
    sobolev_weights = (1.0 + mode_x**2 + mode_y**2) ** (-1.5)

    # Orthonormalization constants h_k for cosine functions on [0, 1]^2.
    norm_x = np.where(mode_x == 0, 1.0, 0.5)
    norm_y = np.where(mode_y == 0, 1.0, 0.5)
    norm_factors = np.sqrt(norm_x * norm_y)

    return mode_x, mode_y, sobolev_weights, norm_factors


def _normalize_points(
    points: np.ndarray, arena_min: np.ndarray, arena_span: np.ndarray
) -> np.ndarray:
    """Map world coordinates into the unit square [0, 1]^2."""
    return np.clip((points - arena_min) / arena_span, 0.0, 1.0)


def _evaluate_basis_at_point(
    norm_xy: np.ndarray,
    mode_x: np.ndarray,
    mode_y: np.ndarray,
    norm_factors: np.ndarray,
) -> np.ndarray:
    """Evaluate all 2D cosine basis functions at one normalized point."""
    cos_x = np.cos(mode_x * np.pi * norm_xy[0])
    cos_y = np.cos(mode_y * np.pi * norm_xy[1])
    return (cos_x * cos_y) / norm_factors


def _update_drone_memory(
    drone_id: int,
    num_cells: int,
    mean_uncertainty: float,
    swarm_basis: np.ndarray,
) -> np.ndarray:
    """Update the exponential moving average c_k(t) of swarm coverage."""
    memory = _DRONE_ERGODIC_MEMORY.get(drone_id)
    episode_restarted = (
        memory is None
        or memory["num_cells"] != num_cells
        or mean_uncertainty > memory["last_uncertainty"] + 0.15
    )

    if episode_restarted:
        memory = {
            "num_cells": num_cells,
            "trajectory_coeffs": np.zeros_like(swarm_basis),
            "step_count": 0,
            "last_uncertainty": mean_uncertainty,
        }
        _DRONE_ERGODIC_MEMORY[drone_id] = memory

    memory["last_uncertainty"] = mean_uncertainty
    memory["step_count"] += 1

    # Use exact average for the first 20 steps, then a 5% sliding blend.
    alpha = max(0.05, 1.0 / memory["step_count"])
    old_coeffs = memory["trajectory_coeffs"]
    memory["trajectory_coeffs"] = (1.0 - alpha) * old_coeffs + (alpha * swarm_basis)
    return memory["trajectory_coeffs"]


# =====================================================================
# REGISTERED COVERAGE ALGORITHMS (BASE + BATTERY-AWARE)
# =====================================================================


@register_algorithm("ergodic_basic")
def simple_ergodic_coverage(
    ego: DroneState, peers: List[DroneState], grid: CoverageGrid
) -> np.ndarray:
    """Compute the next 3D waypoint using Spectral Multiscale Coverage."""
    all_cells = grid.cell_centers
    free_mask = grid.free_cells
    if not np.any(free_mask):
        return np.array([float(ego.pos[0]), float(ego.pos[1]), 2.4])

    # 1. Compute arena bounding box to normalize coordinates into [0, 1]^2.
    half_cell = 0.5 * grid.cell_size
    arena_min = all_cells.min(axis=0) - half_cell
    arena_max = all_cells.max(axis=0) + half_cell
    arena_span = np.maximum(arena_max - arena_min, 1e-6)

    mode_x, mode_y, sobolev_weights, norm_factors = _build_fourier_basis(num_modes=6)

    # 2. Build target probability distribution phi(x) from unvisited cells.
    free_points = all_cells[free_mask]
    cell_uncertainty = np.maximum(0.0, grid.drone_belief_uncertainty[ego.id][free_mask])
    raw_weights = np.where(cell_uncertainty > 0.25, cell_uncertainty, 1e-3)
    target_density = raw_weights / np.sum(raw_weights)

    # 3. Project target density onto the Fourier basis to get phi_k.
    norm_free_points = _normalize_points(free_points, arena_min, arena_span)
    basis_matrix = (
        np.cos(mode_x[:, None] * np.pi * norm_free_points[None, :, 0])
        * np.cos(mode_y[:, None] * np.pi * norm_free_points[None, :, 1])
        / norm_factors[:, None]
    )
    target_coeffs = basis_matrix @ target_density

    # 4. Update joint swarm trajectory statistics c_k(t).
    active_positions = [ego.pos[:2]] + [
        peer.pos[:2] for peer in peers if peer.active and peer.id != ego.id
    ]
    swarm_basis = np.zeros_like(sobolev_weights)
    for pos in active_positions:
        norm_pos = _normalize_points(pos, arena_min, arena_span)
        swarm_basis += _evaluate_basis_at_point(norm_pos, mode_x, mode_y, norm_factors)
    swarm_basis /= len(active_positions)

    trajectory_coeffs = _update_drone_memory(
        drone_id=ego.id,
        num_cells=len(all_cells),
        mean_uncertainty=float(np.mean(cell_uncertainty)),
        swarm_basis=swarm_basis,
    )

    # 5. Compute the spatial gradient of the ergodic metric at ego.pos.
    norm_ego = _normalize_points(ego.pos[:2], arena_min, arena_span)
    freq_x = mode_x * np.pi
    freq_y = mode_y * np.pi

    df_dx = (
        -(freq_x / (norm_factors * arena_span[0]))
        * np.sin(freq_x * norm_ego[0])
        * np.cos(freq_y * norm_ego[1])
    )
    df_dy = (
        -(freq_y / (norm_factors * arena_span[1]))
        * np.cos(freq_x * norm_ego[0])
        * np.sin(freq_y * norm_ego[1])
    )
    basis_gradients = np.column_stack([df_dx, df_dy])

    coeff_error = sobolev_weights * (trajectory_coeffs - target_coeffs)
    ergodic_grad = coeff_error @ basis_gradients

    # 6. Step along the negative gradient to reduce the ergodic metric.
    grad_norm = float(np.linalg.norm(ergodic_grad))
    if grad_norm > 1e-9:
        move_dir = -ergodic_grad / grad_norm
    else:
        best_cell = free_points[int(np.argmax(cell_uncertainty))]
        fallback_vec = best_cell - ego.pos[:2]
        move_dir = fallback_vec / max(float(np.linalg.norm(fallback_vec)), 1e-6)

    step_distance = max(1.5, grid.cell_size * 2.0)
    raw_waypoint = ego.pos[:2] + step_distance * move_dir
    safe_waypoint = apply_obstacle_clearance(raw_waypoint, grid)
    return np.array([float(safe_waypoint[0]), float(safe_waypoint[1]), 2.4])


@register_algorithm("battery_patrol")
def battery_aware_patrol(
    ego: DroneState, peers: List[DroneState], grid: CoverageGrid
) -> np.ndarray:
    """Battery-aware patrol with cooperative, distance-aware RTB charging."""
    charge_wp = manage_battery_rtb(
        ego, peers, grid, low_thresh=25.0, resume_thresh=92.0
    )
    if charge_wp is not None:
        return charge_wp
    return sector_patrol_coverage(ego, _active_exploring_peers(peers), grid)


@register_algorithm("battery_voronoi")
def battery_aware_voronoi(
    ego: DroneState, peers: List[DroneState], grid: CoverageGrid
) -> np.ndarray:
    """Battery-aware Voronoi with cooperative, distance-aware RTB charging."""
    charge_wp = manage_battery_rtb(
        ego, peers, grid, low_thresh=25.0, resume_thresh=92.0
    )
    if charge_wp is not None:
        return charge_wp
    return voronoi_coverage(ego, _active_exploring_peers(peers), grid)


@register_algorithm("battery_frontier")
def battery_aware_frontier(
    ego: DroneState, peers: List[DroneState], grid: CoverageGrid
) -> np.ndarray:
    """Battery-aware frontier exploration with cooperative, distance-aware RTB charging."""
    charge_wp = manage_battery_rtb(
        ego, peers, grid, low_thresh=25.0, resume_thresh=92.0
    )
    if charge_wp is not None:
        return charge_wp
    return frontier_coverage(ego, _active_exploring_peers(peers), grid)


@register_algorithm("battery_ergodic")
def battery_aware_ergodic(
    ego: DroneState, peers: List[DroneState], grid: CoverageGrid
) -> np.ndarray:
    """Battery-aware spectral ergodic coverage with cooperative, distance-aware RTB charging."""
    charge_wp = manage_battery_rtb(
        ego, peers, grid, low_thresh=25.0, resume_thresh=92.0
    )
    if charge_wp is not None:
        return charge_wp
    return simple_ergodic_coverage(ego, _active_exploring_peers(peers), grid)


@register_algorithm("charge_test")
def charge_shuttle(
    ego: DroneState, _peers: List[DroneState], grid: CoverageGrid
) -> np.ndarray:
    """Diagnostic shuttle that exclusively exercises docking and recharging on pads."""
    if len(grid.charging_stations) == 0:
        return np.array([float(ego.pos[0]), float(ego.pos[1]), 2.4])

    n_pads = len(grid.charging_stations)
    pad = grid.charging_stations[ego.id % n_pads]
    offsets = np.array([[0.35, 0.0], [-0.35, 0.0], [0.0, 0.35], [0.0, -0.35]])
    offset = offsets[(ego.id // n_pads) % len(offsets)]
    landing_xy = pad + offset
    cruise_xy = pad + np.array([0.0, 2.5]) + offset

    horiz = float(np.linalg.norm(landing_xy - ego.pos[:2]))
    already_docking = (horiz < 1.0) and (ego.pos[2] < 1.0) and (ego.battery < 98.0)
    if (
        (ego.battery <= 60.0)
        or (ego.is_charging and ego.battery < 98.0)
        or already_docking
    ):
        target_z = 0.08 if horiz < 0.6 else 2.4
        return np.array([float(landing_xy[0]), float(landing_xy[1]), target_z])

    return np.array([float(cruise_xy[0]), float(cruise_xy[1]), 2.4])
