"""
=============================================================
  EMERGENCY EVACUATION PATH PLANNER
  KL University — CFAI Project 2
  Covers: CO1, CO2, CO3, CO4, CO5, CO6
  Output: Terminal only (VS Code)
=============================================================
"""

import heapq
import time
import math
import random
from dataclasses import dataclass, field
from typing import Optional
from collections import deque

# ─────────────────────────────────────────────────────────────
# CO1 — GRAPH SETUP (PEAS + Data Structures + Dataclasses)
# ─────────────────────────────────────────────────────────────

@dataclass
class Room:
    name: str
    x: float   # position for heuristic
    y: float
    is_exit: bool = False
    on_fire: bool = False
    smoke_level: float = 0.0   # 0.0 = clear, 1.0 = heavy smoke

@dataclass(order=True)
class PathNode:
    cost: float
    name: str = field(compare=False)
    path: list = field(default_factory=list, compare=False)
    time_sec: float = field(default=0.0, compare=False)


# Building graph: adjacency list {room: [(neighbor, weight_seconds)]}
ROOMS: dict[str, Room] = {
    "Room101":   Room("Room101",   0, 0),
    "Room102":   Room("Room102",   1, 0),
    "Room103":   Room("Room103",   2, 0),
    "Corridor1": Room("Corridor1", 1, 1),
    "Corridor2": Room("Corridor2", 2, 1),
    "Stairwell": Room("Stairwell", 1, 2),
    "Lobby":     Room("Lobby",     1, 3),
    "ExitA":     Room("ExitA",     0, 4, is_exit=True),
    "ExitB":     Room("ExitB",     2, 4, is_exit=True),
    "ExitC":     Room("ExitC",     1, 4, is_exit=True),
}

GRAPH: dict[str, list[tuple[str, float]]] = {
    "Room101":   [("Corridor1", 10), ("Room102", 8)],
    "Room102":   [("Room101", 8),    ("Corridor1", 6), ("Room103", 7)],
    "Room103":   [("Room102", 7),    ("Corridor2", 5)],
    "Corridor1": [("Room101", 10),   ("Room102", 6),   ("Stairwell", 12), ("Lobby", 15)],
    "Corridor2": [("Room103", 5),    ("Stairwell", 10), ("ExitB", 20)],
    "Stairwell": [("Corridor1", 12), ("Corridor2", 10), ("Lobby", 8)],
    "Lobby":     [("Corridor1", 15), ("Stairwell", 8),  ("ExitA", 5), ("ExitC", 5)],
    "ExitA":     [("Lobby", 5)],
    "ExitB":     [("Corridor2", 20)],
    "ExitC":     [("Lobby", 5)],
}

# ─────────────────────────────────────────────────────────────
# TRACE LOGGER (CO1)
# ─────────────────────────────────────────────────────────────

def log(msg: str, indent: int = 0):
    prefix = "    " * indent
    print(f"{prefix}{msg}")

def separator(char="─", length=60):
    print(char * length)

# ─────────────────────────────────────────────────────────────
# CO5 — PROBABILISTIC REASONING (Bayes Rule)
# ─────────────────────────────────────────────────────────────

def bayes_safe_probability(room: Room) -> float:
    """
    P(safe | smoke) = P(smoke | safe) * P(safe) / P(smoke)
    Simple Bayesian network: fire → smoke → path_blocked
    """
    p_safe_prior = 0.85
    p_smoke_given_safe = 0.05
    p_smoke_given_danger = 0.95
    p_smoke = room.smoke_level

    # Posterior: P(safe | observed smoke level)
    p_obs_given_safe   = 1 - (p_smoke * p_smoke_given_danger)
    p_obs_given_danger = p_smoke * p_smoke_given_danger

    numerator   = p_obs_given_safe * p_safe_prior
    denominator = numerator + p_obs_given_danger * (1 - p_safe_prior)
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 3)


def is_path_blocked(room_name: str, blocked_set: set) -> bool:
    return room_name in blocked_set or ROOMS[room_name].on_fire


# ─────────────────────────────────────────────────────────────
# CO3 — CONSTRAINT SATISFACTION (CSP)
# ─────────────────────────────────────────────────────────────

def csp_check(path: list[str], blocked_set: set) -> tuple[bool, str]:
    """
    Constraints:
      1. No node on fire
      2. No node in blocked set
      3. Smoke level must be < 0.7 (forward checking)
    Returns (valid, reason_if_failed)
    """
    for node in path:
        room = ROOMS[node]
        if room.on_fire:
            return False, f"{node} is ON FIRE"
        if node in blocked_set:
            return False, f"{node} is BLOCKED (crowd/obstacle)"
        if room.smoke_level >= 0.7:
            return False, f"{node} has HEAVY SMOKE (level={room.smoke_level})"
    return True, "OK"


# ─────────────────────────────────────────────────────────────
# CO2 — SEARCH ALGORITHMS
# ─────────────────────────────────────────────────────────────

def heuristic(a: str, b: str) -> float:
    """Euclidean distance heuristic (admissible)."""
    ra, rb = ROOMS[a], ROOMS[b]
    return math.sqrt((ra.x - rb.x)**2 + (ra.y - rb.y)**2) * 5  # scaled to seconds


def bfs(start: str, blocked: set) -> Optional[list[str]]:
    """BFS — shortest path by hops (CO2)."""
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        node = path[-1]
        if ROOMS[node].is_exit:
            return path
        for neighbor, _ in GRAPH.get(node, []):
            if neighbor not in visited and not is_path_blocked(neighbor, blocked):
                visited.add(neighbor)
                queue.append(path + [neighbor])
    return None


def ucs(start: str, blocked: set) -> Optional[PathNode]:
    """UCS — lowest cost path (CO2)."""
    pq = [PathNode(0.0, start, [start], 0.0)]
    visited = {}
    while pq:
        node = heapq.heappop(pq)
        if node.name in visited:
            continue
        visited[node.name] = node.cost
        if ROOMS[node.name].is_exit:
            return node
        for neighbor, weight in GRAPH.get(node.name, []):
            if neighbor not in visited and not is_path_blocked(neighbor, blocked):
                heapq.heappush(pq, PathNode(
                    node.cost + weight,
                    neighbor,
                    node.path + [neighbor],
                    node.time_sec + weight
                ))
    return None


def astar(start: str, goal_name: str, blocked: set) -> Optional[PathNode]:
    """A* — optimal path with heuristic (CO2)."""
    pq = [PathNode(0.0, start, [start], 0.0)]
    g_cost = {start: 0.0}
    while pq:
        node = heapq.heappop(pq)
        if node.name == goal_name:
            return node
        for neighbor, weight in GRAPH.get(node.name, []):
            if is_path_blocked(neighbor, blocked):
                continue
            new_g = g_cost.get(node.name, float('inf')) + weight
            if new_g < g_cost.get(neighbor, float('inf')):
                g_cost[neighbor] = new_g
                f = new_g + heuristic(neighbor, goal_name)
                heapq.heappush(pq, PathNode(
                    f, neighbor,
                    node.path + [neighbor],
                    node.time_sec + weight
                ))
    return None


def greedy(start: str, goal_name: str, blocked: set) -> Optional[PathNode]:
    """Greedy best-first — fast but not always optimal (CO2)."""
    pq = [PathNode(heuristic(start, goal_name), start, [start], 0.0)]
    visited = set()
    while pq:
        node = heapq.heappop(pq)
        if node.name in visited:
            continue
        visited.add(node.name)
        if node.name == goal_name:
            return node
        for neighbor, weight in GRAPH.get(node.name, []):
            if neighbor not in visited and not is_path_blocked(neighbor, blocked):
                heapq.heappush(pq, PathNode(
                    heuristic(neighbor, goal_name),
                    neighbor,
                    node.path + [neighbor],
                    node.time_sec + weight
                ))
    return None


# ─────────────────────────────────────────────────────────────
# CO4 — ADVERSARIAL DECISION MAKING (Minimax + Alpha-Beta)
# ─────────────────────────────────────────────────────────────

def evaluate_route(path: list[str]) -> float:
    """
    Evaluation function: score based on safety & path length.
    Higher = better for evacuee.
    """
    score = 100.0
    for node in path:
        room = ROOMS[node]
        score -= room.smoke_level * 30
        if room.on_fire:
            score -= 50
    score -= len(path) * 2   # penalize longer paths
    return score


def minimax(path: list[str], depth: int, is_maximizing: bool,
            alpha: float, beta: float, blocked: set) -> float:
    """
    Minimax with Alpha-Beta pruning (CO4).
    Maximizer = evacuee (wants safest route).
    Minimizer = fire/adversary (spreads danger).
    """
    if depth == 0 or ROOMS[path[-1]].is_exit:
        return evaluate_route(path)

    current = path[-1]
    neighbors = [n for n, _ in GRAPH.get(current, [])
                 if not is_path_blocked(n, blocked)]

    if not neighbors:
        return evaluate_route(path)

    if is_maximizing:
        max_eval = float('-inf')
        for neighbor in neighbors:
            val = minimax(path + [neighbor], depth - 1, False, alpha, beta, blocked)
            max_eval = max(max_eval, val)
            alpha = max(alpha, val)
            if beta <= alpha:
                break   # Alpha-Beta pruning
        return max_eval
    else:
        min_eval = float('inf')
        for neighbor in neighbors:
            val = minimax(path + [neighbor], depth - 1, True, alpha, beta, blocked)
            min_eval = min(min_eval, val)
            beta = min(beta, val)
            if beta <= alpha:
                break   # Alpha-Beta pruning
        return min_eval


def best_exit_minimax(start: str, blocked: set) -> Optional[str]:
    """Pick the best exit using Minimax scoring."""
    exits = [r for r in ROOMS if ROOMS[r].is_exit and not is_path_blocked(r, blocked)]
    best_exit = None
    best_score = float('-inf')
    for exit_name in exits:
        result = astar(start, exit_name, blocked)
        if result:
            score = minimax(result.path, depth=3, is_maximizing=True,
                            alpha=float('-inf'), beta=float('inf'), blocked=blocked)
            if score > best_score:
                best_score = score
                best_exit = exit_name
    return best_exit


# ─────────────────────────────────────────────────────────────
# CO6 — INTEGRATED PIPELINE
# ─────────────────────────────────────────────────────────────

def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)} seconds"
    return f"{int(seconds // 60)} min {int(seconds % 60)} sec"


def show_path_visual(path: list[str]):
    """Terminal visual of the path."""
    print("\n  🗺  EVACUATION ROUTE:")
    print("  " + " ──▶ ".join(path))


def run_evacuation(start_room: str):
    separator("═")
    print("  🚨  EMERGENCY EVACUATION PATH PLANNER")
    print(f"  Starting Room: {start_room}")
    separator("═")

    # ── CO5: Probabilistic check on start room ──
    start = ROOMS.get(start_room)
    if not start:
        print(f"\n  ✖  Room '{start_room}' does not exist in the building map.")
        return

    log("\n[CO5] Bayesian Safety Analysis of Starting Room:", indent=0)
    prob_safe = bayes_safe_probability(start)
    log(f"  → Smoke level     : {start.smoke_level}", indent=1)
    log(f"  → Fire detected   : {'YES 🔥' if start.on_fire else 'No'}", indent=1)
    log(f"  → P(safe | smoke) : {prob_safe}", indent=1)

    blocked_set: set[str] = set()

    # ── CO3: CSP — Mark dangerous rooms ──
    log("\n[CO3] Constraint Satisfaction — Scanning all rooms...", indent=0)
    for rname, room in ROOMS.items():
        if room.on_fire or room.smoke_level >= 0.7:
            blocked_set.add(rname)
            log(f"  ✖ BLOCKED: {rname} (fire={room.on_fire}, smoke={room.smoke_level})", indent=1)
    if not blocked_set:
        log("  ✔ All corridors clear.", indent=1)

    # ── CO1: Check if start room itself is safe ──
    separator()
    if start.on_fire:
        log(f"\n[CO1] ⚠  {start_room} is ON FIRE! Cannot start from here.", indent=0)
        log("  → Suggesting nearby safe rooms...", indent=1)
        alternatives = [
            n for n, _ in GRAPH.get(start_room, [])
            if not is_path_blocked(n, blocked_set)
        ]
        if alternatives:
            log(f"  → Safe alternatives: {', '.join(alternatives)}", indent=1)
            log(f"  → Re-running planner from: {alternatives[0]}", indent=1)
            run_evacuation(alternatives[0])
        else:
            log("  ✖ No safe alternatives found. CALL EMERGENCY SERVICES.", indent=1)
        return

    # ── CO4: Minimax — Choose best exit ──
    log("\n[CO4] Adversarial Decision Making (Minimax + Alpha-Beta)...", indent=0)
    best_exit = best_exit_minimax(start_room, blocked_set)
    if not best_exit:
        log("  ✖ No safe exit found via Minimax. All exits may be compromised.", indent=1)
        return
    log(f"  → Best exit selected by Minimax: {best_exit}", indent=1)

    # ── CO2: Run all search algorithms ──
    separator()
    log("\n[CO2] Running Search Algorithms...", indent=0)
    algorithms = {}

    # BFS
    t0 = time.perf_counter()
    bfs_path = bfs(start_room, blocked_set)
    bfs_time = time.perf_counter() - t0
    if bfs_path:
        total_w = sum(
            next((w for n2, w in GRAPH[bfs_path[i]] if n2 == bfs_path[i+1]), 0)
            for i in range(len(bfs_path)-1)
        )
        algorithms["BFS"] = (bfs_path, total_w, bfs_time)
        log(f"  BFS     → {' → '.join(bfs_path)} | Time: {format_time(total_w)} | Nodes: {len(bfs_path)}", indent=1)

    # UCS
    t0 = time.perf_counter()
    ucs_result = ucs(start_room, blocked_set)
    ucs_time = time.perf_counter() - t0
    if ucs_result:
        algorithms["UCS"] = (ucs_result.path, ucs_result.time_sec, ucs_time)
        log(f"  UCS     → {' → '.join(ucs_result.path)} | Time: {format_time(ucs_result.time_sec)} | Cost: {ucs_result.cost:.1f}", indent=1)

    # A*
    t0 = time.perf_counter()
    astar_result = astar(start_room, best_exit, blocked_set)
    astar_time = time.perf_counter() - t0
    if astar_result:
        algorithms["A*"] = (astar_result.path, astar_result.time_sec, astar_time)
        log(f"  A*      → {' → '.join(astar_result.path)} | Time: {format_time(astar_result.time_sec)} | Cost: {astar_result.cost:.1f}", indent=1)

    # Greedy
    t0 = time.perf_counter()
    greedy_result = greedy(start_room, best_exit, blocked_set)
    greedy_time = time.perf_counter() - t0
    if greedy_result:
        algorithms["Greedy"] = (greedy_result.path, greedy_result.time_sec, greedy_time)
        log(f"  Greedy  → {' → '.join(greedy_result.path)} | Time: {format_time(greedy_result.time_sec)} | Cost: {greedy_result.cost:.1f}", indent=1)

    # ── CO3: CSP Validate the chosen path ──
    separator()
    log("\n[CO3] CSP Validation of Chosen Path (A*)...", indent=0)
    if astar_result:
        valid, reason = csp_check(astar_result.path, blocked_set)
        if valid:
            log("  ✔ Path passes all constraints (no fire, no blocks, smoke OK)", indent=1)
        else:
            log(f"  ✖ Path FAILED constraint: {reason}", indent=1)
            log("  → Falling back to UCS path...", indent=1)
            if ucs_result:
                astar_result = ucs_result  # fallback

    # ── CO6: Final Recommendation ──
    separator("═")
    log("\n[CO6] ✅  FINAL EVACUATION RECOMMENDATION", indent=0)
    separator("═")

    chosen = astar_result or ucs_result
    if not chosen:
        log("  ✖ No safe evacuation path found. CALL EMERGENCY SERVICES IMMEDIATELY.", indent=0)
        return

    show_path_visual(chosen.path)
    print(f"\n  ⏱  Estimated Evacuation Time : {format_time(chosen.time_sec)}")
    print(f"  🚪 Destination Exit           : {chosen.path[-1]}")
    print(f"  📍 Total Rooms/Corridors      : {len(chosen.path)}")

    # ── CO5: Safety confidence of chosen path ──
    path_safety_scores = [bayes_safe_probability(ROOMS[n]) for n in chosen.path]
    avg_safety = round(sum(path_safety_scores) / len(path_safety_scores), 3)
    print(f"  🛡  Avg Path Safety (Bayesian) : {avg_safety * 100:.1f}%")

    # ── Algorithm comparison ──
    separator()
    print("\n  📊 ALGORITHM COMPARISON")
    separator()
    print(f"  {'Algorithm':<10} {'Path Length':<14} {'Est. Time':<18} {'Compute(ms)'}")
    separator()
    for algo, (path, travel_t, comp_t) in algorithms.items():
        print(f"  {algo:<10} {len(path)} rooms        {format_time(travel_t):<18} {comp_t*1000:.3f} ms")

    separator("═")
    print("  🏃 EVACUATE NOW — Follow the route above!")
    print("  🆘 Emergency Contact: 112 | Assembly Point: Main Gate")
    separator("═")


# ─────────────────────────────────────────────────────────────
# SCENARIO SETUP — Simulate emergency conditions
# ─────────────────────────────────────────────────────────────

def setup_scenario(scenario: int):
    """Reset and configure rooms for different emergency scenarios."""
    # Reset all rooms
    for room in ROOMS.values():
        room.on_fire = False
        room.smoke_level = 0.0

    if scenario == 1:
        # Scenario 1: Fire in Corridor1
        ROOMS["Corridor1"].on_fire = True
        ROOMS["Corridor1"].smoke_level = 1.0
        ROOMS["Room101"].smoke_level = 0.4
    elif scenario == 2:
        # Scenario 2: ExitA blocked, heavy smoke in Lobby
        ROOMS["ExitA"].on_fire = True
        ROOMS["Lobby"].smoke_level = 0.8
        ROOMS["Stairwell"].smoke_level = 0.5
    elif scenario == 3:
        # Scenario 3: Room101 itself on fire
        ROOMS["Room101"].on_fire = True
        ROOMS["Room101"].smoke_level = 1.0


# ─────────────────────────────────────────────────────────────
# MAIN — Interactive Terminal Menu
# ─────────────────────────────────────────────────────────────

def main():
    separator("═")
    print("  🏢  BUILDING MAP — Available Rooms")
    separator("═")
    for name, room in ROOMS.items():
        tag = "🚪 EXIT" if room.is_exit else "      "
        print(f"  {tag}  {name}")

    separator()
    print("\n  SELECT EMERGENCY SCENARIO:")
    print("  [1] Fire in Corridor1 (Room101 affected by smoke)")
    print("  [2] ExitA on fire + heavy smoke in Lobby")
    print("  [3] Starting room (Room101) itself is on fire")
    print("  [4] No hazards (clear building)")
    separator()

    try:
        scenario = int(input("  Enter scenario number (1-4): ").strip())
    except ValueError:
        scenario = 4

    if scenario in [1, 2, 3]:
        setup_scenario(scenario)
    # scenario 4 = all clear (default)

    separator()
    print("\n  SELECT YOUR STARTING ROOM:")
    room_list = list(ROOMS.keys())
    for i, r in enumerate(room_list, 1):
        print(f"  [{i}] {r}")
    separator()

    try:
        choice = int(input("  Enter room number: ").strip())
        start_room = room_list[choice - 1]
    except (ValueError, IndexError):
        start_room = "Room101"
        print(f"  Invalid choice. Defaulting to {start_room}.")

    print()
    run_evacuation(start_room)


if __name__ == "__main__":
    main()
