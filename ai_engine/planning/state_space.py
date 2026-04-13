from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

GRID_SIZE = 5
START = (0, 0)
GOAL = (4, 4)
OBSTACLES = {(1, 1), (1, 3), (2, 2), (3, 1), (3, 3)}
ACTIONS = [(-1, 0, "UP"), (1, 0, "DOWN"), (0, -1, "LEFT"), (0, 1, "RIGHT")]


def transition(state: Tuple[int, int], action: Tuple[int, int, str]) -> Optional[Tuple[int, int]]:
    r, c = state
    dr, dc, _ = action
    nr, nc = r + dr, c + dc

    if nr < 0 or nr >= GRID_SIZE or nc < 0 or nc >= GRID_SIZE:
        return None
    if (nr, nc) in OBSTACLES:
        return None
    return nr, nc


def shortest_path_bfs(start: Tuple[int, int] = START, goal: Tuple[int, int] = GOAL) -> List[Tuple[int, int]]:
    queue = deque([start])
    parent: Dict[Tuple[int, int], Tuple[int, int] | None] = {start: None}

    while queue:
        current = queue.popleft()
        if current == goal:
            break

        for action in ACTIONS:
            nxt = transition(current, action)
            if nxt is None or nxt in parent:
                continue
            parent[nxt] = current
            queue.append(nxt)

    if goal not in parent:
        return []

    path: List[Tuple[int, int]] = []
    node: Tuple[int, int] | None = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path


def render_grid(path: List[Tuple[int, int]]) -> str:
    path_set = set(path)
    rows = []
    for r in range(GRID_SIZE):
        cells = []
        for c in range(GRID_SIZE):
            pos = (r, c)
            if pos == START:
                cells.append("S")
            elif pos == GOAL:
                cells.append("G")
            elif pos in OBSTACLES:
                cells.append("X")
            elif pos in path_set:
                cells.append("*")
            else:
                cells.append(".")
        rows.append(" ".join(cells))
    return "\n".join(rows)


if __name__ == "__main__":
    p = shortest_path_bfs()
    print("State-space shortest path:", p)
    print(render_grid(p))
