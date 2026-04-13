from __future__ import annotations

from collections import deque
from typing import Dict, List, Set, Tuple

import networkx as nx


def bfs_path_to_disease(graph: nx.Graph, start_symptom: str, target_disease: str) -> Tuple[List[str], List[str]]:
    target_node = f"disease:{target_disease}"
    if start_symptom not in graph or target_node not in graph:
        return [], []

    queue = deque([start_symptom])
    parents: Dict[str, str | None] = {start_symptom: None}
    visited: Set[str] = set()
    visit_order: List[str] = []

    while queue:
        node = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        visit_order.append(node)

        if node == target_node:
            break

        for neighbor in graph.neighbors(node):
            if neighbor not in parents:
                parents[neighbor] = node
            if neighbor not in visited:
                queue.append(neighbor)

    if target_node not in parents:
        return [], visit_order

    path: List[str] = []
    current: str | None = target_node
    while current is not None:
        path.append(current)
        current = parents[current]
    path.reverse()

    return path, visit_order


if __name__ == "__main__":
    import json
    from pathlib import Path

    from ai_engine.search.symptom_graph import build_symptom_graph

    root = Path(__file__).resolve().parents[2]
    with (root / "data" / "diseases.json").open("r", encoding="utf-8") as f:
        diseases = json.load(f)

    graph = build_symptom_graph(diseases)
    path, visited = bfs_path_to_disease(graph, "fever", "Malaria")
    print("BFS path:", path)
    print("Visited nodes:", visited)
