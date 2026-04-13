from __future__ import annotations

from typing import List, Set

import networkx as nx


def dfs_reachable_diseases(graph: nx.Graph, current_symptoms: List[str]) -> List[str]:
    stack = list(current_symptoms)
    visited: Set[str] = set()
    diseases: Set[str] = set()

    while stack:
        node = stack.pop()
        if node not in graph or node in visited:
            continue
        visited.add(node)

        if str(node).startswith("disease:"):
            diseases.add(node.replace("disease:", "", 1))

        for neighbor in graph.neighbors(node):
            if neighbor not in visited:
                stack.append(neighbor)

    return sorted(diseases)


if __name__ == "__main__":
    import json
    from pathlib import Path

    from ai_engine.search.symptom_graph import build_symptom_graph

    root = Path(__file__).resolve().parents[2]
    with (root / "data" / "diseases.json").open("r", encoding="utf-8") as f:
        diseases = json.load(f)

    graph = build_symptom_graph(diseases)
    reachable = dfs_reachable_diseases(graph, ["fever", "headache"])
    print("Reachable diseases from symptoms:", reachable)
