from __future__ import annotations

import json
from pathlib import Path

from ai_engine.search.bfs import bfs_path_to_disease
from ai_engine.search.dfs import dfs_reachable_diseases
from ai_engine.search.symptom_graph import build_symptom_graph


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    with (root / "data" / "diseases.json").open("r", encoding="utf-8") as f:
        diseases = json.load(f)

    graph = build_symptom_graph(diseases)
    path, visited = bfs_path_to_disease(graph, "fever", "Malaria")
    reachable = dfs_reachable_diseases(graph, ["fever", "headache", "fatigue"])

    print("=== Search Demo ===")
    print("BFS path from fever to Malaria:")
    print(path)
    print("Visited nodes:")
    print(visited)
    print("\nDFS reachable diseases from {fever, headache, fatigue}:")
    print(reachable)


if __name__ == "__main__":
    main()
