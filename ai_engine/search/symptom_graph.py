from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx


def load_diseases(diseases_path: str | Path) -> List[Dict[str, Any]]:
    with Path(diseases_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def build_symptom_graph(diseases_json: List[Dict[str, Any]]) -> nx.Graph:
    graph = nx.Graph()

    for disease in diseases_json:
        disease_name = disease["name"]
        disease_node = f"disease:{disease_name}"
        symptoms = list(dict.fromkeys(disease.get("symptoms", [])))

        graph.add_node(disease_node, node_type="disease", label=disease_name)

        for symptom in symptoms:
            graph.add_node(symptom, node_type="symptom", label=symptom)
            if graph.has_edge(symptom, disease_node):
                graph[symptom][disease_node]["weight"] += 1
            else:
                graph.add_edge(symptom, disease_node, weight=1, relation="has_symptom")

        for s1, s2 in combinations(symptoms, 2):
            if graph.has_edge(s1, s2):
                graph[s1][s2]["weight"] += 1
            else:
                graph.add_edge(s1, s2, weight=1, relation="co_occurs")

    return graph


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    diseases = load_diseases(root / "data" / "diseases.json")
    g = build_symptom_graph(diseases)
    print(f"Nodes: {g.number_of_nodes()} | Edges: {g.number_of_edges()}")
    print("Sample neighbors for fever:", list(g.neighbors("fever"))[:10])
