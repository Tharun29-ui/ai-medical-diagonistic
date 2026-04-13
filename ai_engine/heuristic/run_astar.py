from __future__ import annotations

import json
from pathlib import Path

from ai_engine.heuristic.astar import AStarDiagnoser


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    with (root / "data" / "diseases.json").open("r", encoding="utf-8") as f:
        diseases = json.load(f)

    # Malaria-like case
    initial = ["fever", "chills", "sweating", "headache"]
    diagnoser = AStarDiagnoser(diseases)
    result = diagnoser.solve(initial)

    print("=== A* Symptom Confirmation Demo ===")
    print("Initial confirmed symptoms:", initial)
    print("Symptoms to ask next:", result["questions"])
    print("Final diagnosis:", result["final_diagnosis"])
    print("Diagnosis score:", result["score"])
    print("Confirmed symptoms at goal:", result["confirmed_symptoms"])
    print("Expanded states:", result["expanded_states"])


if __name__ == "__main__":
    main()
