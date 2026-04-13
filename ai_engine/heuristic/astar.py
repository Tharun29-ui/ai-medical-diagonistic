from __future__ import annotations

import heapq
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

from ai_engine.heuristic.heuristics import best_candidate_score, diagnosis_heuristic


class AStarDiagnoser:
    def __init__(self, diseases: List[Dict]):
        self.diseases = diseases
        self.all_symptoms = sorted({s for d in diseases for s in d.get("symptoms", [])})

    def is_goal(self, state: frozenset[str]) -> Tuple[bool, str, float]:
        name, ratio, _ = best_candidate_score(set(state), self.diseases)
        return ratio >= 0.8, name, ratio

    def candidate_next_symptoms(self, state: frozenset[str]) -> List[str]:
        state_set = set(state)
        candidates: Set[str] = set()
        for disease in self.diseases:
            ds = set(disease.get("symptoms", []))
            if not ds:
                continue
            overlap = len(ds & state_set)
            if overlap > 0:
                candidates.update(ds - state_set)

        if not candidates:
            candidates = set(self.all_symptoms) - state_set

        return sorted(candidates)

    def solve(self, initial_symptoms: List[str], max_expansions: int = 300) -> Dict:
        start = frozenset(initial_symptoms)
        open_heap: List[Tuple[float, int, frozenset[str], List[str]]] = []
        visited_cost: Dict[frozenset[str], int] = {}

        h0 = diagnosis_heuristic(set(start), self.diseases)
        heapq.heappush(open_heap, (h0, 0, start, []))

        expansions = 0
        while open_heap and expansions < max_expansions:
            f, g, state, asked = heapq.heappop(open_heap)
            expansions += 1

            if state in visited_cost and visited_cost[state] <= g:
                continue
            visited_cost[state] = g

            done, disease, score = self.is_goal(state)
            if done:
                return {
                    "questions": asked,
                    "final_diagnosis": disease,
                    "score": round(score, 4),
                    "confirmed_symptoms": sorted(state),
                    "expanded_states": expansions,
                }

            for symptom in self.candidate_next_symptoms(state):
                if symptom in state:
                    continue
                new_state = frozenset(set(state) | {symptom})
                new_g = g + 1
                new_h = diagnosis_heuristic(set(new_state), self.diseases)
                heapq.heappush(open_heap, (new_g + new_h, new_g, new_state, asked + [symptom]))

        disease, score, _ = best_candidate_score(set(start), self.diseases)
        return {
            "questions": [],
            "final_diagnosis": disease,
            "score": round(score, 4),
            "confirmed_symptoms": sorted(start),
            "expanded_states": expansions,
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    with (root / "data" / "diseases.json").open("r", encoding="utf-8") as f:
        diseases_data = json.load(f)

    diagnoser = AStarDiagnoser(diseases_data)
    result = diagnoser.solve(["fever", "chills", "headache", "fatigue"])

    print("A* diagnosis result:")
    for key, value in result.items():
        print(f"{key}: {value}")
