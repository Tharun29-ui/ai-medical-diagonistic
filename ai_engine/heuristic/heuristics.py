from __future__ import annotations

from typing import Dict, List, Tuple


def best_candidate_score(confirmed_symptoms: set[str], diseases: List[Dict]) -> Tuple[str, float, int]:
    best_name = ""
    best_ratio = 0.0
    best_total = 1

    for disease in diseases:
        ds = set(disease.get("symptoms", []))
        if not ds:
            continue
        matched = len(confirmed_symptoms & ds)
        ratio = matched / len(ds)
        if ratio > best_ratio:
            best_ratio = ratio
            best_name = disease["name"]
            best_total = len(ds)

    return best_name, best_ratio, best_total


def diagnosis_heuristic(confirmed_symptoms: set[str], diseases: List[Dict]) -> float:
    _, ratio, total = best_candidate_score(confirmed_symptoms, diseases)
    matched = int(round(ratio * total))
    if total == 0:
        return 1.0
    return max(0.0, 1.0 - (matched / total))
