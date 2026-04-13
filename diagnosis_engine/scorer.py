from __future__ import annotations

from collections import defaultdict
from typing import Dict


WEIGHTS = {
    "forward_chain": 0.25,
    "bayes": 0.30,
    "nlp": 0.20,
    "astar": 0.15,
    "backward_chain": 0.10,
}


def weighted_confidence(module_disease_scores: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    totals = defaultdict(float)

    for module_name, disease_scores in module_disease_scores.items():
        w = WEIGHTS.get(module_name, 0.0)
        for disease, score in disease_scores.items():
            totals[disease] += w * score

    return {d: round(v * 100, 2) for d, v in sorted(totals.items(), key=lambda x: x[1], reverse=True)}
