from __future__ import annotations

from typing import Dict, List, Tuple

from ai_engine.chaining.knowledge_base import load_rules


def forward_chain(confirmed_symptoms: List[str], rules: List[Dict] | None = None) -> List[Tuple[str, float, Dict]]:
    if rules is None:
        rules = load_rules()

    facts: Dict[str, bool] = {symptom: True for symptom in confirmed_symptoms}
    fired = set()
    inferred: List[Tuple[str, float, Dict]] = []

    changed = True
    while changed:
        changed = False
        for idx, rule in enumerate(rules):
            conditions = rule.get("if", [])
            target = rule.get("then")
            confidence = float(rule.get("confidence", 0.0))

            if idx in fired:
                continue
            if all(facts.get(cond, False) for cond in conditions):
                fired.add(idx)
                if not facts.get(target, False):
                    facts[target] = True
                    changed = True
                inferred.append((target, confidence, rule))

    inferred.sort(key=lambda item: item[1], reverse=True)
    return inferred


if __name__ == "__main__":
    symptoms = ["high_fever", "headache", "joint_pain", "rash", "fatigue"]
    results = forward_chain(symptoms)
    print("Forward chain results:")
    for disease, confidence, rule in results[:10]:
        print(f"{disease}: {confidence:.2f} | rule={rule['if']}")
