from __future__ import annotations

from typing import Dict, List, Set

from ai_engine.chaining.knowledge_base import load_rules


def backward_chain(target_disease: str, confirmed_symptoms: List[str], rules: List[Dict] | None = None) -> Dict:
    if rules is None:
        rules = load_rules()

    confirmed = set(confirmed_symptoms)
    seen: Set[str] = set()

    def prove(goal: str) -> Dict:
        if goal in seen:
            return {"disease": goal, "requires": [], "cycle": True}
        seen.add(goal)

        candidate_rules = [r for r in rules if r.get("then") == goal]
        if not candidate_rules:
            return {
                "disease": goal,
                "requires": [{"symptom": goal, "confirmed": goal in confirmed}],
            }

        candidate_rules.sort(key=lambda r: r.get("confidence", 0.0), reverse=True)
        best_rule = candidate_rules[0]
        requires = []
        for cond in best_rule.get("if", []):
            supporting_rules = [r for r in rules if r.get("then") == cond]
            if supporting_rules:
                requires.append({"subgoal": prove(cond)})
            else:
                requires.append({"symptom": cond, "confirmed": cond in confirmed})

        return {
            "disease": goal,
            "confidence": best_rule.get("confidence", 0.0),
            "rule": best_rule,
            "requires": requires,
        }

    return prove(target_disease)


if __name__ == "__main__":
    proof = backward_chain("Typhoid", ["prolonged_fever", "abdominal_pain", "loss_of_appetite"])
    print("Backward chaining proof tree:")
    print(proof)
