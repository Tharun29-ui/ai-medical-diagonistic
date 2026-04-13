from __future__ import annotations

from typing import Dict, List, Tuple

from pgmpy.inference import VariableElimination

from ai_engine.probabilistic.bayes_net import MedicalBayesNetwork


class BayesInferenceEngine:
    def __init__(self):
        self.bn = MedicalBayesNetwork()
        self.infer = VariableElimination(self.bn.model)

    def query(self, evidence_dict: Dict[str, str]) -> List[Tuple[str, float]]:
        q = self.infer.query(["Disease"], evidence=evidence_dict, show_progress=False)
        diseases = self.bn.states["Disease"]
        probs = q.values.tolist()
        ranked = sorted(zip(diseases, probs), key=lambda x: x[1], reverse=True)
        return [(name, round(float(prob), 5)) for name, prob in ranked[:3]]


if __name__ == "__main__":
    engine = BayesInferenceEngine()
    result = engine.query({"Fever": "yes", "Cough": "yes", "Fatigue": "yes", "AgeGroup": "old", "SmokingHistory": "no"})
    print("Top-3 diseases:")
    for disease, prob in result:
        print(f"{disease}: {prob}")
