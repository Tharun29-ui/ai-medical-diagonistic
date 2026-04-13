from __future__ import annotations

from ai_engine.probabilistic.inference import BayesInferenceEngine


def main() -> None:
    engine = BayesInferenceEngine()
    evidence = {"Fever": "yes", "Cough": "yes", "Fatigue": "yes", "AgeGroup": "old", "SmokingHistory": "no"}
    top3 = engine.query(evidence)

    print("=== Bayesian Inference Demo ===")
    print("Evidence:", evidence)
    for disease, prob in top3:
        print(f"{disease:<16} -> {prob:.5f}")


if __name__ == "__main__":
    main()
