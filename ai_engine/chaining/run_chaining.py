from __future__ import annotations

from ai_engine.chaining.backward_chain import backward_chain
from ai_engine.chaining.forward_chain import forward_chain


def main() -> None:
    dengue_case = ["high_fever", "headache", "joint_pain", "rash", "fatigue"]
    print("=== Forward Chaining (Dengue case) ===")
    results = forward_chain(dengue_case)
    for disease, conf, rule in results[:8]:
        print(f"{disease:<16} confidence={conf:.2f} rule_if={rule['if']}")

    print("\n=== Backward Chaining (Target: Typhoid) ===")
    proof = backward_chain("Typhoid", dengue_case + ["prolonged_fever", "abdominal_pain", "loss_of_appetite"])
    print(proof)


if __name__ == "__main__":
    main()
