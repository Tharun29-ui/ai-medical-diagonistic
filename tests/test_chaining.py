from __future__ import annotations

from ai_engine.chaining.backward_chain import backward_chain
from ai_engine.chaining.forward_chain import forward_chain


def test_forward_and_backward_chain():
    symptoms = ["high_fever", "headache", "joint_pain", "rash", "fatigue"]
    inferred = forward_chain(symptoms)

    assert inferred
    assert any(d == "Dengue" for d, _, _ in inferred)

    proof = backward_chain("Typhoid", ["prolonged_fever", "abdominal_pain", "loss_of_appetite"])
    assert proof["disease"] == "Typhoid"
    assert "requires" in proof
