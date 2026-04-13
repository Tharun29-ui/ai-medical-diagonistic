from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Action:
    name: str
    preconditions: Dict[str, bool]
    effects: Dict[str, bool]


def disease_test_actions(disease: str) -> List[Action]:
    base = [
        Action("patient_checkin", {}, {"patient_present": True}),
        Action("collect_blood_sample", {"patient_present": True}, {"sample_collected": True}),
        Action("run_blood_test", {"sample_collected": True}, {"blood_results": True}),
        Action("run_urine_test", {"patient_present": True}, {"urine_results": True}),
        Action("run_imaging", {"patient_present": True}, {"imaging_results": True}),
    ]

    disease = disease.lower()
    if disease in {"pneumonia", "tuberculosis", "covid-19", "asthma"}:
        base.append(Action("run_chest_assessment", {"patient_present": True}, {"chest_results": True}))
    if disease in {"malaria", "dengue", "typhoid", "anemia", "hepatitis b"}:
        base.append(Action("run_infection_panel", {"blood_results": True}, {"infection_panel": True}))

    base.append(
        Action(
            "make_diagnosis",
            {"blood_results": True, "patient_present": True},
            {"diagnosis_ready": True},
        )
    )
    return base


def linearize_plan(actions: List[Action]) -> List[str]:
    satisfied: Dict[str, bool] = {}
    pending = actions[:]
    plan: List[str] = []

    while pending:
        progressed = False
        for action in pending[:]:
            if all(satisfied.get(k, False) == v for k, v in action.preconditions.items()):
                plan.append(action.name)
                satisfied.update(action.effects)
                pending.remove(action)
                progressed = True
        if not progressed:
            raise ValueError("No valid linearization exists for supplied POP actions")

    return plan


def generate_pop_plan(disease: str) -> List[str]:
    return linearize_plan(disease_test_actions(disease))


if __name__ == "__main__":
    d = "Typhoid"
    print(f"POP plan for {d}:")
    print(generate_pop_plan(d))
