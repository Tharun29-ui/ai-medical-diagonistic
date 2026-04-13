from __future__ import annotations

import csv
from pathlib import Path

from diagnosis_engine.models import PatientInput
from diagnosis_engine.orchestrator import DiagnosisOrchestrator


def _first_patient() -> PatientInput:
    path = Path(__file__).resolve().parents[1] / "data" / "sample" / "patients.csv"
    with path.open("r", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    symptoms = [s.strip() for s in row["symptoms"].split(",") if s.strip()]
    return PatientInput(
        name=row["name"],
        age=int(row["age"]),
        gender=row["gender"],
        free_text=f"Patient reports {row['symptoms']}",
        selected_symptoms=symptoms,
    )


def test_orchestrator_output_shape():
    orchestrator = DiagnosisOrchestrator()
    result = orchestrator.run(_first_patient())

    assert len(result.top_diseases) >= 1
    assert isinstance(result.confidence_scores, dict)
    assert isinstance(result.module_outputs, dict)
    assert "bayes" in result.module_outputs
    assert "hmm" in result.module_outputs
