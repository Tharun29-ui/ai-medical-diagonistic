from __future__ import annotations

from diagnosis_engine.models import DiagnosisResult, PatientInput


def generate_report(patient: PatientInput, result: DiagnosisResult) -> str:
    top = result.top_diseases[0] if result.top_diseases else "Unknown"
    conf = result.confidence_scores.get(top, 0.0)

    lines = [
        "MEDICAL DIAGNOSIS REPORT",
        "=" * 40,
        f"Patient Name: {patient.name}",
        f"Age/Gender: {patient.age} / {patient.gender}",
        f"Primary Diagnosis: {top}",
        f"Confidence: {conf:.2f}%",
        "",
        "Top Disease Candidates:",
    ]

    for disease in result.top_diseases[:3]:
        lines.append(f"- {disease}: {result.confidence_scores.get(disease, 0.0):.2f}%")

    lines.extend(
        [
            "",
            "Recommended Tests:",
            *[f"- {t}" for t in result.recommended_tests],
            "",
            "Treatment Plan:",
            *[f"- {t}" for t in result.treatment_plan],
            "",
            f"Health Stage (HMM): {result.health_stage}",
            f"Timeline: {' -> '.join(result.health_stage_timeline)}",
            "",
            "Reasoning Summary:",
            result.explanation,
        ]
    )

    return "\n".join(lines)
