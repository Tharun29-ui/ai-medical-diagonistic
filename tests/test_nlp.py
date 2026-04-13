from __future__ import annotations

from ai_engine.nlp.expert_system import MedicalExpertSystem


def test_nlp_expert_system():
    system = MedicalExpertSystem()
    text = "I have high fever, severe headache and body pain"
    result = system.diagnose_from_text(text)

    assert "extracted_symptoms" in result
    assert isinstance(result["confidence"], float)
    assert len(result["extracted_symptoms"]) > 0
