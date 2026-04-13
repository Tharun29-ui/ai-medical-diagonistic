from __future__ import annotations

from ai_engine.nlp.expert_system import MedicalExpertSystem


def main() -> None:
    text = "I have had a very high fever for three days with a severe headache and my body is aching"
    system = MedicalExpertSystem()
    result = system.diagnose_from_text(text)

    print("=== NLP Diagnosis Demo ===")
    print("Input:", text)
    print("Extracted symptoms:", result["extracted_symptoms"])
    print("Matched disease:", result["matched_disease"])
    print("Confidence:", result["confidence"])
    print("Explanation:", result["explanation"])


if __name__ == "__main__":
    main()
