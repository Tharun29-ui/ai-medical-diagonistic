from __future__ import annotations

from typing import Dict, List

from ai_engine.nlp.keyword_extractor import SymptomKeywordExtractor


EXPERT_RULES: Dict[str, Dict] = {
    "Malaria": {
        "symptoms": {"fever", "chills", "sweating", "headache", "nausea"},
        "explanation": "Pattern of fever with chills, sweating, and headache is strongly suggestive of malaria.",
    },
    "Dengue": {
        "symptoms": {"high_fever", "headache", "joint_pain", "muscle_pain", "rash"},
        "explanation": "High fever with severe body/joint pain and rash points to dengue fever.",
    },
    "Typhoid": {
        "symptoms": {"prolonged_fever", "abdominal_pain", "loss_of_appetite", "weakness"},
        "explanation": "Prolonged fever and abdominal symptoms are compatible with typhoid.",
    },
    "Influenza": {
        "symptoms": {"fever", "cough", "sore_throat", "body_ache", "fatigue"},
        "explanation": "Acute fever, cough, sore throat, and body ache indicate influenza-like illness.",
    },
    "Pneumonia": {
        "symptoms": {"fever", "cough", "breathlessness", "chest_pain", "sputum"},
        "explanation": "Respiratory distress with fever and productive cough is consistent with pneumonia.",
    },
    "Tuberculosis": {
        "symptoms": {"chronic_cough", "weight_loss", "night_sweats", "fever", "hemoptysis"},
        "explanation": "Long-standing cough, weight loss, and night sweats suggest tuberculosis.",
    },
    "Diabetes": {
        "symptoms": {"polyuria", "polydipsia", "polyphagia", "fatigue", "blurred_vision"},
        "explanation": "Polyuria, excessive thirst, and fatigue are hallmark diabetic symptoms.",
    },
    "Hypertension": {
        "symptoms": {"headache", "dizziness", "blurred_vision", "chest_discomfort"},
        "explanation": "Headache with dizziness and visual symptoms may be due to high blood pressure.",
    },
    "Migraine": {
        "symptoms": {"unilateral_headache", "photophobia", "phonophobia", "nausea", "visual_aura"},
        "explanation": "One-sided headache with sensory sensitivity supports migraine diagnosis.",
    },
    "Jaundice": {
        "symptoms": {"yellow_eyes", "yellow_skin", "dark_urine", "fatigue"},
        "explanation": "Yellow discoloration and dark urine indicate jaundice pattern.",
    },
    "Chickenpox": {
        "symptoms": {"fever", "itchy_rash", "blisters", "fatigue"},
        "explanation": "Fever followed by itchy vesicular rash is classic chickenpox.",
    },
    "COVID-19": {
        "symptoms": {"fever", "dry_cough", "fatigue", "loss_of_smell", "loss_of_taste"},
        "explanation": "Fever with dry cough and loss of smell/taste is highly suggestive of COVID-19.",
    },
    "Common Cold": {
        "symptoms": {"runny_nose", "sneezing", "sore_throat", "mild_cough"},
        "explanation": "Upper respiratory symptoms with mild systemic impact suggest common cold.",
    },
    "UTI": {
        "symptoms": {"burning_urination", "frequent_urination", "urgency", "lower_abdominal_pain"},
        "explanation": "Burning urination with frequency and urgency strongly suggests UTI.",
    },
    "Asthma": {
        "symptoms": {"wheezing", "breathlessness", "chest_tightness", "night_cough"},
        "explanation": "Wheeze and variable breathlessness with chest tightness indicate asthma.",
    },
    "Arthritis": {
        "symptoms": {"joint_pain", "joint_swelling", "morning_stiffness", "reduced_joint_motion"},
        "explanation": "Persistent painful swollen joints with morning stiffness suggest arthritis.",
    },
    "Gastritis": {
        "symptoms": {"epigastric_pain", "bloating", "nausea", "heartburn"},
        "explanation": "Upper abdominal burning and bloating pattern is suggestive of gastritis.",
    },
    "Anemia": {
        "symptoms": {"fatigue", "pallor", "dizziness", "palpitations", "weakness"},
        "explanation": "Fatigue with pallor and dizziness commonly reflects anemia.",
    },
    "Hepatitis B": {
        "symptoms": {"jaundice", "dark_urine", "fatigue", "abdominal_pain", "nausea"},
        "explanation": "Liver-related symptoms with jaundice may indicate hepatitis B.",
    },
    "Fungal Infection": {
        "symptoms": {"itching", "skin_rash", "redness", "scaling", "discoloration"},
        "explanation": "Localized itchy scaly rash pattern supports fungal skin infection.",
    },
}


class MedicalExpertSystem:
    def __init__(self):
        self.extractor = SymptomKeywordExtractor()

    def diagnose_from_text(self, text: str) -> Dict:
        extracted = set(self.extractor.extract(text))

        best_disease = "Unknown"
        best_score = 0.0
        best_explanation = "No strong rule match from provided free text."

        for disease, rule in EXPERT_RULES.items():
            required = rule["symptoms"]
            overlap = extracted & required
            score = len(overlap) / max(1, len(required))
            if score > best_score:
                best_score = score
                best_disease = disease
                best_explanation = rule["explanation"]

        return {
            "extracted_symptoms": sorted(extracted),
            "matched_disease": best_disease,
            "confidence": round(best_score, 4),
            "explanation": best_explanation,
        }


if __name__ == "__main__":
    system = MedicalExpertSystem()
    result = system.diagnose_from_text(
        "I have had a very high fever for three days with a severe headache and my body is aching"
    )
    print(result)
