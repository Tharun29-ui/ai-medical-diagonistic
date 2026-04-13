from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List


def normalize_token(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def _is_positive(value: str) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "1.0", "true", "yes", "y"}


def _load_json_diseases(json_path: Path) -> List[Dict]:
    if not json_path.exists():
        return []
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_disease_knowledge(
    csv_path: Path | None = None,
    fallback_json_path: Path | None = None,
    min_symptoms_per_disease: int = 3,
    top_k_symptoms: int = 12,
) -> List[Dict]:
    root = Path(__file__).resolve().parents[1]
    if csv_path is None:
        csv_path = root / "data" / "Final_Augmented_dataset_Diseases_and_Symptoms.csv"
    if fallback_json_path is None:
        fallback_json_path = root / "data" / "diseases.json"

    fallback = _load_json_diseases(fallback_json_path)
    fallback_map = {normalize_token(item.get("name", "")): item for item in fallback}

    if not csv_path.exists():
        return fallback

    symptom_counts: Dict[str, Counter] = defaultdict(Counter)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return fallback

        disease_col = reader.fieldnames[0]
        symptom_columns = reader.fieldnames[1:]

        for row in reader:
            raw_disease = (row.get(disease_col) or "").strip()
            if not raw_disease:
                continue

            disease_key = normalize_token(raw_disease)
            for symptom_col in symptom_columns:
                if _is_positive(row.get(symptom_col, "0")):
                    symptom_key = normalize_token(symptom_col)
                    if symptom_key:
                        symptom_counts[disease_key][symptom_key] += 1

    knowledge: List[Dict] = []
    for disease_key, counter in symptom_counts.items():
        symptoms = [s for s, _ in counter.most_common(top_k_symptoms)]
        if len(symptoms) < min_symptoms_per_disease:
            continue

        fb = fallback_map.get(disease_key, {})
        disease_name = fb.get("name") or disease_key.replace("_", " ").title()
        entry = {
            "name": disease_name,
            "symptoms": symptoms,
            "description": fb.get("description", "Clinical pattern inferred from historical symptom data."),
            "tests": fb.get("tests", ["Clinical examination", "Baseline blood tests"]),
            "treatments": fb.get("treatments", ["Consult physician", "Supportive care", "Hydration"]),
            "severity": fb.get("severity", "moderate"),
            "precautions": fb.get("precautions", ["Follow medical advice", "Monitor symptoms"]),
        }
        knowledge.append(entry)

    # If CSV produced no usable knowledge, retain existing JSON data.
    if not knowledge:
        return fallback

    return sorted(knowledge, key=lambda item: item["name"])


def load_symptom_vocabulary(disease_knowledge: List[Dict]) -> List[str]:
    return sorted({s for d in disease_knowledge for s in d.get("symptoms", [])})
