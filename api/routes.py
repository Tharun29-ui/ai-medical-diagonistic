from __future__ import annotations

from flask import Blueprint, jsonify, request

from diagnosis_engine.data_loader import load_disease_knowledge, load_symptom_vocabulary
from diagnosis_engine.models import PatientInput
from diagnosis_engine.orchestrator import DiagnosisOrchestrator

api_bp = Blueprint("api", __name__, url_prefix="/api")
orchestrator = DiagnosisOrchestrator()


@api_bp.post("/diagnose")
def diagnose():
    payload = request.get_json(silent=True) or {}
    patient = PatientInput(**payload)
    result = orchestrator.run(patient)
    return jsonify(result.model_dump())


@api_bp.get("/diseases")
def diseases():
    data = load_disease_knowledge()
    return jsonify([
        {"name": item["name"], "symptoms": item.get("symptoms", [])}
        for item in data
    ])


@api_bp.get("/symptoms")
def symptoms():
    data = load_disease_knowledge()
    all_symptoms = load_symptom_vocabulary(data)
    return jsonify(all_symptoms)
