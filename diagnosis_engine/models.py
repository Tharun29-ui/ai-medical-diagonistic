from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, Field


class PatientInput(BaseModel):
    name: str
    age: int = Field(ge=0, le=120)
    gender: str
    free_text: str = ""
    selected_symptoms: List[str] = Field(default_factory=list)


class DiagnosisResult(BaseModel):
    top_diseases: List[str]
    confidence_scores: Dict[str, float]
    recommended_tests: List[str]
    treatment_plan: List[str]
    health_stage: str
    health_stage_timeline: List[str]
    explanation: str
    proof_tree: Dict
    module_outputs: Dict
