from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from ai_engine.chaining.backward_chain import backward_chain
from ai_engine.chaining.forward_chain import forward_chain
from ai_engine.heuristic.astar import AStarDiagnoser
from ai_engine.nlp.expert_system import MedicalExpertSystem
from ai_engine.planning.pop_planner import generate_pop_plan
from ai_engine.planning.state_space import render_grid, shortest_path_bfs
from ai_engine.probabilistic.hmm import PatientHMM, demo_sequence
from ai_engine.probabilistic.inference import BayesInferenceEngine
from ai_engine.search.bfs import bfs_path_to_disease
from ai_engine.search.dfs import dfs_reachable_diseases
from ai_engine.search.symptom_graph import build_symptom_graph
from diagnosis_engine.data_loader import load_disease_knowledge, normalize_token
from diagnosis_engine.models import DiagnosisResult, PatientInput
from diagnosis_engine.scorer import weighted_confidence


class DiagnosisOrchestrator:
    def __init__(self, diseases_path: str | Path | None = None):
        if diseases_path is None:
            diseases_path = Path(__file__).resolve().parents[1] / "data" / "Final_Augmented_dataset_Diseases_and_Symptoms.csv"

        self.diseases = load_disease_knowledge(csv_path=Path(diseases_path))
        self.disease_map = {d["name"]: d for d in self.diseases}

        self.astar = AStarDiagnoser(self.diseases)
        self.bayes = BayesInferenceEngine()
        self.hmm = PatientHMM()
        self.expert = MedicalExpertSystem()

    @staticmethod
    def _age_group(age: int) -> str:
        if age <= 30:
            return "young"
        if age <= 55:
            return "middle"
        return "old"

    @staticmethod
    def _symptom_evidence(symptoms: List[str], age: int) -> Dict[str, str]:
        s = set(symptoms)
        fever_yes = any(x in s for x in ["fever", "high_fever", "prolonged_fever", "low_grade_fever"])
        cough_yes = any(x in s for x in ["cough", "dry_cough", "mild_cough", "chronic_cough", "night_cough"])
        fatigue_yes = any(x in s for x in ["fatigue", "weakness", "body_ache"])

        return {
            "AgeGroup": DiagnosisOrchestrator._age_group(age),
            "SmokingHistory": "no",
            "Fever": "yes" if fever_yes else "no",
            "Cough": "yes" if cough_yes else "no",
            "Fatigue": "yes" if fatigue_yes else "no",
        }

    def run(self, patient: PatientInput) -> DiagnosisResult:
        selected_symptoms = sorted({normalize_token(s) for s in patient.selected_symptoms if s and normalize_token(s)})

        # 1) Build symptom graph + BFS/DFS
        graph = build_symptom_graph(self.diseases)
        dfs_candidates = dfs_reachable_diseases(graph, selected_symptoms)
        bfs_path = []
        if selected_symptoms:
            bfs_path, _ = bfs_path_to_disease(graph, selected_symptoms[0], "Malaria")

        # 2) A*
        astar_result = self.astar.solve(selected_symptoms)

        # 3) Forward chaining
        fc_results = forward_chain(selected_symptoms)

        # pick top candidate for backward chain
        top_candidate = None
        if fc_results:
            top_candidate = fc_results[0][0]
        elif astar_result.get("final_diagnosis"):
            top_candidate = astar_result["final_diagnosis"]
        elif dfs_candidates:
            top_candidate = dfs_candidates[0]
        else:
            top_candidate = "Influenza"

        # 4) Backward chaining
        proof_tree = backward_chain(top_candidate, selected_symptoms)

        # 5) State-space planner
        robot_path = shortest_path_bfs()
        grid_view = render_grid(robot_path)

        # 6) POP planner
        pop_plan = generate_pop_plan(top_candidate)

        # 7) Bayesian inference
        evidence = self._symptom_evidence(selected_symptoms, patient.age)
        bayes_top3 = self.bayes.query(evidence)

        # 8) HMM decode
        obs = demo_sequence(10)
        timeline = self.hmm.decode_patient(obs)
        health_stage = timeline[-1] if timeline else "UNKNOWN"
        critical_risk = self.hmm.predict_risk(obs)

        # 9) NLP + expert system
        nlp_result = self.expert.diagnose_from_text(patient.free_text or "")

        module_scores = {
            "forward_chain": {},
            "bayes": {},
            "nlp": {},
            "astar": {},
            "backward_chain": {},
        }

        for disease, conf, _ in fc_results[:10]:
            module_scores["forward_chain"][disease] = max(module_scores["forward_chain"].get(disease, 0.0), float(conf))

        for disease, prob in bayes_top3:
            module_scores["bayes"][disease] = float(prob)

        nlp_disease = nlp_result.get("matched_disease", "Unknown")
        if nlp_disease != "Unknown":
            module_scores["nlp"][nlp_disease] = float(nlp_result.get("confidence", 0.0))

        if astar_result.get("final_diagnosis"):
            module_scores["astar"][astar_result["final_diagnosis"]] = float(astar_result.get("score", 0.0))

        bc_disease = proof_tree.get("disease", "Unknown")
        bc_conf = float(proof_tree.get("confidence", 0.5))
        if bc_disease != "Unknown":
            module_scores["backward_chain"][bc_disease] = bc_conf

        confidence_scores = weighted_confidence(module_scores)
        top_diseases = list(confidence_scores.keys())[:3]
        top_disease = top_diseases[0] if top_diseases else top_candidate

        disease_info = self.disease_map.get(top_disease, {})
        recommended_tests = list(dict.fromkeys(disease_info.get("tests", []) + pop_plan))
        treatment_plan = disease_info.get("treatments", ["Clinical consultation", "Hydration", "Rest"])

        explanation = (
            f"Diagnosis combined graph search candidates ({dfs_candidates[:5]}), "
            f"A* path to {astar_result.get('final_diagnosis')} ({astar_result.get('score')}), "
            f"rule inference ({len(fc_results)} fired rules), Bayesian top result "
            f"({bayes_top3[0][0] if bayes_top3 else 'N/A'}), and NLP expert match "
            f"({nlp_result.get('matched_disease')}). HMM current stage is {health_stage} "
            f"with critical-risk={critical_risk}."
        )

        module_outputs = {
            "search": {
                "dfs_candidates": dfs_candidates,
                "bfs_demo_path": bfs_path,
            },
            "astar": astar_result,
            "forward_chain": fc_results,
            "backward_chain": proof_tree,
            "state_space": {"path": robot_path, "grid": grid_view},
            "pop_planner": pop_plan,
            "bayes": {"evidence": evidence, "top3": bayes_top3},
            "hmm": {"timeline": timeline, "critical_risk_next_3_days": critical_risk},
            "nlp": nlp_result,
        }

        return DiagnosisResult(
            top_diseases=top_diseases,
            confidence_scores=confidence_scores,
            recommended_tests=recommended_tests,
            treatment_plan=treatment_plan,
            health_stage=health_stage,
            health_stage_timeline=timeline,
            explanation=explanation,
            proof_tree=proof_tree,
            module_outputs=module_outputs,
        )


if __name__ == "__main__":
    sample = PatientInput(
        name="Demo Patient",
        age=42,
        gender="male",
        free_text="I have high fever, headache and severe body pain with tiredness",
        selected_symptoms=["fever", "headache", "fatigue", "muscle_pain"],
    )
    orchestrator = DiagnosisOrchestrator()
    result = orchestrator.run(sample)
    print(result.model_dump())
