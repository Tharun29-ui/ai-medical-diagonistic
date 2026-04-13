from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import BayesianNetwork


class MedicalBayesNetwork:
    def __init__(self, cpt_path: str | Path | None = None):
        if cpt_path is None:
            cpt_path = Path(__file__).resolve().parent / "cpt_data.json"
        with Path(cpt_path).open("r", encoding="utf-8") as f:
            self.cpt_data = json.load(f)

        self.states = self.cpt_data["states"]
        self.model = BayesianNetwork(
            [
                ("AgeGroup", "Disease"),
                ("SmokingHistory", "Disease"),
                ("Fever", "Disease"),
                ("Cough", "Disease"),
                ("Fatigue", "Disease"),
                ("Disease", "Severity"),
            ]
        )
        self._build_cpds()

    def _build_disease_cpt(self) -> np.ndarray:
        diseases = self.states["Disease"]
        age_states = self.states["AgeGroup"]
        smoke_states = self.states["SmokingHistory"]
        fever_states = self.states["Fever"]
        cough_states = self.states["Cough"]
        fatigue_states = self.states["Fatigue"]

        n_d = len(diseases)
        combos = list(product(age_states, smoke_states, fever_states, cough_states, fatigue_states))
        table = np.zeros((n_d, len(combos)), dtype=float)

        base = self.cpt_data["disease_base"]
        like = self.cpt_data["likelihoods"]

        for col, (age, smoke, fever, cough, fatigue) in enumerate(combos):
            weights = []
            for d in diseases:
                d_base = float(base[d])
                cfg = like[d]

                p_age = float(cfg["AgeGroup"][age])
                p_smoke_yes = float(cfg["SmokingHistory"])
                p_fever_yes = float(cfg["Fever"])
                p_cough_yes = float(cfg["Cough"])
                p_fatigue_yes = float(cfg["Fatigue"])

                p_smoke = p_smoke_yes if smoke == "yes" else (1.0 - p_smoke_yes)
                p_fever = p_fever_yes if fever == "yes" else (1.0 - p_fever_yes)
                p_cough = p_cough_yes if cough == "yes" else (1.0 - p_cough_yes)
                p_fatigue = p_fatigue_yes if fatigue == "yes" else (1.0 - p_fatigue_yes)

                weight = d_base * p_age * p_smoke * p_fever * p_cough * p_fatigue
                weights.append(weight)

            weights_np = np.array(weights, dtype=float)
            weights_np = weights_np / weights_np.sum()
            table[:, col] = weights_np

        return table

    def _build_cpds(self) -> None:
        priors = self.cpt_data["priors"]

        cpd_age = TabularCPD(
            variable="AgeGroup",
            variable_card=3,
            values=[[priors["AgeGroup"]["young"]], [priors["AgeGroup"]["middle"]], [priors["AgeGroup"]["old"]]],
            state_names={"AgeGroup": self.states["AgeGroup"]},
        )
        cpd_smoking = TabularCPD(
            variable="SmokingHistory",
            variable_card=2,
            values=[[priors["SmokingHistory"]["no"]], [priors["SmokingHistory"]["yes"]]],
            state_names={"SmokingHistory": self.states["SmokingHistory"]},
        )
        cpd_fever = TabularCPD(
            variable="Fever",
            variable_card=2,
            values=[[priors["Fever"]["no"]], [priors["Fever"]["yes"]]],
            state_names={"Fever": self.states["Fever"]},
        )
        cpd_cough = TabularCPD(
            variable="Cough",
            variable_card=2,
            values=[[priors["Cough"]["no"]], [priors["Cough"]["yes"]]],
            state_names={"Cough": self.states["Cough"]},
        )
        cpd_fatigue = TabularCPD(
            variable="Fatigue",
            variable_card=2,
            values=[[priors["Fatigue"]["no"]], [priors["Fatigue"]["yes"]]],
            state_names={"Fatigue": self.states["Fatigue"]},
        )

        disease_cpt = self._build_disease_cpt()
        cpd_disease = TabularCPD(
            variable="Disease",
            variable_card=len(self.states["Disease"]),
            values=disease_cpt,
            evidence=["AgeGroup", "SmokingHistory", "Fever", "Cough", "Fatigue"],
            evidence_card=[3, 2, 2, 2, 2],
            state_names={
                "Disease": self.states["Disease"],
                "AgeGroup": self.states["AgeGroup"],
                "SmokingHistory": self.states["SmokingHistory"],
                "Fever": self.states["Fever"],
                "Cough": self.states["Cough"],
                "Fatigue": self.states["Fatigue"],
            },
        )

        sev_rows = [[], [], []]
        for disease in self.states["Disease"]:
            sev = self.cpt_data["severity_given_disease"][disease]
            sev_rows[0].append(sev["mild"])
            sev_rows[1].append(sev["moderate"])
            sev_rows[2].append(sev["severe"])

        cpd_severity = TabularCPD(
            variable="Severity",
            variable_card=3,
            values=sev_rows,
            evidence=["Disease"],
            evidence_card=[len(self.states["Disease"])],
            state_names={"Severity": self.states["Severity"], "Disease": self.states["Disease"]},
        )

        self.model.add_cpds(cpd_age, cpd_smoking, cpd_fever, cpd_cough, cpd_fatigue, cpd_disease, cpd_severity)
        self.model.check_model()


if __name__ == "__main__":
    bn = MedicalBayesNetwork()
    print("Bayesian network created with nodes:", bn.model.nodes())
    print("Bayesian network edges:", bn.model.edges())
