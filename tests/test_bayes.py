from __future__ import annotations

from ai_engine.probabilistic.inference import BayesInferenceEngine


def test_bayes_query_top3():
    engine = BayesInferenceEngine()
    result = engine.query(
        {"Fever": "yes", "Cough": "yes", "Fatigue": "yes", "AgeGroup": "old", "SmokingHistory": "no"}
    )
    assert len(result) == 3
    assert result[0][1] >= result[1][1] >= result[2][1]
