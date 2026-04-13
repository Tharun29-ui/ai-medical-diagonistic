from __future__ import annotations

from ai_engine.probabilistic.hmm import PatientHMM, demo_sequence


def test_hmm_decode_and_risk():
    hmm = PatientHMM()
    seq = demo_sequence(10)
    timeline = hmm.decode_patient(seq)
    risk = hmm.predict_risk(seq)

    assert len(timeline) == len(seq)
    assert 0.0 <= risk <= 1.0
