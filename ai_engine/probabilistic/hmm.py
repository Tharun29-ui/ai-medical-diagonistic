from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from hmmlearn.hmm import GaussianHMM

STAGES = {0: "HEALTHY", 1: "AT_RISK", 2: "SYMPTOMATIC", 3: "CRITICAL", 4: "RECOVERING"}


class PatientHMM:
    def __init__(self, data_path: str | Path | None = None, random_seed: int = 42):
        self.rng = np.random.default_rng(random_seed)
        if data_path is None:
            data_path = Path(__file__).resolve().parents[2] / "data" / "patient_sequences.csv"
        self.data_path = Path(data_path)

        if not self.data_path.exists():
            self.generate_synthetic_data(num_sequences=200)

        self.model = self._train_model()

    def _stage_means(self) -> np.ndarray:
        # temperature, systolic_bp, pulse
        return np.array(
            [
                [36.6, 118, 72],
                [37.2, 126, 80],
                [38.1, 136, 92],
                [39.3, 154, 108],
                [37.0, 124, 82],
            ],
            dtype=float,
        )

    def _stage_cov(self) -> np.ndarray:
        return np.array(
            [
                [0.10, 6.0, 5.0],
                [0.15, 8.0, 8.0],
                [0.25, 10.0, 10.0],
                [0.30, 14.0, 12.0],
                [0.18, 9.0, 8.0],
            ],
            dtype=float,
        )

    def _transition_matrix(self) -> np.ndarray:
        return np.array(
            [
                [0.72, 0.20, 0.06, 0.00, 0.02],
                [0.18, 0.52, 0.22, 0.06, 0.02],
                [0.06, 0.18, 0.52, 0.20, 0.04],
                [0.00, 0.04, 0.20, 0.58, 0.18],
                [0.30, 0.20, 0.10, 0.02, 0.38],
            ],
            dtype=float,
        )

    def generate_synthetic_data(self, num_sequences: int = 200) -> None:
        means = self._stage_means()
        scales = self._stage_cov()
        trans = self._transition_matrix()
        start_prob = np.array([0.58, 0.2, 0.14, 0.03, 0.05], dtype=float)

        self.data_path.parent.mkdir(parents=True, exist_ok=True)

        with self.data_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sequence_id", "day", "temperature", "systolic_bp", "pulse", "hidden_state"])

            for seq_id in range(num_sequences):
                length = int(self.rng.integers(10, 16))
                state = int(self.rng.choice(np.arange(5), p=start_prob))
                for day in range(length):
                    obs = self.rng.normal(means[state], scales[state])
                    temp = float(np.clip(obs[0], 36.0, 40.5))
                    sbp = float(np.clip(obs[1], 90, 180))
                    pulse = float(np.clip(obs[2], 55, 120))

                    writer.writerow([seq_id, day + 1, round(temp, 2), round(sbp, 1), round(pulse, 1), state])
                    state = int(self.rng.choice(np.arange(5), p=trans[state]))

    def _load_sequences(self) -> Tuple[np.ndarray, List[int]]:
        rows: List[List[float]] = []
        lengths: List[int] = []

        with self.data_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            current_seq = None
            current_len = 0
            for row in reader:
                seq_id = int(row["sequence_id"])
                if current_seq is None:
                    current_seq = seq_id
                if seq_id != current_seq:
                    lengths.append(current_len)
                    current_len = 0
                    current_seq = seq_id
                rows.append([float(row["temperature"]), float(row["systolic_bp"]), float(row["pulse"])])
                current_len += 1

            if current_len > 0:
                lengths.append(current_len)

        return np.array(rows, dtype=float), lengths

    def _train_model(self) -> GaussianHMM:
        X, lengths = self._load_sequences()
        model = GaussianHMM(n_components=5, covariance_type="diag", n_iter=100, random_state=42)
        model.fit(X, lengths)
        return model

    def decode_patient(self, observation_sequence: Sequence[Sequence[float]]) -> List[str]:
        obs = np.array(observation_sequence, dtype=float)
        states = self.model.predict(obs)
        return [STAGES[int(s)] for s in states]

    def predict_risk(self, observation_sequence: Sequence[Sequence[float]]) -> float:
        obs = np.array(observation_sequence, dtype=float)
        states = self.model.predict(obs)
        last_state = int(states[-1])

        trans = self.model.transmat_
        trans_3 = np.linalg.matrix_power(trans, 3)
        risk = float(trans_3[last_state, 3])
        return round(max(0.0, min(1.0, risk)), 4)


def demo_sequence(days: int = 10, seed: int = 7) -> List[List[float]]:
    rng = np.random.default_rng(seed)
    base = np.array(
        [
            [37.2, 126, 80],
            [37.8, 132, 88],
            [38.4, 142, 96],
            [39.0, 150, 104],
            [37.1, 124, 82],
        ]
    )
    path = [1, 2, 2, 3, 3, 2, 4, 4, 1, 0][:days]
    sequence = []
    for stage in path:
        obs = rng.normal(base[stage], [0.2, 5.0, 5.0])
        sequence.append([float(np.clip(obs[0], 36.0, 40.5)), float(np.clip(obs[1], 90, 180)), float(np.clip(obs[2], 55, 120))])
    return sequence


if __name__ == "__main__":
    hmm_engine = PatientHMM()
    seq = demo_sequence(10)
    timeline = hmm_engine.decode_patient(seq)
    risk = hmm_engine.predict_risk(seq)

    print("=== HMM Patient Stage Demo ===")
    for i, (obs, stage) in enumerate(zip(seq, timeline), start=1):
        print(f"Day {i:02d}: temp={obs[0]:.2f}, sbp={obs[1]:.1f}, pulse={obs[2]:.1f} -> {stage}")
    print("Risk of CRITICAL in next 3 days:", risk)
