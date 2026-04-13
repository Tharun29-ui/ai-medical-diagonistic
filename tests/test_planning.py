from __future__ import annotations

from ai_engine.planning.pop_planner import generate_pop_plan
from ai_engine.planning.state_space import GOAL, START, shortest_path_bfs


def test_state_space_and_pop():
    path = shortest_path_bfs()
    assert path[0] == START
    assert path[-1] == GOAL

    plan = generate_pop_plan("Pneumonia")
    assert "patient_checkin" in plan
    assert plan.index("patient_checkin") < plan.index("collect_blood_sample")
    assert plan[-1] == "make_diagnosis"
