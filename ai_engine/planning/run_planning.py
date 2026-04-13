from __future__ import annotations

from ai_engine.planning.pop_planner import generate_pop_plan
from ai_engine.planning.state_space import render_grid, shortest_path_bfs


def main() -> None:
    print("=== State Space Planning Demo ===")
    path = shortest_path_bfs()
    print("Shortest path:", path)
    print(render_grid(path))

    print("\n=== Partial Order Planning Demo ===")
    plan = generate_pop_plan("Pneumonia")
    for idx, step in enumerate(plan, start=1):
        print(f"{idx}. {step}")


if __name__ == "__main__":
    main()
