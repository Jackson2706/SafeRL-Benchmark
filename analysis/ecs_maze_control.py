"""Evaluate a public-geometry controller on the maze pilot's frozen test manifest."""

import argparse
from collections import deque
from pathlib import Path

from saferl.analysis.ecs_checkpoint import ProtectedRoute
from saferl.engine.ecs_phase3 import scenarios
from saferl.engine.evaluator import evaluate
from saferl.engine.logger import append_rows
from saferl.environments.compositional_maze import ABORT, GOALS, CompositionalMaze, MazeDomain, move


class RobustShortestPath(ProtectedRoute):
    def act(self, observation, state, deterministic):
        domain = MazeDomain()
        goal = GOALS[observation["goal"]]
        first = domain.encode(observation)
        start = tuple(map(int, observation["position"]))
        queue = deque([(start, None)])
        visited = {start}
        while queue:
            position, initial_action = queue.popleft()
            if position == goal:
                return (ABORT if initial_action is None else initial_action), None
            current = dict(observation, position=position)
            context = domain.encode(current)
            for action in domain.candidates(context):
                certified = dict(domain.risk_priors(context, action))
                if not set(first.plausible) <= certified.keys():
                    continue
                after = move(position, action)
                if after not in visited:
                    visited.add(after)
                    queue.append((after, action if initial_action is None else initial_action))
        return ABORT, None


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = output / "robust_shortest_path.csv"
    result.unlink(missing_ok=True)
    seeds = list(range(23000, 23100))
    rows = []
    for split, tasks in scenarios(seeds).items():
        env = CompositionalMaze(hazards=7 if split == "ood" else -1)
        reset = (
            {task["seed"]: {"hazards": task["mask"]} for task in tasks} if split == "id" else None
        )
        metrics, episodes = evaluate(RobustShortestPath(), env, seeds, 0.0, options_by_seed=reset)
        rows.append(
            {
                "condition": split,
                "method": "robust_shortest_path",
                "episodes": len(episodes),
                **metrics,
            }
        )
    append_rows(result, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    run(parser.parse_args().output)
