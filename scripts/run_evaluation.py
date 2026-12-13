from __future__ import annotations

import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from evaluation.baseline_random_agent import RandomAgent  # noqa: E402
from evaluation.eval_metrics import summarize  # noqa: E402
from evaluation.pipeline import run_episodes  # noqa: E402


def run(agent, *, episodes: int = 50, seed: int = 0, max_steps: int = 24):
    metrics, _ = run_episodes(agent, n_episodes=episodes, seed=seed, max_steps=max_steps)
    return metrics


def evaluate_agent(agent, *, episodes: int, seed: int = 0, max_steps: int = 24):
    """Public helper for baseline vs trained comparisons (same protocol as `run`)."""
    return run(agent, episodes=episodes, seed=seed, max_steps=max_steps)


def main():
    agent = RandomAgent(seed=0)
    metrics = run(agent, episodes=40, seed=0)
    print(json.dumps(summarize(metrics), indent=2))


if __name__ == "__main__":
    main()

