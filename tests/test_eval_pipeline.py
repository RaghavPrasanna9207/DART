"""The eval protocol has one definition: run_evaluation must not drift from pipeline."""

from evaluation.baseline_rule_agent import RuleBasedAgent
from evaluation.pipeline import evaluate, run_episodes

from run_evaluation import run as script_run


def test_run_episodes_is_reproducible_for_a_seed():
    a, _ = run_episodes(RuleBasedAgent(), n_episodes=3, seed=5, max_steps=8)
    b, _ = run_episodes(RuleBasedAgent(), n_episodes=3, seed=5, max_steps=8)
    assert [m.ep_return for m in a] == [m.ep_return for m in b]


def test_the_script_and_the_pipeline_run_the_same_protocol():
    # Both paths must produce identical per-episode returns for the same seed,
    # otherwise baseline-vs-trained comparisons are not comparable.
    via_script = script_run(RuleBasedAgent(), episodes=3, seed=5, max_steps=8)
    via_pipeline, _ = run_episodes(RuleBasedAgent(), n_episodes=3, seed=5, max_steps=8)
    assert [m.ep_return for m in via_script] == [m.ep_return for m in via_pipeline]


def test_evaluate_aggregates_the_same_episodes_it_runs():
    out = evaluate(RuleBasedAgent(), n_episodes=3, seed=5, max_steps=8)
    metrics, _ = run_episodes(RuleBasedAgent(), n_episodes=3, seed=5, max_steps=8)
    assert out["n_episodes"] == 3
    assert out["per_episode_return"] == [m.ep_return for m in metrics]
    assert out["summary"]["episodes"] == 3


def test_trajectories_are_only_captured_when_asked():
    _, none_asked = run_episodes(RuleBasedAgent(), n_episodes=2, seed=1, max_steps=5)
    _, asked = run_episodes(
        RuleBasedAgent(), n_episodes=2, seed=1, max_steps=5, capture_trajectories=True
    )
    assert none_asked == []
    assert len(asked) == 2
    assert len(asked[0].fasting_glucose) == len(asked[0].step_rewards) + 1
