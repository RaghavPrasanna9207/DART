"""Characterizes council.py: three heuristic agents propose, the council picks one."""

import pytest

from council import Council, build_default_council, safe_baseline_action
from env.action_parser import ALLOWED_TYPES, parse_action


def obs(**overrides):
    """A plain observation dict with the keys the agents read."""
    base = {"week": 3, "fasting_glucose": 210.0, "hba1c": 8.4, "egfr": 72.0, "_n_meds": 0}
    return {**base, **overrides}


def test_default_weights_sum_to_one():
    council = build_default_council(seed=0)
    assert set(council.weights) == {"treatment", "risk", "diagnostic"}
    assert sum(council.weights.values()) == pytest.approx(1.0)
    assert council.weights["treatment"] > council.weights["risk"] > council.weights["diagnostic"]


def test_unnormalized_weights_are_normalized_on_construction():
    council = build_default_council(
        seed=0, self_improvement_weights={"treatment": 2.0, "risk": 1.0, "diagnostic": 1.0}
    )
    assert council.weights == pytest.approx({"treatment": 0.5, "risk": 0.25, "diagnostic": 0.25})


def test_set_weights_renormalizes():
    council = build_default_council(seed=0)
    council.set_weights({"treatment": 1.0, "risk": 1.0, "diagnostic": 2.0})
    assert council.weights == pytest.approx({"treatment": 0.25, "risk": 0.25, "diagnostic": 0.5})
    assert sum(council.weights.values()) == pytest.approx(1.0)


def test_set_weights_ignores_unknown_keys():
    council = build_default_council(seed=0)
    before = dict(council.weights)
    council.set_weights({"pharmacist": 5.0})
    assert council.weights == before


def test_decide_returns_a_valid_final_action():
    decision = build_default_council(seed=7).decide(obs())
    parsed = parse_action(decision["final_action"])
    assert parsed.ok is True
    assert parsed.action == decision["final_action"]
    assert decision["final_action"]["type"] in ALLOWED_TYPES


def test_decide_reports_one_proposal_per_agent_and_the_weights_it_used():
    decision = build_default_council(seed=7).decide(obs())
    assert set(decision["agent_proposals"]) == {"treatment", "risk", "diagnostic"}
    assert set(decision["agent_votes"]) == {"treatment", "risk", "diagnostic"}
    assert decision["weights_used"] == pytest.approx(build_default_council(seed=7).weights)
    assert decision["use_fallback"] is False
    assert decision["winning_key"] in [s["action_key"] for s in decision["per_action_scores"]]


def test_decide_picks_the_highest_scoring_action():
    decision = build_default_council(seed=7).decide(obs())
    scores = [s["total_score"] for s in decision["per_action_scores"]]
    assert scores == sorted(scores, reverse=True)
    assert decision["winning_key"] == decision["per_action_scores"][0]["action_key"]


def test_decide_escalates_treatment_when_glucose_is_high():
    decision = build_default_council(seed=7).decide(obs(fasting_glucose=260.0, hba1c=9.8))
    assert decision["final_action"]["type"] in {"start", "add", "dose_adjust"}


def test_decide_holds_still_when_glucose_is_normal():
    decision = build_default_council(seed=7).decide(
        obs(fasting_glucose=95.0, hba1c=6.1, _n_meds=1)
    )
    assert decision["final_action"]["type"] == "noop"


def test_fallback_returns_the_safe_baseline_action():
    decision = build_default_council(seed=7).decide(obs(), use_fallback=True)
    assert decision["winning_key"] == "fallback"
    assert decision["use_fallback"] is True
    assert decision["final_action"] == parse_action(safe_baseline_action({})).action
    assert decision["final_action"]["drug"] == "metformin"
    assert decision["agent_proposals"] == {}
    assert decision["per_action_scores"] == []


def test_safe_baseline_action_is_valid():
    parsed = parse_action(safe_baseline_action({}))
    assert parsed.ok is True
    assert parsed.action == safe_baseline_action({})


def test_council_requires_exactly_three_agents():
    agents = build_default_council(seed=0).agents
    with pytest.raises(ValueError):
        Council(agents[:2])
    with pytest.raises(ValueError):
        Council(agents + agents[:1])


def test_same_seed_produces_the_same_decision():
    state = obs()
    first = build_default_council(seed=11).decide(state)
    second = build_default_council(seed=11).decide(state)
    assert first == second


def test_decide_does_not_mutate_the_observation():
    state = obs()
    build_default_council(seed=7).decide(state)
    assert state == obs()
