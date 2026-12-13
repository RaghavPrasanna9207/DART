"""Env-level episode accounting: terminal payouts, hypoglycemia, snapshots, seeding."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from env.digital_twin_env import DigitalTwinDiabetesEnv, _action_signature  # noqa: E402

AGGRESSIVE: List[Dict[str, Any]] = [
    {"type": "start", "drug": "metformin", "dose": 1.0, "lifestyle": 0.8},
    {"type": "add", "drug": "glp1", "dose": 1.0},
]


def _episode(seed: int, *, max_steps: int = 52) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run a full aggressive-treatment episode; return per-step infos and final obs."""
    env = DigitalTwinDiabetesEnv(seed=seed, max_steps=max_steps)
    obs, _ = env.reset(seed=seed)
    infos: List[Dict[str, Any]] = []
    done = False
    t = 0
    while not done:
        action = AGGRESSIVE[t] if t < len(AGGRESSIVE) else {"type": "noop", "lifestyle": 0.8}
        t += 1
        obs, _r, term, trunc, info = env.step(action)
        infos.append(info)
        done = bool(term or trunc)
    return infos, obs


def test_terminal_payouts_happen_at_most_once_per_episode():
    bonuses = 0
    penalties = 0
    for seed in range(8):
        infos, _obs = _episode(seed)
        n_bonus = sum(1 for i in infos if i["reward"]["terminal"] > 0)
        n_pen = sum(1 for i in infos if i["reward"]["terminal"] < 0)
        assert n_bonus <= 1, f"seed {seed} paid the remission bonus {n_bonus} times"
        assert n_pen <= 1, f"seed {seed} paid the failure penalty {n_pen} times"
        assert n_bonus + n_pen <= 1, f"seed {seed} paid both terminal payouts"
        bonuses += n_bonus
        penalties += n_pen
    # non-vacuous: this policy does reach remission, and does trigger failures
    assert bonuses >= 1
    assert penalties >= 1


def test_remission_bonus_only_on_the_final_step():
    for seed in range(8):
        infos, _obs = _episode(seed)
        assert all(i["reward"]["terminal"] <= 0 for i in infos[:-1])


def test_fasting_glucose_can_go_hypoglycemic_and_is_penalized():
    env = DigitalTwinDiabetesEnv(seed=0, max_steps=52)
    obs, _ = env.reset(seed=0)
    seen_low = False
    done = False
    t = 0
    while not done:
        action = AGGRESSIVE[t] if t < len(AGGRESSIVE) else {"type": "noop", "lifestyle": 0.8}
        t += 1
        obs, _r, term, trunc, info = env.step(action)
        fpg = float(obs["fasting_glucose"])
        if fpg < 70.0:
            seen_low = True
            assert info["reward"]["hypoglycemia_penalty"] < 0.0
        done = bool(term or trunc)
    assert seen_low, "FPG never fell below the 70.0 mg/dL hypoglycemia threshold"


def test_trajectory_states_are_snapshots():
    env = DigitalTwinDiabetesEnv(seed=1, max_steps=10)
    env.reset(seed=1)
    env.step({"type": "start", "drug": "metformin", "dose": 1.0})
    env.step({"type": "add", "drug": "glp1", "dose": 1.0})
    assert env._trajectory[0]["meds"] == {}
    assert env._trajectory[0]["meds"] is not env._trajectory[-1]["meds"]
    assert set(env._trajectory[-1]["meds"]) == {"metformin", "glp1"}
    # weeks_on of the earlier snapshot must not track the live regimen either
    first_with_metformin = next(s for s in env._trajectory if "metformin" in s["meds"])
    assert first_with_metformin["meds"]["metformin"]["weeks_on"] == 1


def test_dose_adjust_does_not_start_an_absent_drug():
    env = DigitalTwinDiabetesEnv(seed=2, max_steps=10)
    env.reset(seed=2)
    _obs, _r, _t, _tr, info = env.step({"type": "dose_adjust", "drug": "insulin", "dose": 0.6})
    assert "insulin" not in env.twin.state.meds
    assert "dose_adjust_drug_not_started" in info["action_info"]["action_errors"]


def test_dose_adjust_still_adjusts_a_started_drug():
    env = DigitalTwinDiabetesEnv(seed=2, max_steps=10)
    env.reset(seed=2)
    env.step({"type": "start", "drug": "insulin", "dose": 0.6})
    _obs, _r, _t, _tr, info = env.step({"type": "dose_adjust", "drug": "insulin", "dose": 0.3})
    assert env.twin.state.meds["insulin"]["dose"] == 0.3
    assert info["action_info"]["action_errors"] == []


def _patient(env: DigitalTwinDiabetesEnv, seed=None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    obs, info = env.reset(seed=seed)
    return dict(obs), dict(info["profile"])


def test_seeded_reset_is_reproducible():
    a = _patient(DigitalTwinDiabetesEnv(max_steps=10), seed=123)
    b = _patient(DigitalTwinDiabetesEnv(max_steps=10), seed=123)
    assert a == b
    env = DigitalTwinDiabetesEnv(max_steps=10)
    env.reset(seed=999)
    assert _patient(env, seed=123) == a


def test_unseeded_reset_draws_a_new_patient():
    env = DigitalTwinDiabetesEnv(seed=5, max_steps=10)
    patients = {repr(_patient(env)) for _ in range(5)}
    assert len(patients) == 5


def test_action_signature_distinguishes_doses():
    lo = {"type": "dose_adjust", "drug": "metformin", "dose": 0.5}
    hi = {"type": "dose_adjust", "drug": "metformin", "dose": 0.9}
    assert _action_signature(lo) != _action_signature(hi)
    assert _action_signature(lo) == _action_signature(dict(lo))


def test_different_switches_are_not_counted_as_a_repeated_action():
    # `switch` carries from_drug/to_drug and no `drug`, so a signature keyed only on
    # `drug` collapsed every switch into one repeat and charged a spurious penalty.
    from env.digital_twin_env import _action_signature

    a = {"type": "switch", "from_drug": "metformin", "to_drug": "glp1", "dose": 1.0}
    b = {"type": "switch", "from_drug": "glp1", "to_drug": "insulin", "dose": 1.0}
    assert _action_signature(a) != _action_signature(b)
    assert _action_signature(a) == _action_signature(dict(a))
