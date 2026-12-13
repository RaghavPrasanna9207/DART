"""Rubric payout logic: component contract + once-per-episode terminal payouts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from reward.rubric import RewardRubric  # noqa: E402

EXPECTED_COMPONENTS = {
    "glucose_improvement",
    "trend_shaping",
    "hypoglycemia_penalty",
    "side_effects",
    "instability",
    "treatment_cost",
    "inactivity",
    "time_decay",
    "cumulative_hyper",
    "tool_intervention",
    "terminal",
}


def _compute(*, week: int = 20, hba1c: float = 6.2, fpg: float = 110.0, **info_over: Any):
    """Remission-grade next_state by default; info keys overridable per test."""
    prev: Dict[str, Any] = {"week": week - 1, "hba1c": hba1c + 0.1, "fasting_glucose": fpg + 3.0, "bmi": 30.0, "egfr": 80.0}
    nxt: Dict[str, Any] = {"week": week, "hba1c": hba1c, "fasting_glucose": fpg, "bmi": 30.0, "egfr": 80.0}
    info: Dict[str, Any] = {"terminated": False, "truncated": False}
    info.update(info_over)
    return RewardRubric().compute(prev_state=prev, next_state=nxt, info=info)


def test_components_are_the_eleven_published_keys():
    comps = _compute().components
    assert set(comps) == EXPECTED_COMPONENTS
    assert len(comps) == 11


def test_remission_pays_nothing_mid_episode():
    # week >= 12 used to be enough to collect the bonus on every single step
    rr = _compute(week=20)
    assert rr.components["terminal"] == 0.0
    assert rr.terminal is False


def test_remission_pays_at_episode_end():
    rr = _compute(week=52, truncated=True)
    assert rr.components["terminal"] > 0.0
    assert rr.terminal is True


def test_remission_bonus_not_repaid_once_latched():
    rr = _compute(week=52, truncated=True, terminal_paid=True)
    assert rr.components["terminal"] == 0.0
    assert rr.terminal is False


def test_failure_penalty_not_repaid_once_latched():
    paid = _compute(week=30, cvd_event=True)
    assert paid.components["terminal"] < 0.0
    again = _compute(week=31, cvd_event=True, terminal_paid=True)
    assert again.components["terminal"] == 0.0


def test_hypoglycemia_penalty_fires_below_threshold():
    assert _compute(fpg=60.0).components["hypoglycemia_penalty"] < 0.0
    # 70.0 is the threshold itself: not yet hypoglycemic
    assert _compute(fpg=70.0).components["hypoglycemia_penalty"] == 0.0
