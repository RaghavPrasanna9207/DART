"""Characterizes evaluation/eval_metrics.py over hand-built trajectories."""

from evaluation.eval_metrics import EpisodeMetrics, compute_episode_metrics, summarize


def episode(**overrides):
    """An EpisodeMetrics with every field set, for summarize() tests."""
    base = dict(
        ep_return=1.0,
        steps=4,
        remission=False,
        failure=False,
        mean_hba1c=7.0,
        mean_fpg=140.0,
        side_effect_steps=0,
        total_cost_usd=10.0,
    )
    return EpisodeMetrics(**{**base, **overrides})


def test_return_is_the_sum_of_rewards_and_steps_their_count():
    m = compute_episode_metrics([], [], [1.0, -0.5, 2.5])
    assert m.ep_return == 3.0
    assert m.steps == 3


def test_means_average_every_observation():
    obs = [
        {"hba1c": 8.0, "fasting_glucose": 180.0},
        {"hba1c": 7.0, "fasting_glucose": 140.0},
        {"hba1c": 6.0, "fasting_glucose": 100.0},
    ]
    m = compute_episode_metrics(obs, [], [])
    assert m.mean_hba1c == 7.0
    assert m.mean_fpg == 140.0


def test_remission_needs_both_final_hba1c_and_final_fpg_under_target():
    good = [{"hba1c": 9.0, "fasting_glucose": 300.0}, {"hba1c": 6.4, "fasting_glucose": 110.0}]
    assert compute_episode_metrics(good, [], []).remission is True

    glucose_still_high = [{"hba1c": 6.4, "fasting_glucose": 130.0}]
    assert compute_episode_metrics(glucose_still_high, [], []).remission is False

    hba1c_still_high = [{"hba1c": 7.4, "fasting_glucose": 110.0}]
    assert compute_episode_metrics(hba1c_still_high, [], []).remission is False


def test_remission_thresholds_are_exclusive():
    at_hba1c_threshold = [{"hba1c": 7.0, "fasting_glucose": 110.0}]
    assert compute_episode_metrics(at_hba1c_threshold, [], []).remission is False

    at_fpg_threshold = [{"hba1c": 6.4, "fasting_glucose": 126.0}]
    assert compute_episode_metrics(at_fpg_threshold, [], []).remission is False

    just_under_both = [{"hba1c": 6.99, "fasting_glucose": 125.9}]
    assert compute_episode_metrics(just_under_both, [], []).remission is True


def test_remission_looks_only_at_the_final_observation():
    ends_badly = [{"hba1c": 6.0, "fasting_glucose": 100.0}, {"hba1c": 8.0, "fasting_glucose": 200.0}]
    assert compute_episode_metrics(ends_badly, [], []).remission is False


def test_any_cvd_event_marks_the_episode_failed():
    obs = [{"hba1c": 6.4, "fasting_glucose": 110.0}]
    info = [{"cvd_event": False}, {"cvd_event": True}, {"cvd_event": False}]
    m = compute_episode_metrics(obs, info, [])
    assert m.failure is True
    # A failed episode can still count as remission; the two flags are independent.
    assert m.remission is True


def test_final_glucose_above_380_marks_the_episode_failed():
    assert compute_episode_metrics([{"fasting_glucose": 381.0}], [], []).failure is True
    assert compute_episode_metrics([{"fasting_glucose": 380.0}], [], []).failure is False


def test_final_egfr_below_12_marks_the_episode_failed():
    assert compute_episode_metrics([{"egfr": 11.9}], [], []).failure is True
    assert compute_episode_metrics([{"egfr": 12.0}], [], []).failure is False


def test_cost_sums_the_weekly_cost_of_every_info_entry():
    info = [{"weekly_cost_usd": 12.5}, {"weekly_cost_usd": 7.5}, {}]
    assert compute_episode_metrics([], info, []).total_cost_usd == 20.0


def test_side_effect_steps_counts_steps_with_a_non_empty_side_effect_list():
    info = [
        {"side_effects": ["nausea"]},
        {"side_effects": []},
        {},
        {"side_effects": None},
        {"side_effects": ["nausea", "diarrhea"]},
    ]
    assert compute_episode_metrics([], info, []).side_effect_steps == 2


def test_an_empty_episode_produces_zeros_rather_than_raising():
    m = compute_episode_metrics([], [], [])
    assert m.ep_return == 0.0
    assert m.steps == 0
    assert m.mean_hba1c == 0.0
    assert m.mean_fpg == 0.0
    assert m.remission is False
    assert m.failure is False


def test_summarize_of_no_episodes_is_empty():
    assert summarize([]) == {}


def test_summarize_averages_each_field_across_episodes():
    metrics = [
        episode(ep_return=2.0, steps=4, remission=True, mean_hba1c=6.5, mean_fpg=120.0,
                side_effect_steps=1, total_cost_usd=30.0),
        episode(ep_return=4.0, steps=8, failure=True, mean_hba1c=8.5, mean_fpg=180.0,
                side_effect_steps=3, total_cost_usd=50.0),
    ]
    assert summarize(metrics) == {
        "episodes": 2.0,
        "avg_return": 3.0,
        "avg_steps": 6.0,
        "remission_rate": 0.5,
        "failure_rate": 0.5,
        "avg_hba1c": 7.5,
        "avg_fpg": 150.0,
        "avg_side_effect_steps": 2.0,
        "avg_cost_usd": 40.0,
    }


def test_summarize_returns_plain_floats():
    values = summarize([episode()])
    assert all(type(v) is float for v in values.values())
