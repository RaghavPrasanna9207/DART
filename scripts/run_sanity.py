import sys

# Reward component keys emitted by reward/rubric.py. Structure only: this script
# never asserts a component's value, so reward tuning cannot break it.
REWARD_COMPONENTS = (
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
)

OBSERVATION_FIELDS = (
    "week",
    "hba1c",
    "fasting_glucose",
    "bmi",
    "systolic_bp",
    "egfr",
    "ckd",
    "cvd",
)


def main() -> int:
    # Ensure repo root is importable when running from scripts/
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))

    from env.digital_twin_env import DigitalTwinDiabetesEnv
    from env.fall_detection import FailureDetection, detect_and_recover

    env = DigitalTwinDiabetesEnv(max_steps=4, seed=0)
    obs, _ = env.reset(seed=0)
    assert set(OBSERVATION_FIELDS) <= set(obs), sorted(obs)
    obs, reward, _terminated, _truncated, info = env.step(
        {"type": "start", "drug": "metformin", "dose": 1.0}
    )
    assert isinstance(reward, float), type(reward)
    assert obs["week"] == 1, obs["week"]
    state = env.state()
    assert {"profile", "state"} <= set(state), sorted(state)
    print("[OK] DigitalTwinDiabetesEnv: reset, step, state verified")

    components = info["reward"]
    assert set(components) == set(REWARD_COMPONENTS), sorted(components)
    assert all(isinstance(v, float) for v in components.values()), components
    print(f"[OK] RewardRubric: {len(REWARD_COMPONENTS)} components present")

    detection = detect_and_recover(
        patient_profile=state["profile"],
        trajectory_states=[state["state"]],
        latest_info=info,
    )
    assert isinstance(detection, FailureDetection), type(detection)
    assert detection.category in {"toxicity", "resistance", "deterioration", "none"}, detection.category
    print("[OK] Safety layer: fall_detection responding")

    print("[OK] All sanity checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
