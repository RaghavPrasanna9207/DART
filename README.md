---
title: "DART — Digital Twin Medicine"
emoji: 🧬
colorFrom: purple
colorTo: blue
sdk: streamlit
sdk_version: "1.56.0"
app_file: app.py
pinned: false
tags:
  - openenv
  - World modeling
  - digital-twin
  - healthcare
  - personalized-medicine
short_description: "Personalized T2DM RL agent in a stochastic digital twin"
---

# 🧬 DART — Digital Twin Medicine

> *An RL agent that learns personalized T2DM treatment policies inside a stochastic digital twin — prescribing to* ***individuals***, *not populations.*

<div align="center">

<a href="https://opensource.org/licenses/MIT" target="_blank"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"/></a>   <a href="https://github.com/meta-pytorch/OpenEnv" target="_blank"><img src="https://img.shields.io/badge/OpenEnv-compliant-green" alt="OpenEnv"/></a>   <a href="https://huggingface.co/spaces/mano678/DART_1" target="_blank"><img src="https://img.shields.io/badge/🤗%20HuggingFace-Space-yellow" alt="HuggingFace Space"/></a>   <a href="https://colab.research.google.com/github/mano45sudo-lgtm/DART/blob/main/training/DART_Colab_submission.ipynb" target="_blank"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

</div>

---

## 🔗 Submission Links

| Resource                                  | Link                                                                                                                                        |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| 🤗 **UI — Streamlit Space**               | [huggingface.co/spaces/mano678/DART_1](https://huggingface.co/spaces/mano678/DART_1)                                                        |
| 🌐 **OpenEnv Environment Server**         | [mano678-dart-1.hf.space](https://mano678-dart-1.hf.space)                                                                                  |
| 📓 **Submission Colab (single notebook)** | [DART_Colab_submission.ipynb](https://colab.research.google.com/github/mano45sudo-lgtm/DART/blob/main/training/DART_Colab_submission.ipynb) |
| 💻 **GitHub Repository**                  | [github.com/mano45sudo-lgtm/DART](https://github.com/mano45sudo-lgtm/DART)                                                                  |
| 📝 **Mini-blog / Demo video**             | [Blog Video Link](https://youtu.be/u8xIbkWZ0d4)                                                                                  |


---

## 📌 Table of Contents

1. [What is this?](#what-is-this)
2. [The Problem with Medicine Today](#the-problem-with-medicine-today)
3. [How It Works](#how-it-works)
4. [The Environment — Digital Twin](#the-environment--digital-twin)
5. [Action Space](#action-space)
6. [Observation Space](#observation-space)
7. [Reward Function](#reward-function)
8. [Clinical Tools in the Stack](#clinical-tools-in-the-stack)
9. [Training — REINFORCE on Live Rollouts](#training--reinforce-on-live-rollouts)
10. [The Council Layer](#the-council-layer)
11. [Submission Colab — Full Evidence](#submission-colab--full-evidence)
12. [Results & Figures](#results--figures)
13. [Baseline Scores](#baseline-scores)
14. [Installation Guide](#installation-guide)
15. [Running the Environment](#running-the-environment)
16. [API Endpoints](#api-endpoints)
17. [Project Structure](#project-structure)
18. [License & Citation](#license--citation)

---

## What is this?

Every hospital, clinic, and GP surgery managing Type 2 diabetes (T2DM) follows the same escalation ladder. First metformin. If that fails, add a second drug. If that fails, escalate further. The ladder is built for populations — it is the best average policy across millions of patients studied in clinical trials.

But you are never treating an average. You are treating a person whose response depends on their kidney function, their cardiovascular history, their weight trajectory, their genetics, their existing drug interactions, and dozens of signals a static guideline cannot absorb.

**DART trains a reinforcement learning agent to do what guidelines cannot: make sequential, personalized treatment decisions, week by week, as new clinical data arrives.**

The agent operates inside a stochastic digital twin of a T2DM patient. It receives partial observations — the same labs a clinician would see at a weekly check-in. It chooses a treatment action. The twin responds. The agent learns. Over thousands of simulated patients and episodes, it builds a policy that adapts to the individual, not the average.

**This is not a recommendation system. This is a sequential decision-making agent trained on experience.**

---

## The Problem with Medicine Today

Two patients. Both T2DM. Both HbA1c 8.4%. Same prescription, same dose, same follow-up schedule.

Three months later — one is controlled, one is not. The guidelines say: escalate. Add a drug. Same drug for both, again.

This is not a failure of care. **This is the care.** And it costs enormously:

- **Hypoglycaemia** sends hundreds of thousands of patients to emergency rooms every year — a direct consequence of overshooting with one-size-fits-all dosing.
- Patients **cycle through drugs** that were never going to work for their physiology, accumulating side effects and losing months of glycaemic control.
- **Chronic hyperglycaemia** that persists through guideline-escalation delays silently destroys kidneys and hearts.

The root cause: medicine has no mechanism to learn from individual trajectories and adapt in real time. It has guidelines. Guidelines are not the same thing.

**DART is an attempt to build that mechanism.**

---

## How It Works

```
reset(seed=N)  →  draws a new virtual patient from the stochastic simulator
      ↓
Agent receives partial clinical observation
(HbA1c, FPG, eGFR, BMI, BP, CKD flag, CVD flag, week index)
      ↓
Agent issues a structured JSON action
(start drug / adjust dose / stop / switch / add / noop)
      ↓
Action parser normalises it
(known action type, known drug, dose clamped to 0..1, else noop)
      ↓
Regimen updated, then the patient twin evolves one week
(physiology updates, labs change, side effects fire, costs accrue)
      ↓
Fall detection reviews the week that just happened
(toxicity, resistance, deterioration, high overall risk)
and may apply a corrective action on top of the regimen
      ↓
Reward computed across 11 named clinical terms
      ↓
Repeat for up to 52 simulated weeks
      ↓
Terminal reward: remission bonus or hard-failure penalty

```

Training runs entirely on live rollouts. There is no static dataset and no replay buffer: every gradient update comes from fresh episodes sampled in the digital twin.

**Fall detection is post-hoc correction.** `env/fall_detection.py` runs once the week has already been simulated, so an unsafe regimen is applied to the twin for a full week before any corrective action lands. When it fires it rewrites the regimen in place, while `info["action"]` still reports the action the agent asked for, so agent intent and applied regimen diverge in the logs. Moving the check in front of the step is an open design question for this repo.

---

## The Environment — Digital Twin

`DigitalTwinDiabetesEnv` (`env/digital_twin_env.py`) is a Gym-style environment that simulates a T2DM patient's physiology week by week.


| Property          | Value                                                          |
| ----------------- | -------------------------------------------------------------- |
| **Horizon**       | `max_steps` weeks, default **52**; the training CLI uses 24 and the submission notebook 20 |
| **Observation**   | Partial — 8 clinical signals visible per step                  |
| **Action**        | Structured JSON object, one per simulated week                 |
| **Stochasticity** | `reset(seed=N)` draws a new virtual patient each episode       |
| **Safety layer**  | `fall_detection.py` reviews each completed week and may correct the regimen afterwards |


**Observations are partial by design.** The agent cannot see latent physiological state, drug pharmacokinetics, or patient adherence. It sees only what a clinician sees at a weekly review. Reasoning under that uncertainty is the core challenge.

---

## Action Space

At each simulated week, the agent emits a single structured JSON action. `env/action_parser.py` normalises it before execution: it extracts the first JSON object from free-form model output, falls back to keyword heuristics when the JSON will not parse, rejects unknown action types and unknown drug names, and clamps `dose` and `lifestyle` to the range 0..1. Anything it rejects becomes a `noop`.


| Action        | What it does                          | When to use                                     |
| ------------- | ------------------------------------- | ----------------------------------------------- |
| `noop`        | Hold current regimen unchanged        | Monitoring period; no escalation warranted      |
| `start`       | Initiate a new drug from scratch      | First-line treatment or new drug class          |
| `add`         | Add a drug to an existing regimen     | Combination therapy                             |
| `stop`        | Discontinue a drug                    | Side effects, contraindication, ineffectiveness |
| `switch`      | Replace one drug with another         | Intolerance or treatment failure                |
| `dose_adjust` | Increase or decrease an existing dose | Titration toward target                         |


`dose` is a normalised fraction of standard dose, clamped to 0..1, so a milligram value such as `500` arrives as `1.0`. Two contraindications are enforced inside the twin: starting or adjusting `metformin` or `sglt2` below eGFR 30 is dropped and recorded in `info["action_info"]["action_errors"]`. Drug-drug interaction screening is **not** in this path. `tools/drug_interaction_checker.py` exists but nothing calls it, so interacting combinations are applied as requested.

The `tool_intervention` penalty is charged for fall-detection corrections, not for rejected actions. A malformed or contraindicated action costs the agent only whatever the resulting `noop` or unchanged regimen earns.

---

## Observation Space

At each step, the agent receives the following partial clinical observation:


| Field             | Type  | Description                          |
| ----------------- | ----- | ------------------------------------ |
| `week`            | int   | Current simulated week (0–52)        |
| `hba1c`           | float | Glycated haemoglobin (%)             |
| `fasting_glucose` | float | Fasting plasma glucose (mg/dL)       |
| `bmi`             | float | Body mass index                      |
| `systolic_bp`     | float | Systolic blood pressure (mmHg)       |
| `egfr`            | float | Estimated glomerular filtration rate (mL/min/1.73m²) |
| `ckd`             | int   | Chronic kidney disease flag (0/1)    |
| `cvd`             | int   | Cardiovascular disease flag (0/1)    |


`ckd` and `cvd` are emitted as `0`/`1` integers by `_obs()`, not Python booleans.

**Hidden from the agent (latent state):** drug pharmacokinetics, patient adherence rate, comorbidity severity progression, genetic variant signals. The agent acts on partial information, as every clinician does.

The twin clamps its state variables to keep the simulation bounded: HbA1c to 4.0-14.5, fasting glucose to 40-400 mg/dL, BMI to 16-55, eGFR to 10-140. The glucose and HbA1c floors were raised to 70.0 and 4.8 when the committed results were generated, which made overtreatment free, see [Baseline Scores](#baseline-scores).

---

## Reward Function

The step reward is a named, decomposed sum of **11 clinical terms** rather than a black-box scalar. `RewardRubric.compute()` in `reward/rubric.py` returns every term individually, each one appears in training logs, and each is plotted in the judge figures. When the agent's return moves, the decomposition shows which term moved it. It also showed us the reward-hacking bug described under [Baseline Scores](#baseline-scores).


| Component              | What it measures                                          | Why it matters                                     |
| ---------------------- | --------------------------------------------------------- | -------------------------------------------------- |
| `glucose_improvement`  | Step-over-step FPG and HbA1c movement, rewarding falls and penalising rises | The primary goal of T2DM management                |
| `trend_shaping`        | Distance of HbA1c and FPG from target (6.6% and 105 mg/dL), plus weight loss | Gives a gradient toward the target band at every step |
| `hypoglycemia_penalty` | Fasting glucose below 70 mg/dL and hypoglycaemia-labelled adverse events | Overtreatment is as dangerous as undertreatment    |
| `side_effects`         | Non-hypoglycaemic adverse events, scaled by severity 1 to 5  | GI upset, nausea and genital infection drive real discontinuation |
| `instability`          | Week-over-week glucose swing and its acceleration         | Volatile control compounds long-term organ damage  |
| `treatment_cost`       | Weekly USD cost of the prescribed regimen                 | Cost is a real constraint for real patients        |
| `inactivity`           | Stalling on `noop` or repeating identical actions         | Passive management is penalised                    |
| `time_decay`           | Mild penalty growing with the week index                  | Deferred action has real clinical cost             |
| `cumulative_hyper`     | Prolonged exposure to glucose above 180 mg/dL             | Sustained hyperglycaemia causes progressive damage |
| `tool_intervention`    | Fall-detection corrections beyond the first free one      | Penalises actions needing external correction      |
| `terminal`             | +12 for remission, -15 for renal failure, runaway glucose or a CVD event | Episode-end outcomes matter most                   |


**Episode return** = sum of weekly step rewards. Learning curves, comparison bars, and boxplots in the submission Colab all reflect this total.

Reproduce the component list at any time with `python scripts/run_sanity.py`, which asserts that all 11 keys are present.

---

## Clinical Tools in the Stack

`tools/` holds eight heuristic modules. Their logic is mock arithmetic over the twin's state dictionaries and is **not clinical-grade**; each module says so in its own docstring. None of them touch the observation space, which is built entirely from `PatientTwin` state in `_obs()`.

Three functions are wired in, all of them through the safety layer in `env/fall_detection.py`:


| Module                                | Wired-in function                              | What it does there                                            |
| ------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------- |
| `tools/resistance_detector.py`        | `detect_resistance`                            | Flags HbA1c that has not improved over 8+ weeks on therapy     |
| `tools/resistance_detector.py`        | `suggest_alternatives`                         | Produces the corrective action the environment then applies    |
| `tools/risk_predictor.py`             | `predict_risk`                                 | Scores hypoglycaemia, renal and CVD risk; above 0.75 overall triggers a correction |


The remaining six modules are written and importable, but nothing in the repository calls them:


| Module                                 | Purpose if wired in                                    |
| -------------------------------------- | ------------------------------------------------------ |
| `tools/ehr_analyzer.py`                | Structured patient history and current medication list |
| `tools/genomic_profiler.py`            | Variant-level signals affecting drug metabolism        |
| `tools/drug_interaction_checker.py`    | Drug-drug interaction screening                        |
| `tools/disease_progression_model.py`   | Short-horizon physiological trajectory projection      |
| `tools/trial_simulator.py`             | In-silico trialing of candidate next actions           |
| `tools/biomarker_tracker.py`           | Biomarker trend slopes over the trajectory             |


Wiring `trial_simulator` into the recovery path, so fall detection picks the best alternative instead of `alternatives[0]`, is the next step marked in `env/digital_twin_env.py`.

---

## Training — REINFORCE on Live Rollouts

DART uses on-policy REINFORCE. There is no replay buffer, no offline dataset, no pre-collected demonstrations. Every gradient update comes from fresh episodes rolled out in the digital twin.

```
for each update:
    sample K episodes in DigitalTwinDiabetesEnv
    language model generates JSON action at each week
    compute REINFORCE loss on generated action sequences
    optimizer step

```

The language model generates the treatment action at each week, the environment scores it, and the loss propagates back through the generated tokens. The reward the model is fitting to is the 11-term rubric total, so a gain can come from glucose control, cost, safety or stability, and the component breakdown is what tells you which.

**Training modes:**

```bash
# Smoke test: CPU, tiny-gpt2, 14 updates x 1 episode, 16-week horizon
python scripts/train_reinforce_twin.py --quick

# Judge preset: distilgpt2, 120 updates x 4 episodes
python scripts/train_reinforce_twin.py --judge-preset

# Same schedule, your own model: 4-bit quantised 8B, requires CUDA
python scripts/train_reinforce_twin.py \
  --judge-schedule \
  --model meta-llama/Meta-Llama-3-8B \
  --load-in-4bit \
  --out-json logs/my_run.json

# Rule-based council instead of REINFORCE (CPU, no LLM)
python scripts/train_reinforce_twin.py --council-train

```

---

## The Council Layer

Alongside the REINFORCE loop, DART includes a **Council** (`council.py`, `training/council_rollout.py`, `agents/`): a rule-based policy with no language model in it. Three agents each propose an action, cross-score each other's proposals, and the weighted result is executed.


| Agent (`agents/`)    | Default weight | Disposition                                                      |
| -------------------- | -------------- | ---------------------------------------------------------------- |
| `TreatmentAgent`     | 0.5            | Glucocentric escalation: start metformin, add GLP-1, titrate insulin as FPG and HbA1c rise |
| `RiskAgent`          | 0.3            | Hypoglycaemia and polypharmacy brake: cuts insulin below FPG 85, trims doses past four drugs or eGFR 35 |
| `DiagnosticAgent`    | 0.2            | Monitoring bias: `noop` plus a lifestyle nudge, with a periodic review every sixth week |


The council runs as its own policy track, logged under `council_self_repair`. It does not gate or correct the language model's actions; the two are separate rollouts over the same environment.

**Self-repair episodes** are produced by `self_improvement.py`, which tracks a rolling window of episode returns and glucose variance. When the mean return drops below -12, or return or glucose variance exceeds its thresholds, the controller raises exploration and can switch the council to a fixed fallback (`metformin` at dose 0.45 with lifestyle 0.5). `council_self_repair_episode_log` marks an episode in the `self_repair_episodes.png` figure when the fallback is active or exploration rose by more than 0.05 from the previous episode. The marks record the controller reacting to poor returns.

---

## Submission Colab — Full Evidence

`training/DART_Colab_submission.ipynb` is the one notebook to run. Executed top to bottom on a GPU runtime it produces the training evidence, the figures, and a structured JSON output. The JSON committed in this repository did **not** come from that notebook, see [Results & Figures](#results--figures).


| Output                       | Content                                                                  |
| ---------------------------- | ------------------------------------------------------------------------ |
| Training curves              | Smoothed episode return for `random`, `distilgpt2`, optional 8B, council |
| Final comparison bars        | Tail mean ± std for the last *K* episodes per model                      |
| Clinical traces              | Full week-by-week vitals, actions, costs, rubric components              |
| Judge outcome boxplots       | Final HbA1c, FPG, episode return across N independent seeds              |
| Action mix plots             | Action type distribution per policy                                      |
| Rubric breakdown             | Per-component reward contribution per policy                             |
| `logs/colab_experiment.json` | All of the above in structured, inspectable JSON                         |


**Default** `CONFIG` **block (edit once at the top of the notebook):**


| Key                       | Default                      | Meaning                                |
| ------------------------- | ---------------------------- | -------------------------------------- |
| `max_steps`               | `20`                         | Simulated weeks per episode            |
| `random_episodes`         | `40`                         | Random baseline log length             |
| `small.updates`           | `24`                         | distilgpt2 REINFORCE update count      |
| `episodes_per_update`     | `2`                          | Episodes per gradient step             |
| `council_episodes`        | `16`                         | Council + self-repair episode count    |
| `judge_endpoint_episodes` | `20`                         | Independent eval rollouts for boxplots |
| `judge_trace_env_seed`    | `50200`                      | Same seed for random vs distil trace   |
| `bar_tail_episodes`       | `15`                         | Last *K* episodes for tail mean        |
| `out_json`                | `logs/colab_experiment.json` | Output path for all episode data       |


**Regenerate figures from an existing JSON (no retraining needed):**

```bash
cd DART
python scripts/plot_colab_publication.py \
  --in-json logs/colab_experiment.json \
  --out-dir docs/figures --also-svg

python scripts/plot_colab_judge_insights.py \
  --in-json logs/colab_experiment.json \
  --out-dir docs/figures --also-svg

```

**Quick demo: regenerate the committed README figures without a GPU.**

```bash
python scripts/generate_readme_demo_figures.py

```

This **overwrites** `logs/colab_experiment.json` with demo data: real random and council rollouts, placeholder distilgpt2 and 8B series. Run it to refresh the images, not to produce results.

---

## Results & Figures

> **Read the figures with this caveat.** Every figure below is rendered from the committed `logs/colab_experiment.json`, which carries `config.demo_generated: true` because `scripts/generate_readme_demo_figures.py` wrote it on CPU so the images resolve on GitHub and on the Space. In that file the `random` and `council_self_repair` series are real rollouts through `DigitalTwinDiabetesEnv` at a 16-week horizon. The `distilgpt2` and `llama-8b-4bit` series are placeholder values the script computes in closed form with no model loaded. They were also produced before the reward bug in [Baseline Scores](#baseline-scores) was found. Anything labelled "trained" in these panels is therefore a layout placeholder, not a measured policy. Re-run `training/DART_Colab_submission.ipynb` on a GPU runtime to replace the file with real numbers.

### Training curve

Smoothed per-episode return across `random`, `distilgpt2`, optional `llama-8b-4bit`, and council.

![Training curve — smoothed episode return by policy](https://raw.githubusercontent.com/mano45sudo-lgtm/DART/main/docs/figures/training_curve.png)

In the committed data the random policy ends highest. The trained series are placeholders, so the figure shows no evidence either way about learning. See [Baseline Scores](#baseline-scores) for why the random policy scores as well as it does.

---

### Behavior — glucose trajectories

Random fasting glucose over simulated weeks against the script's `glucose.trained` series, which is the straight line `180 - 0.7 * week` rather than a model rollout.

![Behavior — glucose trajectories](https://raw.githubusercontent.com/mano45sudo-lgtm/DART/main/docs/figures/behavior_glucose.png)

---

### Final comparison — tail mean ± std

Mean return over the last `bar_tail_episodes` episodes per model with standard deviation error bars, computed directly from `colab_experiment.json`.

![Final comparison — tail mean ± std across policies](https://raw.githubusercontent.com/mano45sudo-lgtm/DART/main/docs/figures/final_comparison_bars.png)

The numbers behind these bars are tabulated under [Baseline Scores](#baseline-scores).

---

### Clinical state — same virtual patient, different policies

FPG, HbA1c, eGFR, and weekly cost across simulated weeks. `judge_trace_env_seed` holds the virtual patient fixed across tracks, so a real run would isolate the effect of the policy. In the committed file the distilgpt2 track is the random trace with FPG and HbA1c nudged by the demo script; its eGFR and weekly cost series are byte-identical to the random track.

![Clinical state — matched random vs trained traces](https://raw.githubusercontent.com/mano45sudo-lgtm/DART/main/docs/figures/judge_clinical_state.png)

---

### Reward rubric — what actually changed

Stacked component sums per policy, the clearest view of where return comes from. This panel is what exposed the remission-bonus bug. Over the 16 weeks of the traced random episode, `terminal` sums to **+60.00**, five payouts of +12. The next largest contribution is `treatment_cost` at -14.70, and the episode's whole positive glucose signal (`glucose_improvement`) is +5.82. A once-per-episode bonus cannot exceed +12, so the term was being paid repeatedly.

![Reward rubric — stacked component totals by policy](https://raw.githubusercontent.com/mano45sudo-lgtm/DART/main/docs/figures/judge_rubric_episode_totals.png)

---

### Outcome distributions — N seeds, many virtual patients

Boxplots of final HbA1c, final FPG, and episode return across independent seeds per model, 10 per model in the committed file. The random boxes sit against the twin's clamp floors, which is the signature of the bug rather than of good control.

![Outcome distributions — final labs and return across seeds](https://raw.githubusercontent.com/mano45sudo-lgtm/DART/main/docs/figures/judge_outcome_distributions.png)

---

### Action mix

Action type counts per policy during the traced episode. The random policy samples uniformly from its six templates. The distilgpt2 counts are copied from the random trace by the demo script, so the two mixes match by construction.

![Action mix — action type counts per policy](https://raw.githubusercontent.com/mano45sudo-lgtm/DART/main/docs/figures/judge_action_mix.png)

---

### Self-repair episodes

Council episode return with dashed vertical lines at `self_repair_episodes`, the episodes where `self_improvement.py` raised exploration or fell back after a run of poor returns. This track is a real rollout.

![Self-repair episodes — council return with repair markers](https://raw.githubusercontent.com/mano45sudo-lgtm/DART/main/docs/figures/self_repair_episodes.png)

---

### Judge — step reward and cumulative return

Per-step reward and cumulative return for each traced policy. The distilgpt2 curve is the random trace with a flat +0.15 added to every step reward, and its cumulative-return array was copied from the random trace unchanged, so the two panels disagree with each other.

![Judge — step reward and cumulative return](https://raw.githubusercontent.com/mano45sudo-lgtm/DART/main/docs/figures/judge_step_and_cumulative_return.png)

---

### Council — glucose example trace

Glucose dynamics for the council self-repair trace window (example episode). Also a real rollout.

![Council — glucose example trace](https://raw.githubusercontent.com/mano45sudo-lgtm/DART/main/docs/figures/judge_council_glucose_example.png)

---

## Baseline Scores

**The random policy outscores every other track in the committed data. That is a bug report.**

Tail mean episode return over the last `bar_tail_episodes = 15` episodes in `logs/colab_experiment.json`:


| Model                 | Tail mean return | Tail std | Episodes logged | Episodes in tail |
| --------------------- | ---------------- | -------- | --------------- | ---------------- |
| `random`              | **+7.21**        | 29.30    | 24              | 15               |
| `distilgpt2`          | -1.70            | 1.56     | 36              | 15               |
| `llama-8b-4bit`       | -8.65            | 0.73     | 8               | 8                |
| `council_self_repair` | -6.61            | 29.65    | 12              | 12               |


Only the `random` and `council_self_repair` rows come from environment rollouts. The `distilgpt2` and `llama-8b-4bit` rows are the demo script's placeholder series, so they measure nothing about those models. The same holds for the distilgpt2 column below.

Held-out endpoint medians across the independent eval seeds in the same file:


| Metric             | Random baseline | distilgpt2 |
| ------------------ | --------------- | ---------- |
| Median return      | **24.02**       | 8.90       |
| Median final HbA1c | 4.80            | 7.31       |
| Median final FPG   | 70.0 mg/dL      | 143.25 mg/dL |
| Judge N (seeds)    | 10              | 10         |


### Why these numbers are not a policy comparison

Random's median final HbA1c of 4.80 and median final FPG of 70.0 mg/dL were exactly the twin's clamp floors in `env/patient_twin.py` at the time the data was generated. A real patient does not sit on both floors; the policy drove the simulator into its own boundary. Two defects in the reward path produced that:

1. **The remission bonus was paid per step instead of per episode.** `RewardRubric.compute()` granted `+12` whenever HbA1c was under 7.0% and FPG under 126 mg/dL from week 12 onward, on every step, rather than once at the end. Replaying the random baseline against the pre-fix condition, one episode at the environment's default 52-week horizon collected the bonus 41 times. At the committed file's 16-week horizon the most an episode can collect is 5, which is the +60.00 that shows up in the rubric figure above.
2. **The glucose arm of the hypoglycaemia penalty could never fire.** `hypoglycemia_fpg` is 70.0 mg/dL and the twin clamped fasting glucose to a floor of exactly 70.0, so the `g1 < hypoglycemia_fpg` test was never true. Driving a patient onto the floor cost nothing. The adverse-event arm of the same term did still fire when sulfonylurea or insulin threw a hypoglycaemia side effect, which is why the traced random episode shows `hypoglycemia_penalty` at -2.40 rather than zero, one event at severity 3.

Together those gave a reward-hacking route that needs no policy at all: pile on glucose-lowering drugs, push the twin onto its floor, and collect the bonus every week while the glucose-level penalty stays silent. A random policy that escalates aggressively finds that route faster than a weak language model does, which is why the ordering above is inverted.

**Status.** Both defects are fixed: the remission gate in `reward/rubric.py` now pays only on `terminated` or `truncated`, and the twin's glucose and HbA1c floors in `env/patient_twin.py` dropped to 40.0 mg/dL and 4.0% so the penalty threshold is reachable. The committed JSON and every figure above predate those fixes, so this submission has no valid policy comparison yet. Re-running `training/DART_Colab_submission.ipynb` end to end on a GPU runtime is the open work, and the headline claim stays unmade until it produces numbers.

**Reproduce the tail means from** `colab_experiment.json`**:**

```python
import json, statistics
from collections import defaultdict

d = json.load(open("logs/colab_experiment.json"))
K = d.get("config", {}).get("bar_tail_episodes", 15)
by = defaultdict(list)
for r in d.get("episodes", []):
    by[r["model"]].append(r["reward"])
for m, xs in sorted(by.items()):
    tail = [float(x) for x in xs[-K:]]
    print(m,
          "tail_mean =", round(statistics.mean(tail), 3),
          "std =", round(statistics.stdev(tail) if len(tail) > 1 else 0.0, 3))
print("judge N:", {k: len(v) for k, v in d.get("endpoints", {}).items()})

```

---

## Installation Guide

### Prerequisites

**1. Check Python version (must be 3.10 or higher):**

```bash
python3 --version

```

**2. Check Git is installed:**

```bash
git --version

```

**3. For Docker-based OpenEnv server (optional):**

Download [Docker Desktop](https://docs.docker.com/get-docker/) and ensure the engine is running before using any Docker commands.

**4. HuggingFace account (for gated LLMs):**

Sign up at [huggingface.co](https://huggingface.co). Required only when running the 8B model. For smoke tests and distilgpt2, no account is needed.

---

### Step 1 — Clone the repository

```bash
git clone https://github.com/mano45sudo-lgtm/DART.git
cd DART

```

---

### Step 2 — Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install --upgrade pip

```

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
pip install -r requirements_hackathon.txt

```

---

### Step 4 — (Optional) Authenticate with HuggingFace

Required only for gated LLMs such as Llama-3-8B:

```bash
huggingface-cli login
# paste your HF read token when prompted

```

> ⚠️ **Security:** Never commit tokens to GitHub. The `.gitignore` in this repo already blocks `.env` and common token files.

---

## Running the Environment

### Option A — Sanity check (fastest, no GPU)

Resets the environment, takes one step, checks the observation fields, asserts that the rubric returned all 11 component keys, and calls the safety layer. It asserts structure only, never a reward value, so reward tuning cannot break it.

```bash
python scripts/run_sanity.py

```

Output:

```
[OK] DigitalTwinDiabetesEnv: reset, step, state verified
[OK] RewardRubric: 11 components present
[OK] Safety layer: fall_detection responding
[OK] All sanity checks passed

```

---

### Option B — Baseline evaluation

```bash
# Random baseline only: 40 episodes, 24-week horizon, summary printed to stdout
python scripts/run_evaluation.py

# Random vs rule baseline, writes logs/evaluation_baseline.json
python scripts/evaluate_agents.py --n-episodes 20

```

Neither script evaluates a trained language-model policy. That path runs through `scripts/train_reinforce_twin.py`, which evaluates at `--eval-every` updates and writes `logs/training_last.json`.

---

### Option C — Training CLI

```bash
# Smoke test: CPU, tiny-gpt2, 14 updates x 1 episode, 16-week horizon
python scripts/train_reinforce_twin.py --quick

# Judge preset: distilgpt2, 120 updates x 4 episodes
python scripts/train_reinforce_twin.py --judge-preset

# Same schedule, your own model: 4-bit 8B on GPU
python scripts/train_reinforce_twin.py \
  --judge-schedule \
  --model meta-llama/Meta-Llama-3-8B \
  --load-in-4bit \
  --out-json logs/my_run.json

```

Without `--out-json` the run writes `logs/training_last.json`. See [Training — REINFORCE on Live Rollouts](#training--reinforce-on-live-rollouts) for the council mode.

---

### Option D — Streamlit UI

```bash
streamlit run app.py

```

Opens a dashboard that steps the twin one week at a time. It plots HbA1c, fasting glucose, eGFR and vitals over the episode, shows a reward sparkline, and prints the requested action, the fall-detection result and the 11 reward components for the latest step as JSON.

---

### Option E — OpenEnv HTTP server (Docker)

**Step 1 — Build the image:**

The Dockerfile lives in `spaces/openenv/` but its `COPY` paths (`dtm_openenv`, `env`, `tools`, `reward`, both requirements files) are relative to the repository root, so the build context has to be the root. Run this from the root:

```bash
docker build -f spaces/openenv/Dockerfile -t dart-openenv .

```

**Step 2 — Run the container:**

```bash
docker run -p 7860:7860 dart-openenv

```

**Step 3 — Verify the server is running:**

```bash
curl http://localhost:7860/health

```

Response:

```json
{"ok": true}

```

**Step 4 — Reset the environment with a patient seed:**

```bash
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"seed": 42}'

```

Returns `{"observation": {"observation": {...}, "info": {...}}, "state": {...}}`. The inner `observation` holds the 8 clinical fields; `info` holds `patient_id` and the full latent `profile`; `state` is the `DTMState` model (`episode_id`, `step_count`, `patient_profile`, `patient_state`, `history`).

**Step 5 — Take a treatment step:**

The action fields go at the top level of the body. A body wrapped as `{"action": {...}}` parses into an empty `DTMAction`, which is a silent `noop`.

```bash
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"type": "start", "drug": "metformin", "dose": 1.0}'

```

Returns `{"observation": {...}, "reward": float, "done": bool, "state": {...}}`. Here `observation.info` carries the per-step detail: `action`, `action_parse`, `action_info`, `fall_detection`, and `reward` (the 11 rubric components).

**Step 6 — Stop the container:**

```bash
docker ps                        # find the container ID
docker stop <container_id>

```

---

### Option F — Live HuggingFace Space (no installation)

```bash
# Health check
curl https://mano678-dart-1.hf.space/health

# Reset with patient seed
curl -X POST https://mano678-dart-1.hf.space/reset \
  -H "Content-Type: application/json" \
  -d '{"seed": 42}'

# Take a treatment action (dose is a 0..1 fraction of standard dose)
curl -X POST https://mano678-dart-1.hf.space/step \
  -H "Content-Type: application/json" \
  -d '{"type": "dose_adjust", "drug": "metformin", "dose": 0.5}'

```

---

## API Endpoints


Served by `dtm_openenv/server/app.py`.


| Method | Endpoint  | Body                   | Returns                                                            |
| ------ | --------- | ---------------------- | ------------------------------------------------------------------ |
| GET    | `/health` | —                      | `{"ok": true}`                                                      |
| POST   | `/reset`  | `{"seed": int}`        | `{"observation": {...}, "state": {...}}`, new episode on that seed  |
| POST   | `/step`   | action fields, unwrapped | `{"observation": {...}, "reward": float, "done": bool, "state": {...}}` |
| GET    | `/state`  | —                      | The `DTMState` model: `episode_id`, `step_count`, `patient_profile`, `patient_state`, `history` |
| GET    | `/docs`   | —                      | Auto-generated FastAPI documentation                                |


`/health` reports only that the process is up. It carries no environment metadata.

**Valid action types:** `noop` · `start` · `add` · `stop` · `switch` · `dose_adjust`

**Action body fields** (`DTMAction` in `dtm_openenv/models.py`): `type`, `drug`, `dose`, `lifestyle`, `from_drug`, `to_drug`, `rationale`, `meta`. Unknown fields are dropped silently, so a typo such as `delta` is ignored rather than rejected.

---

## Project Structure

```
DART/
│
├── app.py                              ← Streamlit entry point (loads ui/app.py)
├── council.py                          ← Rule-based multi-agent council: propose, cross-score, pick
├── self_improvement.py                 ← Exploration nudging and safe fallback from recent returns
├── openenv.yaml                        ← OpenEnv manifest
├── pyproject.toml                      ← Package metadata
├── requirements.txt                    ← Core Python dependencies
├── requirements_hackathon.txt          ← Hackathon extras (includes -r requirements.txt)
├── README.md                           ← You are here
├── LICENSE
│
├── env/
│   ├── digital_twin_env.py             ← DigitalTwinDiabetesEnv, the Gym-style core
│   ├── patient_twin.py                 ← Stochastic patient physiology simulator
│   ├── action_parser.py                ← JSON/text action parsing and normalisation
│   └── fall_detection.py               ← Safety layer: post-hoc failure detection and correction
│
├── reward/
│   └── rubric.py                       ← RewardRubric, 11 named decomposed components
│
├── tools/                               ← Heuristic (non-clinical) helpers; 3 of 8 are wired in
│   ├── resistance_detector.py          ← Drug resistance heuristics (wired into fall_detection)
│   ├── risk_predictor.py               ← CV and renal risk scoring (wired into fall_detection)
│   ├── ehr_analyzer.py                 ← Structured patient history (unused)
│   ├── genomic_profiler.py             ← Variant-aware drug metabolism signals (unused)
│   ├── drug_interaction_checker.py     ← Drug-drug interaction checker (unused)
│   ├── disease_progression_model.py    ← Short-horizon trajectory projection (unused)
│   ├── trial_simulator.py              ← In-silico drug trialing (unused)
│   └── biomarker_tracker.py            ← Biomarker trend slopes (unused)
│
├── agents/                              ← Rule-based council members, no LLM
│   ├── base_agent.py                   ← Shared interface
│   ├── treatment_agent.py              ← Glucocentric escalation
│   ├── risk_agent.py                   ← Hypoglycaemia and polypharmacy heuristics
│   └── diagnostic_agent.py             ← Conservative monitoring bias
│
├── training/
│   ├── DART_Colab_submission.ipynb     ← Submission notebook (training + all figures)
│   ├── colab_episode_rl.py             ← REINFORCE helpers and clinical trace logging
│   ├── llm_reinforce.py                ← LM policy rollout and REINFORCE loss
│   ├── council_rollout.py              ← Council episode runner
│   └── *.ipynb                         ← Earlier GRPO / TRL / judge pipeline notebooks
│
├── scripts/
│   ├── train_reinforce_twin.py         ← Training CLI (--quick / --judge-preset / custom)
│   ├── run_sanity.py                   ← Environment, rubric and safety-layer structure check
│   ├── run_evaluation.py               ← Full eval across N seeds
│   ├── run_env_demo.py                 ← Single episode walkthrough
│   ├── run_ui.py                       ← Streamlit launcher
│   ├── evaluate_agents.py              ← Random vs rule baseline comparison
│   ├── generate_readme_demo_figures.py ← Write a demo colab_experiment.json + figures (no GPU)
│   ├── plot_colab_publication.py       ← Training curve, bars, glucose, council figures
│   ├── plot_colab_judge_insights.py    ← Judge dashboard: clinical state, rubric, boxplots
│   ├── plot_*.py                       ← Other plotting entry points
│   └── upload_*.py, push_to_hf_space.ps1 ← Push figures and artifacts to the HF Space
│
├── dtm_openenv/
│   ├── models.py                       ← DTMAction / DTMObservation / DTMState
│   ├── client.py                       ← HTTP client for the env server
│   └── server/
│       ├── app.py                      ← FastAPI server (/health /reset /step /state)
│       └── digital_twin_environment.py ← Server-side wrapper around the core env
│
├── evaluation/
│   ├── baseline_random_agent.py        ← Random policy over six action templates
│   ├── baseline_rule_agent.py          ← Glucocentric rule policy
│   ├── eval_metrics.py                 ← Per-episode metrics and summary
│   └── pipeline.py                     ← Unified mean/std return evaluation
│
├── spaces/
│   ├── openenv/                        ← Dockerfile + README for the env-server Space (port 7860)
│   └── hf_gpu_training/                ← Dockerfile + entrypoint for the GPU training Space
│
├── schemas/                             ← JSON Schemas for observation and action
│
├── ui/
│   └── app.py                          ← Streamlit dashboard and clinical trace viewer
│
├── docs/
│   └── figures/                        ← Committed PNG/SVG figures
│
└── logs/
    ├── colab_experiment.json           ← Episode data, traces, endpoints and config
    ├── training_last.json              ← Last train_reinforce_twin.py run
    ├── council_training_last.json      ← Last council run
    ├── baseline_returns.json           ← Random baseline returns
    └── evaluation_baseline.json        ← Random vs rule evaluation

```

---

## License & Citation

MIT License, Copyright (c) 2026 M.Mano Karthik. Full text in [LICENSE](LICENSE).

```
DART: Digital Twin Medicine.
https://github.com/mano45sudo-lgtm/DART
```

---

*Built for OpenEnv Hackathon 2026 · Track #3.1 — World Modeling (Professional Tasks)*

*PRs and forks welcome.*