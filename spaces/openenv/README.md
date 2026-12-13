---
title: Digital Twin Medicine (OpenEnv Server)
emoji: "🧬"
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
---

# Digital Twin Medicine — OpenEnv Environment Server

This Space runs the FastAPI environment server from `dtm_openenv/server/app.py`.

| Method | Endpoint  | Body                             | Returns                                                                 |
| ------ | --------- | -------------------------------- | ----------------------------------------------------------------------- |
| GET    | `/health` | —                                | `{"ok": true}`                                                            |
| POST   | `/reset`  | `{"seed": int}` (optional)       | `{"observation": {...}, "state": {...}}`                                  |
| POST   | `/step`   | `DTMAction` fields at top level  | `{"observation": {...}, "reward": float, "done": bool, "state": {...}}`   |
| GET    | `/state`  | —                                | `episode_id`, `step_count`, `patient_profile`, `patient_state`, `history` |
| GET    | `/docs`   | —                                | Auto-generated FastAPI documentation                                      |

The `/step` body is the action itself, not an object wrapped under an `action` key. A wrapped body parses into an empty `DTMAction`, which the environment treats as a `noop`.

Action fields (`dtm_openenv/models.py`): `type`, `drug`, `dose`, `lifestyle`, `from_drug`, `to_drug`, `rationale`, `meta`. Valid `type` values are `noop`, `start`, `add`, `stop`, `switch` and `dose_adjust`. `dose` and `lifestyle` are fractions of standard intensity, clamped to 0..1.

```bash
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"type": "start", "drug": "metformin", "dose": 1.0}'
```

Build the image from the repository root, since the Dockerfile's `COPY` paths are relative to it:

```bash
docker build -f spaces/openenv/Dockerfile -t dart-openenv .
docker run -p 7860:7860 dart-openenv
```
